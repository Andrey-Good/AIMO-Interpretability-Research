"""CPU metadata/math and mocked control flow only; no scientific fit/inference."""
import copy
import os
from pathlib import Path
import tempfile
import shutil
import subprocess
import sys
import time
import unittest
from unittest.mock import patch
import numpy as np
from research import feature_fragments_experiment as e
from research import feature_fragments__support as s
from research.feature_fragments_features import view_indices,grouped_indices

def scope():
    return dict(endpoint_names=list(e.DIAGNOSTIC_NAMES),groups=[list(g) for g in e.DIAGNOSTIC_GROUPS],
        grid='small16',outer_fold=1,inner_fold=1,max_epochs=48,patience=8,seed=1143,
        hyperparameter_selection=False,outer_predictions=False,refit=False,
        resource_policy='best_effort_control_first_pair_prefix',optional_phase_q_historical=False,
        optional_output_contiguous128_after_allfive=True,
        useful_signal_rule='completed_pair: fragment_correct_families-control_correct_families>=2 and fragment_LL<=control_LL')

class DiagnosticChecks(unittest.TestCase):
    def setUp(self):
        self.d=s.snapshot();self.pilot=s.read(s.CACHE/'recovery/attempt02/pilot-receipt.json')
        self.tr,self.va=e.inner_splits(self.d,self.d['folds'][0])[0]
        self.train=s.rows_for(self.d,self.tr);self.validation=s.rows_for(self.d,self.va)
    def test_exact_scope_and_deny_mutations(self):
        e.validate_diagnostic_scope(scope())
        for key,value in [('grid','small8'),('inner_fold',2),('max_epochs',24),('patience',4),('seed',42),
            ('outer_predictions',True),('hyperparameter_selection',True),('refit',True),('optional_phase_q_historical',True),
            ('endpoint_names',list(reversed(e.DIAGNOSTIC_NAMES))),('optional_output_contiguous128_after_allfive',False)]:
            mutated=scope();mutated[key]=value
            with self.assertRaises(RuntimeError): e.validate_diagnostic_scope(mutated)
    def test_actual_single_inner_groups_coverage(self):
        self.assertEqual((len(self.train),len(self.validation),len(self.tr),len(self.va)),(249,129,42,22))
        self.assertFalse(set(self.tr)&set(self.va));self.assertFalse(set(self.tr+self.va)&set(self.d['folds'][0]['test']))
        self.assertEqual(e.DIAGNOSTIC_GROUPS[0],('output_whole','output_interleaved128'))
        self.assertEqual(len(set(e.DIAGNOSTIC_NAMES)),11)
        self.assertEqual({next(x['source'] for x in e.endpoints() if x['name']==g[0]) for g in e.DIAGNOSTIC_GROUPS},
            {'output','geometry','sparse','anchors','phase'})
    def test_exact_forecast_no_divide_six_or_hidden_validation(self):
        f=e.diagnostic_forecast(['output_whole'],self.pilot,self.d)
        r=next(r for r in self.pilot['records'] if r['name']=='output_whole')
        measured=r['seconds']/2/r['train_cases']
        self.assertAlmostEqual(f['details'][0]['training_only_seconds'],measured*249*48*1.5)
        self.assertAlmostEqual(f['details'][0]['unmeasured_validation_upper_seconds'],measured*129*49*1.5)
        self.assertFalse(f['validation_overhead_measured']);self.assertEqual(f['max_epochs'],48)
        f=e.diagnostic_forecast(['sparse_interleaved4'],self.pilot,self.d)
        self.assertEqual(f['details'][0]['split_uncertainty_multiplier'],2)
        self.assertEqual(f['details'][0]['validation_passes'],49)
    def test_forecast_rejects_quality_duplicate_invalid_time(self):
        for names in [['output_whole','output_whole'],['phase_q_historical'],['output_interleaved64']]:
            with self.assertRaises(RuntimeError): e.diagnostic_forecast(names,self.pilot,self.d)
        p=copy.deepcopy(self.pilot);p['quality_discarded']=False
        with self.assertRaises(RuntimeError): e.diagnostic_forecast(['output_whole'],p,self.d)
        p=copy.deepcopy(self.pilot);p['records'][-1]['seconds']=float('nan')
        with self.assertRaises(RuntimeError): e.diagnostic_forecast(['output_whole'],p,self.d)
    def test_atomic_pair_prefix_no_global_negative_for_prefix(self):
        first=e.diagnostic_forecast(list(e.DIAGNOSTIC_GROUPS[0]),self.pilot,self.d)['projected_seconds']
        p=e.diagnostic_prefix(self.pilot,self.d,first-1)
        self.assertEqual(p['endpoint_names'],[])
        p=e.diagnostic_prefix(self.pilot,self.d,first+.01)
        self.assertEqual(p['endpoint_names'],list(e.DIAGNOSTIC_GROUPS[0]));self.assertFalse(p['allfive_guaranteed'])
    def test_fixed_scope_no_tuning_outer_refit(self):
        c=e.configs(next(x for x in e.endpoints() if x['name']=='output_whole'))[1]
        name='diagnostic-screen01-output_whole-small16-inner1'
        with patch.object(e,'diagnostic_scope',return_value=scope()):
            e.validate_fit_scope(self.train,self.validation,c,name,48,None,None,1143,False,'diagnostic')
            for args in [(self.train,self.validation,dict(c,hidden=8),name,48,None,None,1143,False,'diagnostic'),
                (self.train,self.validation,c,name,24,None,None,1143,False,'diagnostic'),
                (self.train,self.validation,c,name,48,2,[.001]*2,1143,False,'diagnostic'),
                (self.validation,self.train,c,name,48,None,None,1143,False,'diagnostic'),
                (self.train,self.validation,c,name,48,None,None,42,False,'diagnostic')]:
                with self.assertRaises(RuntimeError): e.validate_fit_scope(*args)
    def test_actual_426_metadata_all_positions_once_for_all_endpoints(self):
        audited={a['case_id']:a for a in s.read(s.CACHE/'preparation-receipt.json')['source_checks']}
        for row in self.d['rows']:
            a=audited[row['case_id']]
            for endpoint in [x for x in e.endpoints() if x['name'] in e.DIAGNOSTIC_NAMES]:
                source=endpoint['source']
                if source in ('output','geometry'):
                    n=int(row['generated_tokens']);indices=view_indices(n,endpoint['k'],endpoint['mode'])
                elif source=='sparse':
                    n=a['sparse_frames'];indices=grouped_indices(n,4,'interleaved') if endpoint.get('groups') else [np.arange(n)]
                elif source=='anchors':
                    n=int(np.sum(a['anchor_present']));indices=[np.array(g) for g in endpoint['partitions']]
                else:
                    self.assertEqual(np.flatnonzero(a['phase_mean_valid']).tolist(),[0,1,2]);n=108
                    indices=[np.concatenate([np.arange(k*36,(k+1)*36) for k in group]) for group in endpoint['partitions']]
                self.assertTrue(np.array_equal(np.sort(np.concatenate(indices)),np.arange(n)),(row['case_id'],endpoint['name']))
        subset=e.counts(dict(self.d,rows=self.train),[x for x in e.endpoints() if x['name'] in e.DIAGNOSTIC_NAMES])
        self.assertTrue(all(x['cases']==249 and x['independent_families']==42 for x in subset))
    def test_diagnostic_control_flow_mocked_no_real_fit(self):
        stored={};called=[]
        class Guard:
            deadline=time.time()+10**6
            def verify_bytes(self): pass
        def fakefit(train,validation,c,device,guard,name,seed):
            called.append(c['name']);return None,None,dict(best_epoch=1,history=[dict(lr=.001)])
        def fakeread(path):
            if str(path).endswith('pilot-receipt.json'): return self.pilot
            return stored[str(path)]
        with patch.object(e,'require_worker',return_value=Guard()),patch.object(e,'diagnostic_scope',return_value=scope()),\
            patch.object(e,'fit',side_effect=fakefit),patch.object(e,'predict',return_value=np.full(129,.5)),\
            patch.object(e,'read',side_effect=fakeread),patch.object(e,'save',side_effect=lambda p,v:stored.__setitem__(str(p),v)),\
            patch.object(e,'paired_ci',return_value={'mocked':True}):
            r=e.diagnostic('cpu')
        self.assertEqual(called,list(e.DIAGNOSTIC_NAMES));self.assertTrue(r['allfive_matched_groups_complete'])
        self.assertFalse(r['hyperparameter_selection']);self.assertFalse(r['refit']);self.assertEqual(r['outer_predictions'],0)
    def test_useful_signal_checkpoint_only_after_complete_pair(self):
        called=[];stored={}
        class Guard:
            deadline=time.time()+10**6
            def verify_bytes(self): pass
        def fakefit(train,validation,c,device,guard,name,seed):
            called.append(c['name']);return None,None,dict(best_epoch=1,history=[dict(lr=.001)])
        probs=np.array([.9 if r['historical_robust']=='True' else .1 for r in self.validation])
        def fakeread(path):
            if str(path).endswith('pilot-receipt.json'): return self.pilot
            return stored[str(path)]
        with patch.object(e,'require_worker',return_value=Guard()),patch.object(e,'diagnostic_scope',return_value=scope()),\
            patch.object(e,'fit',side_effect=fakefit),patch.object(e,'predict',side_effect=[np.full(129,.5),probs]),\
            patch.object(e,'read',side_effect=fakeread),patch.object(e,'save',side_effect=lambda p,v:stored.__setitem__(str(p),v)),\
            patch.object(e,'paired_ci',return_value={'mocked':True}):
            r=e.diagnostic('cpu')
        self.assertEqual(called,['output_whole','output_interleaved128'])
        self.assertEqual(r['stop_reason'],'useful_single_inner_signal_user_checkpoint')
        self.assertFalse(r['allfive_matched_groups_complete']);self.assertFalse(r['global_negative_allowed'])
    def test_useful_pair_rule_fixed_family_delta_and_LL(self):
        group=e.DIAGNOSTIC_GROUPS[0]
        control=dict(endpoint=group[0],metrics=dict(accuracy=11/22,logloss=.7,families=22))
        fragment=dict(endpoint=group[1],metrics=dict(accuracy=13/22,logloss=.7,families=22))
        self.assertFalse(e.useful_diagnostic_pair([control],group))
        self.assertTrue(e.useful_diagnostic_pair([control,fragment],group))
        fragment['metrics']['logloss']=.71;self.assertFalse(e.useful_diagnostic_pair([control,fragment],group))
        fragment['metrics'].update(accuracy=12/22,logloss=.69);self.assertFalse(e.useful_diagnostic_pair([control,fragment],group))
    def test_exclusive_launch_claim_preserves_STOP_and_does_not_anchor(self):
        with tempfile.TemporaryDirectory() as folder,patch.object(s,'CACHE',Path(folder)),\
            patch.dict(os.environ,{'FEATURE_FRAGMENTS_ATTEMPT':'screen01'}),patch.object(s,'require_diagnostic_gate',return_value={}),\
            patch.object(s,'digest',return_value='synthetic'):
            out=s.attempt_file('launch-claim.json').parent;out.mkdir(parents=True)
            stop=Path(folder)/'STOP';stop.write_bytes(b'old STOP\n')
            s.activate_diagnostic_once();self.assertFalse(stop.exists());self.assertEqual(s.attempt_file('prior-STOP').read_bytes(),b'old STOP\n')
            with self.assertRaises(FileExistsError): s.activate_diagnostic_once()
            self.assertFalse((Path(folder)/'budget.json').exists())
    def test_current_gate_closed_and_STOP_unchanged(self):
        stop=s.digest(s.CACHE/'STOP');budget=s.digest(s.CACHE/'budget.json')
        with patch.dict(os.environ,{'FEATURE_FRAGMENTS_ATTEMPT':'screen01'}):
            with self.assertRaises((RuntimeError,FileNotFoundError)): s.require_diagnostic_gate('diagnostic')
            with self.assertRaises(RuntimeError): s.require_diagnostic_gate('study')
        self.assertEqual(stop,s.digest(s.CACHE/'STOP'));self.assertEqual(budget,s.digest(s.CACHE/'budget.json'))
    def test_exact_fresh_gate_fixture_and_mutation_denials(self):
        original_cache=s.CACHE;b=s.budget();code=s.code_hashes()
        with tempfile.TemporaryDirectory() as folder:
            cache=Path(folder)/'cache';study=Path(folder)/'study';out=cache/'diagnostic/screen01'
            out.mkdir(parents=True);study.mkdir();(cache/'recovery/attempt02').mkdir(parents=True)
            for source,target in [(original_cache/'budget.json',cache/'budget.json'),
                (original_cache/'STOP',cache/'STOP'),
                (original_cache/'recovery/attempt02/pilot-receipt.json',cache/'recovery/attempt02/pilot-receipt.json'),
                (original_cache/'recovery/attempt02/neutral-resource-packet.json',cache/'recovery/attempt02/neutral-resource-packet.json')]:
                shutil.copyfile(source,target)
            (study/'SINGLE_INNER_PLAN_RU.md').write_text('CPU fixture only',encoding='utf-8')
            with patch.object(s,'CACHE',cache),patch.object(s,'STUDY',study),patch.object(s,'budget',return_value=b),\
                patch.dict(os.environ,{'FEATURE_FRAGMENTS_ATTEMPT':'screen01'}):
                s.save(out/'scope.json',scope());s.save(out/'CPU-checks.json',dict(failures=0,errors=0,source_code_hashes=code))
                s.save(out/'stage-manifest.json',{'fixture_only':True})
                p=dict(stage='diagnostic',attempt_id='screen01',code_hashes=code,scope_sha256=s.digest(out/'scope.json'),
                    budget_sha256=s.ORIGINAL_BUDGET_SHA,input_freeze_sha256=s.digest(s.FREEZE),
                    pilot_sha256=s.digest(cache/'recovery/attempt02/pilot-receipt.json'),
                    resource_packet_sha256=s.digest(cache/'recovery/attempt02/neutral-resource-packet.json'),
                    cpu_checks_sha256=s.digest(out/'CPU-checks.json'),stage_manifest_sha256=s.digest(out/'stage-manifest.json'),
                    plan_sha256=s.digest(study/'SINGLE_INNER_PLAN_RU.md'),preserved_history=[],prior_STOP_sha256=s.digest(cache/'STOP'))
                s.save(out/'neutral-pre-packet.json',p)
                review=dict(packet_sha256=s.digest(out/'neutral-pre-packet.json'),model='GPT-6.1 Sol',history='fork_none',verdict='APPROVE',allowed_stages=['diagnostic'])
                s.save(out/'fresh-pre-review.json',review)
                gate=dict(approved=True,allowed_stages=['diagnostic'],packet_sha256=review['packet_sha256'],
                    fresh_review_sha256=s.digest(out/'fresh-pre-review.json'),remarks_delivered_to_user=True,
                    resource_policy='best_effort_control_first_pair_prefix',unmeasured_validation_overhead_acknowledged=True,
                    endpoint_names=list(e.DIAGNOSTIC_NAMES))
                s.save(out/'root-run-gate.json',gate)
                s.require_diagnostic_gate('diagnostic',allow_archived_STOP=True)
                for key,value in [('code_hashes',{}),('input_freeze_sha256','wrong'),('cpu_checks_sha256','wrong'),
                    ('pilot_sha256','wrong'),('stage_manifest_sha256','wrong'),('budget_sha256','wrong'),('attempt_id','attempt02')]:
                    mutated=dict(p);mutated[key]=value;s.save(out/'neutral-pre-packet.json',mutated)
                    with self.assertRaises(RuntimeError): s.require_diagnostic_gate('diagnostic',allow_archived_STOP=True)
                s.save(out/'neutral-pre-packet.json',p)
                for key,value in [('approved',False),('remarks_delivered_to_user',False),('fresh_review_sha256','wrong'),
                    ('unmeasured_validation_overhead_acknowledged',False),('endpoint_names',[]),('allowed_stages',['study'])]:
                    mutated=dict(gate);mutated[key]=value;s.save(out/'root-run-gate.json',mutated)
                    with self.assertRaises(RuntimeError): s.require_diagnostic_gate('diagnostic',allow_archived_STOP=True)
                s.save(out/'root-run-gate.json',gate)
                with patch.object(s.time,'time',return_value=s.ORIGINAL_END-3600):
                    with self.assertRaises(TimeoutError): s.require_diagnostic_gate('diagnostic',allow_archived_STOP=True)
                (cache/'STOP').write_bytes(b'new human STOP')
                with self.assertRaises(RuntimeError): s.require_diagnostic_gate('diagnostic',allow_archived_STOP=True)
                (cache/'budget.json').write_bytes(b'new budget')
                with self.assertRaises(RuntimeError): s.require_diagnostic_gate('diagnostic',allow_archived_STOP=True)
    @unittest.skipUnless(os.name=='nt','Windows Job API')
    def test_actual_CPU_dummy_diagnostic_supervisor_STOP_after_exit(self):
        original_cache=s.CACHE;original_budget=s.budget();native_popen=subprocess.Popen
        with tempfile.TemporaryDirectory() as folder:
            cache=Path(folder);out=cache/'diagnostic/screen01';out.mkdir(parents=True)
            shutil.copyfile(original_cache/'budget.json',cache/'budget.json')
            (out/'neutral-pre-packet.json').write_text('{}',encoding='utf-8')
            budget_sha=s.digest(cache/'budget.json')
            marker=cache/'dummy-started'
            program='from pathlib import Path; import time; Path('+repr(str(marker))+').write_text(str(time.time())); time.sleep(.15)'
            def dummy_popen(args,**kwargs):
                self.assertIn('--stage',args);self.assertEqual(args[args.index('--stage')+1],'diagnostic')
                self.assertEqual(kwargs['creationflags']&0x4,0x4)
                return native_popen([sys.executable,'-c',program],**kwargs)
            with patch.object(s,'CACHE',cache),patch.object(s,'budget',return_value=original_budget),\
                patch.object(s,'activate_diagnostic_once',return_value={'job_source_sha256':s.digest(s.JOB_SOURCE)}),\
                patch.dict(os.environ,{'FEATURE_FRAGMENTS_ATTEMPT':'screen01'}),patch.object(s.subprocess,'Popen',side_effect=dummy_popen):
                r=s.supervised('diagnostic','cpu')
            self.assertEqual(r['returncode'],0);self.assertTrue(r['cleanup_complete']);self.assertTrue(r['owned_child_exited'])
            self.assertTrue(r['child_assigned_before_resume']);self.assertTrue(r['child_membership_verified']);self.assertTrue(r['kill_on_job_close'])
            self.assertTrue(marker.exists());self.assertTrue((cache/'STOP').exists())
            self.assertEqual(r['scientific_hard_deadline_unix'],s.ORIGINAL_END-3600)
            self.assertEqual(budget_sha,s.digest(cache/'budget.json'))

if __name__=='__main__':
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(DiagnosticChecks))
    s.save(s.CACHE/'diagnostic/screen01/CPU-checks.json',dict(tests_run=result.testsRun,failures=len(result.failures),errors=len(result.errors),
        source_code_hashes=s.code_hashes(),test_source_sha256=s.digest(__file__),scientific_fits=0,neural_inference=0,GPU=0,
        mocked_control_flow=True,actual_426_case_shape_metadata_coverage=True,
        failure_details=[str(x) for x in result.failures+result.errors]))
    raise SystemExit(0 if result.wasSuccessful() else 1)
