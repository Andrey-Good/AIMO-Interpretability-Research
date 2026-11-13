"""CPU metadata/math and mocked control flow only; no scientific fit/inference."""
import copy
import os
from pathlib import Path
import tempfile
import shutil
import subprocess
import sys
import ast
import threading
from types import SimpleNamespace
import time
import unittest
from unittest.mock import patch
import numpy as np
from research import feature_fragments_experiment as e
from research import feature_fragments__support as s
from research.feature_fragments_features import view_indices,grouped_indices
NATIVE_CPU_EVIDENCE=[]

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
        self.assertAlmostEqual(f['details'][0]['unmeasured_validation_forecast_seconds'],measured*129*49*1.5)
        self.assertFalse(f['validation_overhead_measured']);self.assertEqual(f['max_epochs'],48)
        f=e.diagnostic_forecast(['sparse_interleaved4'],self.pilot,self.d)
        self.assertEqual(f['details'][0]['split_uncertainty_multiplier'],2)
        self.assertEqual(f['details'][0]['validation_passes'],49)
        measured=s.read(s.CACHE/'diagnostic/screen05/scaler-cost.json')
        self.assertEqual(e.CPU_SCALER_FORECAST_SECONDS,measured['extra_seconds_by_source'])
        self.assertEqual(f['details'][0]['additive_float64_CPU_normalization_forecast_seconds'],e.CPU_SCALER_FORECAST_SECONDS['sparse'])
        self.assertAlmostEqual(f['projected_seconds'],f['training_only_seconds']+f['details'][0]['unmeasured_validation_forecast_seconds']+e.CPU_SCALER_FORECAST_SECONDS['sparse'])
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
        self.assertEqual(p['endpoint_names'],list(e.DIAGNOSTIC_GROUPS[0]));self.assertFalse(p['allfive_forecast_admitted'])
    def test_fixed_scope_no_tuning_outer_refit(self):
        c=e.configs(next(x for x in e.endpoints() if x['name']=='output_whole'))[1]
        name='diagnostic-screen05-output_whole-small16-inner1'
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
            patch.dict(os.environ,{'FEATURE_FRAGMENTS_ATTEMPT':'screen05'}),patch.object(s,'require_diagnostic_gate',return_value={'prior_STOP_sha256':'synthetic'}),\
            patch.object(s,'digest',return_value='synthetic'):
            out=s.attempt_file('launch-claim.json').parent;out.mkdir(parents=True)
            stop=Path(folder)/'STOP';stop.write_bytes(b'old STOP\n')
            s.activate_diagnostic_once();self.assertFalse(stop.exists());self.assertEqual(s.attempt_file('prior-STOP').read_bytes(),b'old STOP\n')
            with self.assertRaises(FileExistsError): s.activate_diagnostic_once()
            self.assertFalse((Path(folder)/'budget.json').exists())
    def test_current_gate_closed_and_STOP_unchanged(self):
        stop=s.digest(s.CACHE/'STOP');budget=s.digest(s.CACHE/'budget.json')
        with patch.dict(os.environ,{'FEATURE_FRAGMENTS_ATTEMPT':'screen05'}):
            with self.assertRaises((RuntimeError,FileNotFoundError)): s.require_diagnostic_gate('diagnostic')
            with self.assertRaises(RuntimeError): s.require_diagnostic_gate('study')
        self.assertEqual(stop,s.digest(s.CACHE/'STOP'));self.assertEqual(budget,s.digest(s.CACHE/'budget.json'))
    def test_exact_fresh_gate_fixture_and_mutation_denials(self):
        original_cache=s.CACHE;b=s.budget();code=s.code_hashes()
        with tempfile.TemporaryDirectory() as folder:
            cache=Path(folder)/'cache';study=Path(folder)/'study';out=cache/'diagnostic/screen05'
            out.mkdir(parents=True);study.mkdir();(cache/'recovery/attempt02').mkdir(parents=True)
            for source,target in [(original_cache/'budget.json',cache/'budget.json'),
                (original_cache/'STOP',cache/'STOP'),
                (original_cache/'recovery/attempt02/pilot-receipt.json',cache/'recovery/attempt02/pilot-receipt.json'),
                (original_cache/'recovery/attempt02/neutral-resource-packet.json',cache/'recovery/attempt02/neutral-resource-packet.json')]:
                shutil.copyfile(source,target)
            (study/'SINGLE_INNER_CENTRAL_MOMENTS_PLAN_RU.md').write_text('CPU fixture only',encoding='utf-8')
            with patch.object(s,'CACHE',cache),patch.object(s,'STUDY',study),patch.object(s,'DIAGNOSTIC_PLAN',study/'SINGLE_INNER_CENTRAL_MOMENTS_PLAN_RU.md'),patch.object(s,'budget',return_value=b),\
                patch.dict(os.environ,{'FEATURE_FRAGMENTS_ATTEMPT':'screen05'}):
                s.save(out/'scope.json',scope());s.save(out/'CPU-checks.json',dict(failures=0,errors=0,source_code_hashes=code))
                s.save(out/'stage-manifest.json',{'fixture_only':True})
                p=dict(stage='diagnostic',attempt_id='screen05',code_hashes=code,scope_sha256=s.digest(out/'scope.json'),
                    budget_sha256=s.ORIGINAL_BUDGET_SHA,input_freeze_sha256=s.digest(s.FREEZE),
                    pilot_sha256=s.digest(cache/'recovery/attempt02/pilot-receipt.json'),
                    resource_packet_sha256=s.digest(cache/'recovery/attempt02/neutral-resource-packet.json'),
                    cpu_checks_sha256=s.digest(out/'CPU-checks.json'),stage_manifest_sha256=s.digest(out/'stage-manifest.json'),
                    plan_sha256=s.digest(study/'SINGLE_INNER_CENTRAL_MOMENTS_PLAN_RU.md'),job_source_sha256=s.digest(s.JOB_SOURCE),preserved_history=[],prior_STOP_sha256=s.digest(cache/'STOP'))
                s.save(out/'neutral-pre-packet.json',p)
                review=dict(packet_sha256=s.digest(out/'neutral-pre-packet.json'),model='GPT-6.1 Sol',history='fork_none',verdict='APPROVE',allowed_stages=['diagnostic'])
                s.save(out/'fresh-pre-review.json',review)
                gate=dict(approved=True,allowed_stages=['diagnostic'],packet_sha256=review['packet_sha256'],
                    fresh_review_sha256=s.digest(out/'fresh-pre-review.json'),remarks_delivered_to_user=True,
                    resource_policy='best_effort_control_first_pair_prefix',unmeasured_validation_overhead_acknowledged=True,
                    endpoint_names=list(e.DIAGNOSTIC_NAMES))
                s.save(out/'root-run-gate.json',gate)
                validated=s.require_diagnostic_gate('diagnostic',allow_archived_STOP=True)
                self.assertEqual(validated['_packet_entry']['sha256'],s.digest(out/'neutral-pre-packet.json'))
                self.assertEqual(validated['_stage_manifest'],{'fixture_only':True,'scientific_post_review_accepted':False,'fresh_POST_required':True})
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
            cache=Path(folder);out=cache/'diagnostic/screen05';out.mkdir(parents=True)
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
                patch.object(s,'require_diagnostic_gate',return_value={'job_source_sha256':s.digest(s.JOB_SOURCE)}),\
                patch.object(s,'activate_diagnostic_once',side_effect=lambda ownership:(ownership.update(claim_owned=True) or {'job_source_sha256':s.digest(s.JOB_SOURCE),'_packet_entry':{'sha256':'synthetic'}})),\
                patch.dict(os.environ,{'FEATURE_FRAGMENTS_ATTEMPT':'screen05'}),patch.object(s.subprocess,'Popen',side_effect=dummy_popen):
                r=s.supervised('diagnostic','cpu')
            self.assertEqual(r['returncode'],0);self.assertTrue(r['cleanup_complete']);self.assertTrue(r['owned_child_exited'])
            self.assertTrue(r['child_assigned_before_resume']);self.assertTrue(r['child_membership_verified']);self.assertTrue(r['kill_on_job_close'])
            self.assertTrue(marker.exists());self.assertTrue((cache/'STOP').exists())
            self.assertEqual(r['scientific_hard_deadline_unix'],s.ORIGINAL_END-3600)
            self.assertEqual(budget_sha,s.digest(cache/'budget.json'))
            NATIVE_CPU_EVIDENCE.append(dict(kind='normal_diagnostic_dummy',receipt=r,marker_started=True,budget_unchanged=True,STOP_after_exit=True))
    def test_atomic_STOP_replacement_before_move_preserved_and_cancelled(self):
        native_rename=Path.rename
        with tempfile.TemporaryDirectory() as folder,patch.object(s,'CACHE',Path(folder)),patch.dict(os.environ,{'FEATURE_FRAGMENTS_ATTEMPT':'screen05'}):
            out=s.attempt_file('prior-STOP').parent;out.mkdir(parents=True);s.runtime_packet_path().write_text('{}')
            stop=Path(folder)/'STOP';stop.write_bytes(b'old STOP');expected=s.digest(stop)
            def race(path,target):
                if path==stop: stop.write_bytes(b'new human STOP')
                return native_rename(path,target)
            with patch.object(s,'require_diagnostic_gate',return_value={'prior_STOP_sha256':expected}),patch.object(Path,'rename',race):
                with self.assertRaises(RuntimeError): s.activate_diagnostic_once()
            self.assertEqual(s.attempt_file('prior-STOP').read_bytes(),b'new human STOP')
            self.assertEqual(stop.read_bytes(),b'new human STOP');self.assertTrue(s.attempt_file('launch-claim.json').exists())
    def test_new_STOP_after_move_not_deleted_or_overwritten(self):
        native_rename=Path.rename
        with tempfile.TemporaryDirectory() as folder,patch.object(s,'CACHE',Path(folder)),patch.dict(os.environ,{'FEATURE_FRAGMENTS_ATTEMPT':'screen05'}):
            out=s.attempt_file('prior-STOP').parent;out.mkdir(parents=True);s.runtime_packet_path().write_text('{}')
            stop=Path(folder)/'STOP';stop.write_bytes(b'old STOP');expected=s.digest(stop)
            def race(path,target):
                result=native_rename(path,target)
                if path==stop: stop.write_bytes(b'new human STOP')
                return result
            with patch.object(s,'require_diagnostic_gate',return_value={'prior_STOP_sha256':expected}),patch.object(Path,'rename',race):
                with self.assertRaises(RuntimeError): s.activate_diagnostic_once()
            self.assertEqual(s.attempt_file('prior-STOP').read_bytes(),b'old STOP');self.assertEqual(stop.read_bytes(),b'new human STOP')
    def _native_supervisor_failure(self,kind):
        original_budget=s.budget();native_popen=subprocess.Popen
        with tempfile.TemporaryDirectory() as folder:
            cache=Path(folder);out=cache/'diagnostic/screen05';out.mkdir(parents=True)
            shutil.copyfile(s.CACHE/'budget.json',cache/'budget.json');(out/'neutral-pre-packet.json').write_text('{}')
            stop=cache/'STOP';stop.write_bytes(b'old STOP');old=s.digest(stop);marker=cache/'resumed'
            packet=dict(job_source_sha256=s.digest(s.JOB_SOURCE),prior_STOP_sha256=old,_packet_entry={'sha256':'synthetic'})
            program='from pathlib import Path; import time; Path('+repr(str(marker))+').write_text("resumed"); time.sleep(30)'
            children=[];native_job=s.diagnostic_job
            def factory(module,path):
                job=native_job(module,path)
                if kind=='assignment_failure': job.kernel.AssignProcessToJobObject=lambda *args:False
                elif kind=='expired_deadline':
                    native_member=job.kernel.IsProcessInJob
                    def member(*args):
                        result=native_member(*args);clock.return_value=s.ORIGINAL_END-s.FINAL_RESERVE_SECONDS;return result
                    job.kernel.IsProcessInJob=member
                elif kind=='post_assignment_STOP':
                    native_member=job.kernel.IsProcessInJob
                    def member(*args):
                        result=native_member(*args);stop.write_bytes(b'new human STOP');return result
                    job.kernel.IsProcessInJob=member
                return job
            def dummy_popen(args,**kwargs):
                if kind=='Popen_failure': raise OSError('CPU injected postactivation failure')
                child=native_popen([sys.executable,'-c',program],**kwargs);children.append(child);return child
            with patch.object(s.time,'time',return_value=time.time()) as clock,patch.object(s,'CACHE',cache),patch.object(s,'budget',return_value=original_budget),\
                patch.object(s,'require_diagnostic_gate',return_value=packet),patch.dict(os.environ,{'FEATURE_FRAGMENTS_ATTEMPT':'screen05'}),\
                patch.object(s,'diagnostic_job',side_effect=factory),patch.object(s.subprocess,'Popen',side_effect=dummy_popen):
                with self.assertRaises((RuntimeError,OSError,TimeoutError)): s.supervised('diagnostic','cpu')
                receipt=s.read(out/'supervisor-diagnostic.json')
            self.assertFalse(marker.exists());self.assertTrue(receipt['cleanup_complete']);self.assertTrue(receipt['owned_child_exited'])
            self.assertTrue(all(child.poll() is not None for child in children));self.assertEqual((out/'prior-STOP').read_bytes(),b'old STOP')
            self.assertEqual(stop.read_bytes(),b'new human STOP' if kind=='post_assignment_STOP' else b'old STOP')
            self.assertEqual(s.digest(cache/'budget.json'),s.ORIGINAL_BUDGET_SHA)
            NATIVE_CPU_EVIDENCE.append(dict(kind=kind,receipt=receipt,child_pids=[c.pid for c in children],
                owned_returncodes=[c.returncode for c in children],resumed_marker_present=False,
                moved_STOP_preserved=True,current_STOP_preserved=True,budget_unchanged=True))
    @unittest.skipUnless(os.name=='nt','Windows Job API')
    def test_native_postactivation_Popen_failure_restores_STOP(self): self._native_supervisor_failure('Popen_failure')
    @unittest.skipUnless(os.name=='nt','Windows Job API')
    def test_native_assignment_failure_kills_owned_suspended_child(self): self._native_supervisor_failure('assignment_failure')
    @unittest.skipUnless(os.name=='nt','Windows Job API')
    def test_native_NEW_STOP_after_membership_blocks_ResumeThread(self): self._native_supervisor_failure('post_assignment_STOP')
    def test_helper_mutation_rejected_before_activation(self):
        original_budget=s.budget()
        with tempfile.TemporaryDirectory() as folder,patch.object(s,'CACHE',Path(folder)),\
            patch.object(s,'budget',return_value=original_budget),patch.dict(os.environ,{'FEATURE_FRAGMENTS_ATTEMPT':'screen05'}),\
            patch.object(s,'require_diagnostic_gate',return_value={'job_source_sha256':'wrong'}),patch.object(s,'activate_diagnostic_once') as activate:
            out=s.attempt_file('supervisor-diagnostic.json').parent;out.mkdir(parents=True)
            stop=Path(folder)/'STOP';stop.write_bytes(b'old STOP')
            with self.assertRaises(RuntimeError): s.supervised('diagnostic','cpu')
            self.assertEqual(activate.call_count,0);self.assertEqual(stop.read_bytes(),b'old STOP')
            self.assertFalse(s.attempt_file('launch-claim.json').exists())
    def test_replay_preserves_existing_supervisor_receipt(self):
        with tempfile.TemporaryDirectory() as folder,patch.object(s,'CACHE',Path(folder)),patch.dict(os.environ,{'FEATURE_FRAGMENTS_ATTEMPT':'screen05'}):
            path=s.attempt_file('supervisor-diagnostic.json');path.parent.mkdir(parents=True);path.write_bytes(b'original receipt')
            with self.assertRaises(RuntimeError): s.supervised('diagnostic','cpu')
            self.assertEqual(path.read_bytes(),b'original receipt');self.assertFalse((Path(folder)/'STOP').exists())
    def test_validation_guard_no_history_rehash_and_live_boundary_STOP(self):
        with tempfile.TemporaryDirectory() as folder,patch.dict(os.environ,{'FEATURE_FRAGMENTS_ATTEMPT':'screen05','FEATURE_FRAGMENTS_SUPERVISED':'identity'}):
            p=Path(folder)/'gate';p.write_bytes(b'approved');stop=Path(folder)/'STOP'
            manifest=dict(files=[dict(path=str(p.resolve()),sha256=s.digest(p),stamp=s.stamp(p))])
            with patch.object(s,'digest',wraps=s.digest) as hashes,patch.object(s,'require_gate',side_effect=AssertionError('No repeated history gate')):
                guard=s.RuntimeGuard(manifest,time.time()+30,stop);guard.protected_stage='diagnostic'
                guard.runtime_boundary_paths=[p];guard.runtime_packet_sha256='identity'
                for _ in range(50): guard.require_protected();guard.allocation('cpu')
                self.assertEqual(hashes.call_count,1);guard.verify_bytes();self.assertEqual(hashes.call_count,2)
                p.write_bytes(b'revoked')
                with self.assertRaises(RuntimeError): guard.allocation('cpu')
                stop.write_bytes(b'human STOP')
                with self.assertRaises(RuntimeError): guard.require_protected()
    def _mock_signal_at(self,where):
        stored={};called=[]
        class Guard:
            deadline=time.time()+10**6
            def verify_bytes(self): pass
        probs=np.array([.9 if r['historical_robust']=='True' else .1 for r in self.validation])
        def fakefit(train,validation,c,device,guard,name,seed):
            called.append(c['name']);return None,None,dict(best_epoch=1,history=[dict(lr=.001)])
        def fakepredict(*args): return probs if len(called)==where else np.full(129,.5)
        def fakeread(path):
            return self.pilot if str(path).endswith('pilot-receipt.json') else stored[str(path)]
        with patch.object(e,'require_worker',return_value=Guard()),patch.object(e,'diagnostic_scope',return_value=scope()),\
            patch.object(e,'fit',side_effect=fakefit),patch.object(e,'predict',side_effect=fakepredict),\
            patch.object(e,'read',side_effect=fakeread),patch.object(e,'save',side_effect=lambda p,v:stored.__setitem__(str(p),v)),\
            patch.object(e,'paired_ci',return_value={'mocked':True}):
            return e.diagnostic('cpu'),called
    def test_fifth_pair_useful_never_globalnegative_or_scientifically_accepted(self):
        r,called=self._mock_signal_at(10)
        self.assertTrue(r['allfive_matched_groups_complete']);self.assertTrue(r['predefined_useful_signal'])
        self.assertFalse(r['global_negative_allowed']);self.assertFalse(r['limited_no_predefined_signal_observed'])
        self.assertFalse(r['scientific_post_review_accepted']);self.assertTrue(r['fresh_POST_required']);self.assertEqual(len(called),10)
    def test_optional_contiguous_useful_reflected_in_final_signal(self):
        r,called=self._mock_signal_at(11)
        self.assertEqual(len(called),11);self.assertTrue(r['predefined_useful_signal']);self.assertFalse(r['global_negative_allowed'])
        self.assertFalse(r['limited_no_predefined_signal_observed']);self.assertEqual(r['stop_reason'],'useful_optional_output_signal_user_checkpoint')
    def test_nosignal_allfive_only_limited_observation_not_globalnegative(self):
        r,called=self._mock_signal_at(99)
        self.assertTrue(r['limited_no_predefined_signal_observed']);self.assertFalse(r['global_negative_allowed'])
        self.assertFalse(r['scientific_post_review_accepted']);self.assertEqual(r['permitted_description'],'No predefined signal observed in this fixedsingleinner diagnostic')
    def test_runtime_fit_receipt_post_metadata_without_predictor_edits(self):
        with tempfile.TemporaryDirectory() as folder,patch.object(s,'CACHE',Path(folder)),patch.dict(os.environ,{'FEATURE_FRAGMENTS_ATTEMPT':'screen05'}):
            path=Path(folder)/'fits/diagnostic-screen05-output_whole.json';value=dict(status='complete')
            s.save(path,value);receipt=s.read(path)
            self.assertFalse(receipt['scientific_post_review_accepted']);self.assertTrue(receipt['fresh_POST_required'])
            self.assertEqual(value,dict(status='complete'))
    def test_snapshot_hash_and_parse_same_single_read_bytes(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'manifest';approved=b'{"files":[],"version":"approved"}';path.write_bytes(approved)
            sha=s.digest(path);native=Path.read_bytes;calls=[]
            def read_once(p):
                if p==path.resolve():
                    calls.append(p);return approved if len(calls)==1 else b'{"files":[],"version":"altered"}'
                return native(p)
            with patch.object(Path,'read_bytes',read_once): value,entry=s.file_snapshot(path,sha)
            self.assertEqual(value['version'],'approved');self.assertEqual(entry['sha256'],sha);self.assertEqual(len(calls),1)
    def test_snapshot_rejects_change_during_read(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'manifest';path.write_bytes(b'{"files":[]}');sha=s.digest(path);native=Path.read_bytes
            def changed(p):
                data=native(p)
                if p==path.resolve(): p.write_bytes(b'{"files":[],"replacement":true}')
                return data
            with patch.object(Path,'read_bytes',changed):
                with self.assertRaises(RuntimeError): s.file_snapshot(path,sha)
    def test_closed_gate_between_semantic_validation_and_guard_fails(self):
        with tempfile.TemporaryDirectory() as folder,patch.dict(os.environ,{'FEATURE_FRAGMENTS_ATTEMPT':'screen05'}):
            path=Path(folder)/'gate';path.write_bytes(b'{"approved":true}')
            _,frozen=s.file_snapshot(path)
            p=dict(_packet_entry={'sha256':'validated'},_budget={'absolute_deadline_unix':s.ORIGINAL_END},
                _stage_manifest={'files':[]},_boundary_entries=[frozen],_fixed_entries=[])
            def checked(stage):
                path.write_bytes(b'{"approved":false}');return p
            with patch.object(s,'require_gate',side_effect=checked),patch.dict(os.environ,{'FEATURE_FRAGMENTS_SUPERVISED':'validated'}):
                with self.assertRaises(RuntimeError): s.require_worker('diagnostic')
    def test_manifest_change_after_snapshot_before_guard_fails(self):
        with tempfile.TemporaryDirectory() as folder,patch.dict(os.environ,{'FEATURE_FRAGMENTS_ATTEMPT':'screen05','FEATURE_FRAGMENTS_SUPERVISED':'validated'}):
            path=Path(folder)/'manifest';path.write_bytes(b'{"files":[]}');manifest,entry=s.file_snapshot(path)
            p=dict(_packet_entry={'sha256':'validated'},_budget={'absolute_deadline_unix':s.ORIGINAL_END},
                _stage_manifest=manifest,_boundary_entries=[],_fixed_entries=[entry])
            path.write_bytes(b'{"files":[],"new":true}')
            with patch.object(s,'require_gate',return_value=p):
                with self.assertRaises(RuntimeError): s.require_worker('diagnostic')
    def test_duplicate_manifest_paths_conflict_rejected_identical_permitted(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'file';path.write_bytes(b'valid');entry=dict(path=str(path.resolve()),sha256=s.digest(path),stamp=s.stamp(path))
            guard=s.RuntimeGuard({'files':[entry,dict(entry)]},time.time()+30,Path(folder)/'STOP');self.assertEqual(len(guard.entries),1)
            with self.assertRaises(RuntimeError): s.RuntimeGuard({'files':[entry,dict(entry,sha256='altered')]},time.time()+30,Path(folder)/'STOP')
    @unittest.skipUnless(os.name=='nt','Windows Job API')
    def test_native_two_concurrent_launchers_ONEchild_loser_noSTOP_or_receipt(self):
        original_budget=s.budget();native_popen=subprocess.Popen;native_factory=s.diagnostic_job
        with tempfile.TemporaryDirectory() as folder:
            cache=Path(folder);out=cache/'diagnostic/screen05';out.mkdir(parents=True)
            shutil.copyfile(s.CACHE/'budget.json',cache/'budget.json');(out/'neutral-pre-packet.json').write_text('{}')
            stop=cache/'STOP';stop.write_bytes(b'old STOP');expected=s.digest(stop);marker=cache/'child-started'
            packet=dict(job_source_sha256=s.digest(s.JOB_SOURCE),prior_STOP_sha256=expected,_packet_entry={'sha256':'synthetic'})
            barrier=threading.Barrier(2);children=[];results=[];errors=[]
            def factory(module,path):
                job=native_factory(module,path);barrier.wait(timeout=5);return job
            program='from pathlib import Path; import time; Path('+repr(str(marker))+').write_text("one"); time.sleep(.3)'
            def dummy(args,**kwargs):
                child=native_popen([sys.executable,'-c',program],**kwargs);children.append(child);return child
            def launcher():
                try: results.append(s.supervised('diagnostic','cpu'))
                except BaseException as exc: errors.append(exc)
            with patch.object(s.time,'time',return_value=time.time()) as clock,patch.object(s,'CACHE',cache),patch.object(s,'budget',return_value=original_budget),\
                patch.object(s,'require_diagnostic_gate',return_value=packet),patch.dict(os.environ,{'FEATURE_FRAGMENTS_ATTEMPT':'screen05'}),\
                patch.object(s,'diagnostic_job',side_effect=factory),patch.object(s.subprocess,'Popen',side_effect=dummy),\
                patch.object(s,'restore_diagnostic_stop',wraps=s.restore_diagnostic_stop) as restores:
                threads=[threading.Thread(target=launcher) for _ in range(2)]
                for t in threads:t.start()
                for t in threads:t.join(timeout=10)
                self.assertTrue(all(not t.is_alive() for t in threads));self.assertEqual(restores.call_count,0)
            self.assertEqual(len(children),1);self.assertEqual(len(results),1);self.assertEqual(len(errors),1);self.assertIsInstance(errors[0],FileExistsError)
            winner=s.read(out/'supervisor-diagnostic.json');self.assertEqual(winner['child_pid'],children[0].pid);self.assertEqual(winner['status'],'exited')
            self.assertEqual(winner['returncode'],0);self.assertTrue(winner['cleanup_complete']);self.assertTrue(winner['owned_child_exited'])
            self.assertTrue((out/'launch-claim.json').exists());self.assertEqual((out/'prior-STOP').read_bytes(),b'old STOP')
            self.assertEqual(stop.read_text(encoding='utf-8').strip(),'single-inner diagnostic checkpoint; no automatic next stage');self.assertTrue(marker.exists())
            self.assertEqual(s.digest(cache/'budget.json'),s.ORIGINAL_BUDGET_SHA)
            NATIVE_CPU_EVIDENCE.append(dict(kind='two_concurrent_launchers',winner_receipt=winner,children_created=1,
                losing_exception='FileExistsError',loser_restore_calls=0,winner_receipt_preserved=True,STOP_preserved=True,claim_preserved=True))
    def test_fit_receipt_OBJECT_POSTflags_survive_checkpoint_serialization_NOFIT(self):
        import torch
        from research import feature_fragments_predictor as predictor
        tree=ast.parse(Path(predictor.__file__).read_text(encoding='utf-8'))
        node=next(n.value for n in ast.walk(tree) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='receipt' for t in n.targets))
        env=dict(name='synthetic-metadata-only',config={},seed=1143,history=[],best_epoch=1,scale=SimpleNamespace(fitted_families=['f']),
            train=[{'case_id':'t'}],validation=[{'case_id':'v'}],free_min=None,max_epochs=48,PATIENCE=8,time=time,began=time.monotonic(),pilot=False,stop='explicit_max48')
        receipt=eval(compile(ast.Expression(node),'<receipt metadata>','eval'),env)
        self.assertFalse(receipt['scientific_post_review_accepted']);self.assertTrue(receipt['fresh_POST_required'])
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'metadata-checkpoint.pt';torch.save({'state':{},'receipt':receipt},path)
            saved=torch.load(path,weights_only=False);self.assertFalse(saved['receipt']['scientific_post_review_accepted']);self.assertTrue(saved['receipt']['fresh_POST_required'])


    @unittest.skipUnless(os.name=='nt','Windows Job API')
    def test_native_expired_cutoff_after_membership_blocks_ResumeThread(self): self._native_supervisor_failure('expired_deadline')
    def _repeated_pair_admission(self,after_control):
        stored={};called=[];forecasts=[]
        class Guard:
            protected_stage='diagnostic'
            deadline=time.time()+10**6
            def check(self): pass
            def verify_bytes(self): pass
        guard=Guard();original_forecast=e.diagnostic_forecast
        def forecast(names,pilot,d):
            forecasts.append(list(names));return original_forecast(names,pilot,d)
        def fakefit(train,validation,c,device,guard,name,seed):
            if not after_control or called: guard.deadline=time.time()+1
            e.fit_admission(c,len(train),48,guard,name)
            called.append(c['name']);return None,None,dict(best_epoch=1,history=[dict(lr=.001)])
        def fakeread(path):
            if str(path).endswith('pilot-receipt.json'): return self.pilot
            return stored[str(path)]
        with patch.object(e,'require_worker',return_value=guard),patch.object(e,'diagnostic_scope',return_value=scope()),\
            patch.object(e,'fit',side_effect=fakefit),patch.object(e,'predict',return_value=np.full(129,.5)),\
            patch.object(e,'diagnostic_forecast',side_effect=forecast),patch.object(e,'read',side_effect=fakeread),\
            patch.object(e,'save',side_effect=lambda p,v:stored.__setitem__(str(p),v)),patch.object(e,'paired_ci') as paired:
            result=e.diagnostic('cpu')
        self.assertEqual(called,['output_whole'] if after_control else [])
        self.assertEqual([r['endpoint'] for r in result['results']],called)
        self.assertEqual(result['completed_groups'],[]);self.assertFalse(result['predefined_useful_signal'])
        self.assertEqual(result['stop_reason'],'unfinished_matched_group_resource_inadmissible');self.assertEqual(paired.call_count,0)
        admitted=[v for k,v in stored.items() if 'fit-admission-' in k]
        self.assertEqual(admitted[-1]['pending_endpoints'],['output_interleaved128'] if after_control else list(e.DIAGNOSTIC_GROUPS[0]))
        self.assertFalse(admitted[-1]['admitted']);self.assertEqual(admitted[-1]['forecast']['details'][0]['validation_passes'],49)
        self.assertGreater(admitted[-1]['forecast']['stage_overhead_seconds'],600)
    def test_repeated_pair_admission_decreased_time_before_control_NOFIT(self): self._repeated_pair_admission(False)
    def test_repeated_pair_admission_after_control_preserves_incomplete_NOcomparison(self): self._repeated_pair_admission(True)
    def test_fit_admission_rejects_missing_or_wrong_pending_scope(self):
        c=e.configs(next(x for x in e.endpoints() if x['name']=='output_whole'))[1]
        guard=SimpleNamespace(protected_stage='diagnostic',deadline=time.time()+10**6,check=lambda:None)
        for pending in (None,[],['output_whole'],list(e.DIAGNOSTIC_GROUPS[1]),list(reversed(e.DIAGNOSTIC_GROUPS[0]))):
            guard.diagnostic_pending_endpoints=pending
            with self.assertRaises(RuntimeError): e.fit_admission(c,249,48,guard,'synthetic')

if __name__=='__main__':
    from research.tests.test_feature_fragments_scale_central_moments import CentralMomentChecks
    result=unittest.TextTestRunner(verbosity=2).run(unittest.TestSuite([
        unittest.defaultTestLoader.loadTestsFromTestCase(DiagnosticChecks),
        unittest.defaultTestLoader.loadTestsFromTestCase(CentralMomentChecks)]))
    s.save(s.CACHE/'diagnostic/screen05/CPU-checks.json',dict(tests_run=result.testsRun,failures=len(result.failures),errors=len(result.errors),
        source_code_hashes=s.code_hashes(),test_source_sha256=s.digest(__file__),scientific_fits=0,neural_inference=0,GPU=0,
        mocked_control_flow=True,actual_426_case_shape_metadata_coverage=True,
        native_CPU_evidence=NATIVE_CPU_EVIDENCE,STOP_atomic_race_tests=True,
        postactivation_failure_cleanup_tests=True,helper_pre_activation_binding_test=True,
        fifth_pair_and_optional_usefulflag_regressions=True,history_hash_entry_exit_not_each_predict=True,
        central_moment_float64_math_tests=6,weighted_coordinate_missing_mass=True,
        validation_not_loaded_or_used=True,final_GRU_input_float32_only_after_standardization=True,
        failure_details=[str(x) for x in result.failures+result.errors]))
    raise SystemExit(0 if result.wasSuccessful() else 1)
