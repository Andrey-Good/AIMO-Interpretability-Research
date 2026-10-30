"""CPU only: synthetic math/guards and actual audited source contract, no fit."""
import json
import importlib.util
import os
from pathlib import Path
import tempfile
import subprocess
import sys
import time
import unittest
from unittest.mock import patch
import numpy as np
import torch
from research.feature_fragments_features import view_indices,grouped_indices,fp16_bits,Scale,arrays,views
from research.feature_fragments_predictor import Head,mass_for,scores,fit
from research.feature_fragments_experiment import endpoints,configs,inner_splits,counts,resource_forecast
from research.feature_fragments__support import RuntimeGuard,digest,stamp,snapshot,CACHE,JOB_SOURCE,code_hashes,save,require_gate

class FragmentChecks(unittest.TestCase):
    def test_all_positions_once(self):
        for n in (1,2,31,32,63,64,65,128,129,1001,8192):
            for k in (16,32,64,128):
                for mode in ('contiguous','interleaved'):
                    ix=view_indices(n,k,mode)
                    self.assertEqual(len(ix),(n+k-1)//k)
                    self.assertTrue(np.array_equal(np.sort(np.concatenate(ix)),np.arange(n)))
                    self.assertLessEqual(max(map(len,ix)),k)
        self.assertEqual([x.tolist() for x in view_indices(10,4,'interleaved')],[[0,3,6,9],[1,4,7],[2,5,8]])
    def test_sparse_groups(self):
        for groups in (1,2,3,4,8):
            for mode in ('contiguous','interleaved'):
                ix=grouped_indices(32,groups,mode)
                self.assertEqual(len(ix),groups)
                self.assertTrue(np.array_equal(np.sort(np.concatenate(ix)),np.arange(32)))
    def test_uint16_native_bits(self):
        values=np.array([-2.,0.,1.,3.5],dtype='<f2')
        self.assertTrue(np.array_equal(fp16_bits(values.view('<u2')),values.astype(np.float32)))
        with self.assertRaises(ValueError): fp16_bits(np.array([0x7c00],dtype='<u2'))
    def test_family_case_position_mass(self):
        rows=[dict(case_id='a1',family_id='a'),dict(case_id='a2',family_id='a'),dict(case_id='b1',family_id='b')]
        w=mass_for(rows);self.assertEqual(w,{'a1':.25,'a2':.25,'b1':.5})
        for mode in ('contiguous','interleaved'):
            self.assertAlmostEqual(sum(w[r['case_id']]*len(v)/10 for r in rows for v in view_indices(10,4,mode)),1.)
    def test_per_view_BCE_is_not_pooled_BCE(self):
        p=np.array([.2,.8]);self.assertGreater(-np.log(p).mean(),-np.log(p.mean()))
    def test_train_only_scaler_equal_family_case(self):
        rows=[dict(case_id='a1',family_id='a',x=np.array([[0.],[0.]])),
            dict(case_id='a2',family_id='a',x=np.array([[2.]])),dict(case_id='b1',family_id='b',x=np.array([[10.]]))]
        with patch('research.feature_fragments_features.arrays',side_effect=lambda r,c:(r['x'],None,np.zeros(8))):
            scale=Scale().fit(rows,{'source':'output'})
        self.assertAlmostEqual(float(scale.mean[0]),5.5)
        self.assertAlmostEqual(float(scale.std[0]),np.sqrt(20.75),places=5)
        self.assertEqual(scale.fitted_families,['a','b'])
        self.assertTrue(np.isfinite(scale.transform(np.array([[np.nan]]))).all())
    def test_family_probability_and_fixed_threshold(self):
        rows=[dict(family_id='a',historical_robust='True'),dict(family_id='a',historical_robust='True'),
            dict(family_id='b',historical_robust='False')]
        m,ids,y,p=scores(rows,[.2,.8,.4]);self.assertEqual(m['accuracy'],1.)
        self.assertEqual(ids,['a','b']);self.assertTrue(np.allclose(p,[.5,.4]));self.assertEqual(m['threshold'],.5)
    def test_microbatch_gradient_equivalence_no_optimizer(self):
        torch.manual_seed(123);c=configs(next(e for e in endpoints() if e['name']=='output_interleaved64'))[0]
        model=Head(3,c);model.eval();before={k:v.clone() for k,v in model.state_dict().items()}
        seq=[torch.randn(n,3) for n in (4,3,3)];cov=torch.zeros(3,8);mass=torch.tensor([.4,.3,.3])
        loss=(torch.nn.functional.binary_cross_entropy_with_logits(model(seq,cov),torch.ones(3),reduction='none')*mass).sum()
        loss.backward();full={k:p.grad.clone() for k,p in model.named_parameters()};model.zero_grad()
        for i in range(3):
            (torch.nn.functional.binary_cross_entropy_with_logits(model([seq[i]],cov[i:i+1]),torch.ones(1))*mass[i]).backward()
        for k,p in model.named_parameters(): self.assertTrue(torch.allclose(full[k],p.grad,atol=2e-7,rtol=2e-6),k)
        for k,v in model.state_dict().items(): self.assertTrue(torch.equal(v,before[k]))
    def test_lightguard_does_not_hash_every_batch(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)/'data';p.write_bytes(b'abc')
            manifest={'files':[dict(path=str(p.resolve()),sha256=digest(p),stamp=stamp(p))]}
            with patch('research.feature_fragments__support.digest',wraps=digest) as h:
                g=RuntimeGuard(manifest,time.time()+30,Path(folder)/'STOP')
                for _ in range(50): g.check([p])
                self.assertEqual(h.call_count,1)
                g.verify_bytes();self.assertEqual(h.call_count,2)
            p.write_bytes(b'longer')
            with self.assertRaises(RuntimeError): g.check([p])
    def test_final_bytes_catch_restored_timestamp_mutation(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)/'data';p.write_bytes(b'abc');s=p.stat()
            g=RuntimeGuard({'files':[dict(path=str(p.resolve()),sha256=digest(p),stamp=stamp(p))]},time.time()+30,Path(folder)/'STOP')
            p.write_bytes(b'xyz');os.utime(p,ns=(s.st_atime_ns,s.st_mtime_ns))
            with self.assertRaises(RuntimeError): g.verify_bytes()
    def test_STOP_deadline_and_unprotected_fit(self):
        with tempfile.TemporaryDirectory() as folder:
            stop=Path(folder)/'STOP';g=RuntimeGuard({'files':[]},time.time()+30,stop)
            with self.assertRaises(RuntimeError): g.require_protected()
            stop.write_text('human stop')
            with self.assertRaises(RuntimeError): g.check()
            stop.unlink();g.deadline=time.time()-1
            with self.assertRaises(TimeoutError): g.allocation('cpu')
        with self.assertRaises(RuntimeError): fit([],[],{},'cpu',None,'blocked')
    def test_frozen_family_splits(self):
        d=snapshot();self.assertEqual(len(d['rows']),426)
        for outer in d['folds']:
            seen=[]
            for tr,va in inner_splits(d,outer):
                self.assertFalse(set(tr)&set(va));self.assertFalse(set(tr+va)&set(outer['test']));seen+=va
            self.assertEqual(sorted(seen),sorted(outer['train']+outer['validation']))
    def test_actual_views_phase_masks_and_coverage(self):
        d=snapshot();row=d['rows'][0];audit=json.loads((CACHE/'preparation-receipt.json').read_text(encoding='utf-8'))
        self.assertEqual(audit['phase_presence_cases'],{'Q':426,'R':426,'A':426})
        self.assertFalse(audit['full_answer_h_available'])
        for name in ('output_interleaved64','geometry_contiguous128','sparse_interleaved3','anchors_pair02_remainder','phase_pair02_remainder','phase_q_historical'):
            e=next(e for e in endpoints() if e['name']==name);x,ix,c=views(row,e)
            self.assertTrue(np.array_equal(np.sort(np.concatenate(ix)),np.arange(len(x))))
            self.assertTrue(np.isfinite(x).all());self.assertEqual(len(c),8)
            if e['source']=='phase': self.assertEqual(x.shape,(108,8192))
            if e['source']=='phase_q_historical': self.assertEqual(x.shape,(36,8192))
    def test_matrix_cost_and_source_coverage(self):
        d=snapshot();matrix=endpoints();self.assertEqual(len(matrix),27)
        self.assertTrue({'output','geometry','sparse','anchors','phase'}<={e['source'] for e in matrix})
        result=counts(d,matrix)
        sourcepositions={x['endpoint']:x['source_positions_per_epoch'] for x in result}
        self.assertEqual(sourcepositions['output_whole'],sourcepositions['output_interleaved64'])
        self.assertEqual(sourcepositions['phase_all'],sourcepositions['phase_pair02_remainder'])
        pilot=dict(status='timing_only_complete',quality_discarded=True,records=[dict(name=n,seconds=2.,epochs=2,
            train_cases=252) for n in ('output_interleaved128','geometry_interleaved128','sparse_all','anchors_all','phase_all','phase_q_historical','output_whole')])
        forecast=resource_forecast(['phase_all'],pilot,d,'screen')
        self.assertGreater(forecast['projected_seconds'],600)
        self.assertEqual(forecast['max_epochs'],48);self.assertTrue(forecast['no_quality_routing'])
        pilot['records'][0]['seconds']=float('nan')
        with self.assertRaises(RuntimeError): resource_forecast(['phase_all'],pilot,d,'screen')
    def test_actual_closed_root_gate_no_budget_anchor(self):
        self.assertFalse((CACHE/'budget.json').exists())
        with self.assertRaises(RuntimeError): require_gate('pilot')
        self.assertFalse((CACHE/'budget.json').exists())
    @unittest.skipUnless(os.name=='nt','Windows Job API')
    def test_actual_suspended_job_membership_resume_kill_on_close(self):
        spec=importlib.util.spec_from_file_location('test_fragments_windows_job',JOB_SOURCE)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as folder:
            marker=Path(folder)/'started';job=module.WindowsTrainingJob();child=None
            try:
                program='from pathlib import Path; import time; Path('+repr(str(marker))+').write_text(str(time.time())); time.sleep(30)'
                child=subprocess.Popen([sys.executable,'-c',program],creationflags=subprocess.CREATE_NO_WINDOW|0x4)
                time.sleep(.1);self.assertFalse(marker.exists())
                evidence=job.assign_and_resume(child)
                self.assertTrue(evidence['child_assigned_before_resume']);self.assertTrue(evidence['child_membership_verified'])
                self.assertTrue(evidence['kill_on_job_close'])
                until=time.monotonic()+5
                while not marker.exists() and time.monotonic()<until: time.sleep(.02)
                self.assertTrue(marker.exists());self.assertGreater(float(marker.read_text()),time.time()-10)
                job.close();child.wait(timeout=5);self.assertIsNotNone(child.returncode)
            finally:
                if child is not None and child.poll() is None: child.kill();child.wait(timeout=5)
                job.close()

if __name__=='__main__':
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(FragmentChecks))
    save(CACHE/'CPU-checks.json',dict(tests_run=result.testsRun,failures=len(result.failures),errors=len(result.errors),
        source_code_hashes=code_hashes(),scientific_fits=0,GPU=0,synthetic_backprop_no_optimizer=True,
        test_source_sha256=digest(__file__),actual_windows_job_cpu_child=True,
        failure_details=[str(x) for x in result.failures+result.errors]))
    raise SystemExit(0 if result.wasSuccessful() else 1)
