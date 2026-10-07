"""CPU arithmetic/axis/family/process tests; no optimizer or learned transform fit."""
import importlib.util
import subprocess
import sys
import time
import unittest
from unittest.mock import patch
import numpy as np
import torch
from research.token_windows_features import Scale, window_slices
from research.token_windows_predictor import Head, scores
from research.token_windows_experiment import CANDIDATES, OPTIONAL_CANDIDATES, JOB_SOURCE, inner_splits
from research.token_windows__support import snapshot

class TokenWindowChecks(unittest.TestCase):
    def test_windows_order_bounds_disjoint(self):
        for n in range(1, 700):
            for w in (None, 8, 32, 128):
                a = window_slices(n, w)
                self.assertGreaterEqual(len(a), 1)
                self.assertLessEqual(len(a), 4)
                self.assertEqual(len(a), len(set(a)))
                self.assertTrue(all(0 <= x < y <= n for x,y in a))
                self.assertTrue(all(x[1] <= y[0] for x,y in zip(a,a[1:])))
        self.assertEqual(window_slices(100, 10), [(0,10),(30,40),(60,70),(90,100)])

    def test_family_and_case_mass_hand_arithmetic(self):
        # Label-free hand fixture; invoking arithmetic only, no real learned fit.
        rows = [dict(case_id='a',family_id='f'),dict(case_id='b',family_id='f'),dict(case_id='c',family_id='g')]
        ws = {'a':[np.array([[0.],[2.]])], 'b':[np.array([[10.]])], 'c':[np.array([[20.]]),np.array([[30.]])]}
        with patch('research.token_windows_features.sequence',return_value=np.ones((1,1))), patch(
                'research.token_windows_features.windows',side_effect=lambda r,c:ws[r['case_id']]):
            s = Scale().fit(rows,{})
        self.assertAlmostEqual(float(s.mean[0]), .25*1+.25*10+.5*25)
        expected_second = .25*2+.25*100+.25*400+.25*900
        self.assertAlmostEqual(float(s.std[0])**2, expected_second-float(s.mean[0])**2,places=4)
        self.assertEqual(s.fitted_families,['f','g'])

    def test_masked_packed_sequence_matches_each_window(self):
        torch.manual_seed(3)
        model = Head(3).eval()
        arrays = [torch.randn(8,3),torch.randn(32,3),torch.randn(5,3)]
        with torch.no_grad():
            batched = model(arrays)
            separate = torch.cat([model([x]) for x in arrays])
        self.assertTrue(torch.allclose(batched,separate,atol=1e-6))

    def test_metrics_average_cases_then_family(self):
        rows = [dict(family_id='a',historical_robust='False')]*2 + [dict(family_id='b',historical_robust='True')]
        metric,ids,y,p = scores(rows,[.1,.3,.8])
        np.testing.assert_allclose(p,[.2,.8])
        self.assertEqual(metric['accuracy'],1.)
        self.assertEqual(metric['balanced_accuracy'],1.)
        self.assertEqual(ids,['a','b'])

    def test_frozen_family_membership_and_inner_coverage(self):
        d = snapshot()
        for outer in d['folds']:
            inner = inner_splits(d,outer)
            self.assertEqual(sorted(f for _,va in inner for f in va), sorted(outer['train']+outer['validation']))
            for tr,va in inner:
                self.assertFalse(set(tr)&set(va))
                self.assertFalse(set(tr+va)&set(outer['test']))
        self.assertEqual([c['width'] for c in CANDIDATES],[None,32])
        self.assertEqual([c['width'] for c in OPTIONAL_CANDIDATES],[8,128])
        self.assertNotIn('output_whole',[c['name'] for c in CANDIDATES+OPTIONAL_CANDIDATES])

    def test_owned_job_hard_deadline_without_training(self):
        spec = importlib.util.spec_from_file_location('window_test_job',JOB_SOURCE)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        job = module.WindowsTrainingJob()
        proc = None
        try:
            proc = subprocess.Popen([sys.executable,'-c','import time; time.sleep(120)'],
                creationflags=subprocess.CREATE_NO_WINDOW|0x4)
            receipt = job.assign_and_resume(proc)
            self.assertTrue(receipt['child_assigned_before_resume'])
            self.assertTrue(receipt['child_membership_verified'])
            result = module.wait_to_deadline(proc,time.time()+.1,job)
            self.assertEqual(result['status'],'hard_timeout')
            self.assertEqual(job.active_processes(),0)
        finally:
            if proc is not None and proc.poll() is None:
                job.terminate()
            job.close()

if __name__ == '__main__':
    unittest.main()
