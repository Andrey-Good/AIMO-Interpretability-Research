"""Isolated synthetic CPU loop regression after a real pilot timer STOP.

All corpus access, scientific scope/admission and artifact writes are mocked.
No real case, GPU, budget mutation, quality prediction or checkpoint is used.
"""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from research.feature_fragments_predictor import fit
from research.feature_fragments_experiment import configs,endpoints
from research.feature_fragments__support import CACHE,code_hashes,digest,save

class SyntheticGuard:
    protected_stage='pilot'
    def require_protected(self): pass
    def check(self,paths=()): pass
    def allocation(self,device,estimated_bytes=0):
        if device!='cpu': raise AssertionError('Synthetic CPU only')

class TimerRegression(unittest.TestCase):
    def test_real_fit_loop_two_synthetic_epochs_flush_seconds(self):
        rows=[dict(case_id='synthetic:a',family_id='synthetic',historical_robust='True')]
        x=np.arange(12,dtype=np.float32).reshape(4,3)/12
        config=configs(next(e for e in endpoints() if e['name']=='output_interleaved128'))[1]
        writes=[]
        with tempfile.TemporaryDirectory() as directory:
            with (patch('research.feature_fragments_predictor.CACHE',Path(directory)),
                patch('research.feature_fragments_experiment.validate_fit_scope'),
                patch('research.feature_fragments_experiment.fit_admission'),
                patch('research.feature_fragments_features.arrays',return_value=(x,None,np.zeros(8,dtype=np.float32))),
                patch('research.feature_fragments_predictor.views',return_value=(x,[np.arange(4)],np.zeros(8,dtype=np.float32))),
                patch('research.feature_fragments_predictor.save',side_effect=lambda p,v:writes.append(deepcopy(v)))):
                _,_,receipt=fit(rows,[],config,'cpu',SyntheticGuard(),'synthetic-timer-regression',max_epochs=2,pilot=True)
        self.assertEqual(receipt['status'],'complete')
        self.assertEqual([r['epoch'] for r in receipt['history']],[1,2])
        self.assertTrue(all(np.isfinite(r['seconds']) and r['seconds']>=0 for r in receipt['history']))
        self.assertGreaterEqual(receipt['history'][1]['seconds'],receipt['history'][0]['seconds'])
        self.assertTrue(all(r['views_seen']==1 for r in receipt['history']))
        self.assertEqual(writes[-1]['status'],'complete')
        self.assertEqual(receipt['minimum_observed_cuda_free_bytes'],None)

if __name__=='__main__':
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(TimerRegression))
    save(CACHE/'technical-CPU-timer-checks.json',dict(tests_run=result.testsRun,failures=len(result.failures),
        errors=len(result.errors),test_source_sha256=digest(__file__),source_code_hashes=code_hashes(),
        actual_scientific_cases=0,scientific_fits=0,GPU=0,synthetic_CPU_optimizer_epochs=2,
        corpus_access_mocked=True,scientific_scope_admission_mocked=True,artifact_writes_mocked=True,
        real_quality_predictions=0,real_checkpoints=0,budget_mutations=0))
    raise SystemExit(0 if result.wasSuccessful() else 1)
