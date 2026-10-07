"""CPU mathematical regressions; no neural fit, prediction or source mutation."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from research import feature_fragments_features as f

class CentralMomentChecks(unittest.TestCase):
    def scale(self,rows):
        with patch.object(f,'arrays',side_effect=lambda r,c:(r['x'],None,r.get('c',np.zeros(8)))):
            return f.Scale().fit(rows,{'source':'output'})
    def test_high_offset_small_variance_and_float64_before_final_cast(self):
        scale=self.scale([dict(case_id='a',family_id='a',x=np.array([[1e8-1.],[1e8+1.]],dtype=np.float64))])
        np.testing.assert_allclose(scale.mean,[1e8],rtol=0,atol=0)
        np.testing.assert_allclose(scale.std,[1.],rtol=0,atol=0)
        np.testing.assert_array_equal(scale.transform(np.array([[1e8-1.],[1e8+1.]])),[[-1.],[1.]])
        self.assertEqual(scale.mean.dtype,np.float64);self.assertEqual(scale.std.dtype,np.float64)
        self.assertEqual(scale.transform(np.array([[1e8]])).dtype,np.float32)
    def test_weighted_case_merge_large_offset_unequal_family_sizes(self):
        rows=[dict(case_id='a1',family_id='a',x=np.array([[1e8],[1e8]])),
            dict(case_id='a2',family_id='a',x=np.array([[1e8+2]])),dict(case_id='b1',family_id='b',x=np.array([[1e8+10]]))]
        scale=self.scale(rows)
        np.testing.assert_allclose(scale.mean,[1e8+5.5],rtol=0,atol=0)
        np.testing.assert_allclose(scale.std,[np.sqrt(20.75)],rtol=1e-12)
    def test_constant_allmissing_floor_imputation_clipping(self):
        scale=self.scale([dict(case_id='a',family_id='a',x=np.array([[1e8,np.nan],[1e8,np.nan]]))])
        np.testing.assert_array_equal(scale.mean,[1e8,0.]);np.testing.assert_array_equal(scale.std,[1e-6,1e-6])
        np.testing.assert_array_equal(scale.transform(np.array([[1e8,np.nan],[1e8+1,np.inf]])),[[0.,0.],[20.,0.]])
    def test_missing_coordinate_mass_and_valid_positions_not_raw_case_length(self):
        rows=[dict(case_id='a1',family_id='a',x=np.array([[0.,np.nan],[2.,np.nan],[np.nan,np.nan]])),
            dict(case_id='a2',family_id='a',x=np.array([[4.,6.]])),dict(case_id='b',family_id='b',x=np.array([[10.,12.]]))]
        scale=self.scale(rows)
        # coord0 mass: .25 each a case, .5 b. coord1 absent a1:
        # renormalized masses1/3 (6) and2/3 (12), mean10 variance8.
        np.testing.assert_allclose(scale.mean,[6.25,10.],rtol=0,atol=1e-14)
        # E[x0²]=.25*(0²+2²)/2+.25*4²+.5*10²=54.5;
        # central variance=54.5-6.25²=15.4375.
        np.testing.assert_allclose(scale.std,[np.sqrt(15.4375),np.sqrt(8.)],rtol=1e-12)
    def test_validation_not_loaded_or_used_and_mask_weighting(self):
        a=np.array([0,1,0,1,0,1,0,1.]);b=1-a
        train=[dict(case_id='a1',family_id='a',x=np.array([[0.]]),c=a),
            dict(case_id='a2',family_id='a',x=np.array([[2.]]),c=a),dict(case_id='b',family_id='b',x=np.array([[10.]]),c=b)]
        validation=dict(case_id='validation',family_id='v',x=np.array([[1e20]]),c=np.ones(8)*1e20);seen=[]
        def arrays(row,c): seen.append(row['case_id']);return row['x'],None,row['c']
        with patch.object(f,'arrays',side_effect=arrays): scale=f.Scale().fit(train,{'source':'output'})
        self.assertNotIn(validation['case_id'],seen);self.assertEqual(scale.fitted_families,['a','b'])
        np.testing.assert_allclose(scale.mean,[5.5]);np.testing.assert_array_equal(scale.cmean,np.ones(8)*.5)
        np.testing.assert_array_equal(scale.cstd,np.ones(8)*.5);np.testing.assert_array_equal(scale.covariates(a),2*a-1)
        self.assertEqual(scale.cmean.dtype,np.float64);self.assertEqual(scale.cstd.dtype,np.float64)
    def test_scaler_float64_checkpoint_arrays_roundtrip_NOFIT(self):
        scale=self.scale([dict(case_id='a',family_id='a',x=np.array([[1e8-1.],[1e8+1.]]))])
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'scale.npz';np.savez(path,mean=scale.mean,std=scale.std,cmean=scale.cmean,cstd=scale.cstd)
            with np.load(path) as saved:
                for key in ('mean','std','cmean','cstd'):
                    self.assertEqual(saved[key].dtype,np.float64);np.testing.assert_array_equal(saved[key],getattr(scale,key))

if __name__=='__main__': unittest.main(verbosity=2)
