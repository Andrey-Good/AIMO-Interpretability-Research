"""Small hand calculations and controls; no real cohort statistics or fits."""
from research.paraphrase_stability_features import family_measures,from_grams,family_groups,band_means
from research.paraphrase_stability_experiment import feature_matrix,difference,holm,permutation_test,bootstrap_difference
import numpy as np
import unittest

class StabilityTests(unittest.TestCase):
    def test_hand_direction_amplitude_trace(self):
        x=np.array([[[1.,0.]],[[0.,1.]],[[1.,1.]]])
        allv,matched,meta=family_measures(x)
        self.assertAlmostEqual(allv[0,0],(1+2*(1-1/np.sqrt(2)))/3)
        self.assertAlmostEqual(allv[0,1],np.log(np.sqrt(2))**2/3)
        self.assertAlmostEqual(allv[0,2],1/3)
        self.assertAlmostEqual(allv[0,3],.75)
        self.assertAlmostEqual(allv[0,4],1.6)
        np.testing.assert_allclose(allv,matched)
        self.assertEqual(meta,dict(views=3,unordered_pairs=3,three_subsets=1))
    def test_view_permutation_and_rotation_invariance(self):
        rng=np.random.default_rng(5); x=rng.normal(size=(6,2,4)); q=np.linalg.qr(rng.normal(size=(4,4)))[0]
        a,b,_=family_measures(x)
        c,d,_=family_measures(x[[5,1,2,0,4,3]]@q)
        np.testing.assert_allclose(a,c,atol=1e-12); np.testing.assert_allclose(b,d,atol=1e-12)
    def test_global_scaling_and_pair_equal_mass(self):
        x=np.random.default_rng(2).normal(size=(5,1,4)); a,b,meta=family_measures(x)
        c,_,_=family_measures(3*x)
        np.testing.assert_allclose(a[:,[0,1,3,4]],c[:,[0,1,3,4]],atol=1e-12)
        np.testing.assert_allclose(a[:,2]*9,c[:,2]); np.testing.assert_allclose(a[:,:3],b[:,:3],atol=1e-12)
        self.assertEqual(meta['unordered_pairs'],10)
    def test_zero_norm_and_zero_scatter_are_undefined(self):
        a,b,_=family_measures(np.zeros((3,1,2)))
        self.assertTrue(np.isnan(a[0,[0,1,3,4]]).all()); self.assertEqual(a[0,2],0)
        a,_,_=family_measures(np.ones((3,1,2)))
        self.assertAlmostEqual(a[0,0],0,places=14); self.assertTrue(np.isnan(a[0,3:]).all())
    def test_axis_rank_depends_on_view_count(self):
        a,_,_=family_measures(np.eye(3)[:,None,:]); b,matched,_=family_measures(np.eye(6)[:,None,:])
        self.assertAlmostEqual(a[0,3],.5); self.assertAlmostEqual(a[0,4],2)
        self.assertAlmostEqual(b[0,3],.2); self.assertAlmostEqual(b[0,4],5)
        self.assertAlmostEqual(matched[0,3],.5); self.assertAlmostEqual(matched[0,4],2)
    def test_signed_axis_is_not_defined_and_large_common_offset(self):
        x=np.array([[[1.,2.]],[[2.,4.]],[[3.,6.]]]); a,_,_=family_measures(x); b,_,_=family_measures(-x)
        np.testing.assert_allclose(a,b)
        shifted,_,_=family_measures(x+1e6)
        np.testing.assert_allclose(a[:,2:],shifted[:,2:],atol=1e-10)
    def test_invalid_finite_shape_and_duplicate_ids(self):
        with self.assertRaises(ValueError): family_measures(np.ones((2,1,4)))
        with self.assertRaises(ValueError): family_measures(np.full((3,1,4),np.nan))
        with self.assertRaises(ValueError): family_groups([dict(family_id='f',case_id='f:v1')]*3)
        with self.assertRaises(ValueError): family_groups([dict(family_id='f',case_id='f:v1')])
    def test_missing_original_kept_and_ids_sorted_without_labels(self):
        rows=[dict(family_id='f',case_id='f:v'+str(i)) for i in (3,1,2)]
        groups=family_groups(rows)
        self.assertEqual([r['case_id'] for _,r in groups['f']],['f:v1','f:v2','f:v3'])
        self.assertEqual(len(groups['f']),3)
    def test_no_scientific_execution_without_gate(self):
        from unittest.mock import patch
        from research.paraphrase_stability_experiment import run
        with patch('research.paraphrase_stability_experiment.require_pre_gate',side_effect=PermissionError('not reviewed')):
            with patch('research.paraphrase_stability_experiment.permutation_test') as statistic:
                with self.assertRaises(PermissionError): run('absent',10)
                statistic.assert_not_called()
    def test_bands_and_fixed_test_count(self):
        x=np.zeros((3,36,5)); x[:,12:24]=2; x[:,24:]=4
        z=band_means(x); np.testing.assert_equal(z[:,3],2)
        matrix,names=feature_matrix(np.tile(z,(4,1,1,1)))
        self.assertEqual(matrix.shape,(4,66)); self.assertEqual(len(set(names)),66)
        np.testing.assert_equal(matrix[:,1],0)
    def test_holm_hand_ties(self):
        np.testing.assert_allclose(holm([.01,.04,.03]),[.03,.06,.06])
        np.testing.assert_allclose(holm([.05,.05,1]),[.15,.15,1])
    def test_family_difference_bootstrap_unit_and_label_permutation(self):
        x=np.array([[1.,0.],[1.,0.],[3.,0.],[3.,0.]])
        labels=np.array([0,0,1,1]); np.testing.assert_equal(difference(x,labels),[-2,0])
        ci=bootstrap_difference(x,labels,repetitions=100); np.testing.assert_equal(ci,[[-2,-2],[0,0]])
        obs,p,eligible=permutation_test(x,labels,repetitions=3000,seed=1)
        self.assertTrue(eligible.all()); self.assertAlmostEqual(p[0],1/3,delta=.03); self.assertEqual(p[1],1)
        _,reverse,_=permutation_test(-x,labels,repetitions=3000,seed=1)
        np.testing.assert_equal(p,reverse)
        obs2,p2,_=permutation_test(x,1-labels,repetitions=3000,seed=1)
        np.testing.assert_allclose(obs,-obs2); np.testing.assert_equal(p,p2)
    def test_missing_metric_never_silently_drops_family(self):
        x=np.array([[0.,0.],[1.,np.nan],[2.,2.],[3.,3.]])
        obs,p,eligible=permutation_test(x,[0,0,1,1],repetitions=50)
        self.assertFalse(eligible[1]); self.assertTrue(np.isnan(obs[1])); self.assertEqual(p[1],1)
        self.assertTrue(np.isnan(bootstrap_difference(x,[0,0,1,1],repetitions=50)[1]).all())

if __name__=='__main__': unittest.main()
