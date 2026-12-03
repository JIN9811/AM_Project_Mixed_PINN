import unittest
import numpy as np
from early_stopping import Monitor,split_indices,group_score


class EarlyStoppingTests(unittest.TestCase):
    def test_disjoint_fixed_validation_and_test_split(self):
        v,t=split_indices(2500)
        self.assertEqual(len(v),500)
        self.assertEqual(len(t),2000)
        self.assertFalse(np.intersect1d(v,t).size)
        np.testing.assert_array_equal(np.sort(np.r_[v,t]),np.arange(2500))

    def test_warmup_plateau_and_recovery(self):
        m=Monitor(minimum=10,patience=3,relative_delta=.002)
        for step in range(1,10):
            self.assertFalse(m.update(step,1.)[1])
        self.assertFalse(m.update(10,1.)[1])
        self.assertFalse(m.update(11,1.)[1])
        self.assertFalse(m.update(12,.9)[1])
        self.assertFalse(m.update(13,.91)[1])
        self.assertFalse(m.update(14,.92)[1])
        self.assertTrue(m.update(15,.93)[1])
        self.assertEqual(m.best,.9)

    def test_group_score_has_no_artificial_component_zero_denominator(self):
        ref=np.ones((7,8))
        ref[:,1]=0;ref[:,4]=0;ref[:,7]=0
        pred=1.1*ref
        score,groups=group_score(pred,ref,np.ones(7)/7)
        self.assertAlmostEqual(score,.1,places=12)
        self.assertTrue(all(abs(v-.1)<1e-12 for v in groups.values()))


if __name__=='__main__':
    unittest.main(verbosity=2)
