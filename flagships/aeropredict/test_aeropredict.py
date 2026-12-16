import unittest
import numpy as np
from data import trajectories,features,split,toy,training_rows,validation_rows
from train import metrics,experiment
class Tests(unittest.TestCase):
    def test_group_separation(self):
        a,b=split(range(1,21));self.assertFalse(set(a)&set(b));self.assertEqual(set(a)|set(b),set(range(1,21)))
    def test_future_not_used(self):
        h=np.arange(40*24,dtype=float).reshape(40,24);before=features(h[:20]);h[20:]*=-100
        np.testing.assert_array_equal(before,features(h[:20]))
    def test_invalid_rows(self):
        rows=np.ones((2,26));rows[:,1]=[1,3]
        with self.assertRaises(ValueError):trajectories(rows)
    def test_remaining_life_targets(self):
        x,y=training_rows({1:np.ones((4,24))},[1])
        np.testing.assert_array_equal(y,[3,2,1,0]);self.assertEqual(x.shape,(4,73))
    def test_metrics(self):
        self.assertEqual(metrics([2,4],[3,5])["mae_cycles"],1)
    def test_small_training(self):
        result=experiment(*toy(),epochs=2)
        self.assertEqual(result["train_engines"]+result["validation_engines"],40)
        self.assertEqual(result["test_engines"],12)
        self.assertIn(result["selected_by_validation_mae"],result["test"])
        self.assertTrue(all(np.isfinite(m["mae_cycles"]) for m in result["test"].values()))
if __name__=="__main__":unittest.main()
