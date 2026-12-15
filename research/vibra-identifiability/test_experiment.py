import unittest
import numpy as np
from experiment import A, FEATURE_SD, infer, simulate


class InverseExperimentTests(unittest.TestCase):
    def test_matrix_rank_and_condition(self):
        self.assertEqual(np.linalg.matrix_rank(A), 4)
        self.assertAlmostEqual(np.linalg.cond(A), 3.134, places=2)

    def test_noiseless_recovery(self):
        truth = np.array([[.02, -.01, .03, .005], [-.01, 0., .01, .002]])
        np.testing.assert_allclose(infer(truth @ A.T), truth, atol=1e-12)

    def test_rank_deficient_channels_abstain(self):
        with self.assertRaisesRegex(ValueError, "not identifiable"):
            infer(np.ones((2, 3)), A[:3], FEATURE_SD[:3])

    def test_invalid_inputs_abstain(self):
        for invalid in [np.nan, np.inf]:
            y = np.ones((2, 6))
            y[0, 0] = invalid
            with self.assertRaises(ValueError):
                infer(y)
        with self.assertRaises(ValueError):
            infer(np.ones((2, 6)), A, np.zeros(6))
        with self.assertRaises(ValueError):
            infer(np.empty((0, 6)))

    def test_identical_signature_is_not_distinguishable(self):
        y1, truth1 = simulate()
        y2, truth2 = simulate(mimic=True)
        np.testing.assert_allclose(y1, y2, atol=1e-15, rtol=0)
        np.testing.assert_allclose(infer(y1), infer(y2), atol=1e-14)
        self.assertTrue(np.all(truth2[:, 0] == 0))
        self.assertLess(truth1[-1, 0], 0)


if __name__ == "__main__":
    unittest.main()
