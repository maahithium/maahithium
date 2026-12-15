import unittest
from evaluate import ar1_next, rolling_evaluate, synthetic_series, mae


class EvaluationTests(unittest.TestCase):
    def test_constant_baseline(self):
        self.assertEqual(ar1_next([5., 5., 5., 5.]), 5.)
        rows = rolling_evaluate([5.] * 20, start=8, window=5)
        self.assertEqual(mae(rows, "ar1"), 0.)

    def test_linear_ar1(self):
        self.assertAlmostEqual(ar1_next([1., 2., 3., 4.]), 5.)

    def test_no_future_leakage(self):
        original = synthetic_series(80)
        altered = original[:50] + [900.] * 30
        row = rolling_evaluate(original, 50, 20)[0]
        changed = rolling_evaluate(altered, 50, 20)[0]
        self.assertEqual(row.random_walk, changed.random_walk)
        self.assertEqual(row.ar1, changed.ar1)
        self.assertNotEqual(row.actual, changed.actual)

    def test_bounds_and_reproducibility(self):
        values = synthetic_series()
        self.assertEqual(values, synthetic_series())
        rows = rolling_evaluate(values, 100, 40, 120)
        self.assertEqual(len(rows), 20)
        self.assertEqual((rows[0].origin, rows[-1].origin), (100, 119))
        with self.assertRaises(ValueError):
            rolling_evaluate(values, 10, 20)
        with self.assertRaises(ValueError):
            rolling_evaluate([1.] * 30 + [float("nan")], 20, 10)

    def test_invalid_metric(self):
        with self.assertRaises(ValueError):
            mae([], "ar1")


if __name__ == "__main__":
    unittest.main()
