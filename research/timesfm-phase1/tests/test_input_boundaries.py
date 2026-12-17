"""December 2026 portfolio hardening regressions; separate from recovered tests."""
import unittest
import numpy as np
import pandas as pd
from trade_lab.data import synthetic_prices, validate_prices, research_slice
from trade_lab.backtest import simulate, evaluate, momentum_signal


class InputBoundaryTests(unittest.TestCase):
    def setUp(self):
        self.prices = synthetic_prices(days=600)
        self.target = pd.Series(True, index=self.prices.index)

    def test_infinite_prices_rejected_at_ingestion_and_simulation(self):
        bad = self.prices.copy()
        bad.loc[100, 'Open'] = np.inf
        for call in (lambda: validate_prices(bad), lambda: research_slice(bad),
                     lambda: simulate(bad, self.target)):
            with self.assertRaises(ValueError):
                call()

    def test_nonfinite_cash_and_cost_rejected(self):
        for value in (float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                simulate(self.prices, self.target, starting_cash=value)
            with self.assertRaises(ValueError):
                simulate(self.prices, self.target, cost_bps=value)

    def test_reserved_period_cannot_enter_direct_backtest(self):
        bad = self.prices.copy()
        bad.loc[599, 'Date'] = pd.Timestamp('2025-01-01')
        with self.assertRaisesRegex(ValueError, 'Reserved'):
            evaluate(bad)
        with self.assertRaisesRegex(ValueError, 'Reserved'):
            simulate(bad, self.target)

    def test_unsorted_or_duplicate_dates_rejected(self):
        with self.assertRaises(ValueError):
            simulate(self.prices.iloc[::-1], self.target.iloc[::-1])
        duplicate = self.prices.copy()
        duplicate.loc[100, 'Date'] = duplicate.loc[99, 'Date']
        with self.assertRaises(ValueError):
            momentum_signal(duplicate)

    def test_alignment_and_target_type(self):
        with self.assertRaisesRegex(ValueError, 'index'):
            simulate(self.prices, self.target.iloc[::-1])
        with self.assertRaisesRegex(ValueError, 'booleans'):
            simulate(self.prices, pd.Series('False', index=self.prices.index))
        with self.assertRaisesRegex(ValueError, 'booleans'):
            simulate(self.prices, pd.Series(1, index=self.prices.index))

    def test_non_integer_windows_raise_value_error(self):
        for kwargs in ({'ma_window': '200'}, {'mom_window': 6.5}, {'ma_window': None}):
            with self.assertRaisesRegex(ValueError, 'integers'):
                momentum_signal(self.prices, **kwargs)

    def test_nondefault_index_preserved(self):
        prices = self.prices.set_index(pd.Index(range(1000, 1600)))
        result = simulate(prices, pd.Series(True, index=prices.index))
        self.assertEqual(len(result.trades), 1)
        self.assertEqual(result.trades.iloc[0].Date, prices.iloc[200].Date)

    def test_boolean_missing_signal_is_cash(self):
        target = pd.Series(pd.NA, dtype='boolean', index=self.prices.index)
        result = simulate(self.prices, target)
        self.assertEqual(len(result.trades), 0)
        self.assertAlmostEqual(result.curve.Equity.iloc[-1], 250.0)


if __name__ == '__main__':
    unittest.main()
