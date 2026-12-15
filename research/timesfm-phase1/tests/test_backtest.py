import unittest
import numpy as np
import pandas as pd
from trade_lab.data import synthetic_prices, research_slice
from trade_lab.backtest import evaluate, simulate, momentum_signal, statistics


class SafetyAndLogicTests(unittest.TestCase):
    def setUp(self):
        self.df = synthetic_prices(days=600)

    def test_signals_do_not_see_tomorrows_close(self):
        old = momentum_signal(self.df)
        newer = self.df.copy()
        newer.loc[400, 'Close'] *= 10
        revised = momentum_signal(newer)
        pd.testing.assert_series_equal(old.iloc[:400], revised.iloc[:400])

    def test_signal_at_close_trades_only_next_open(self):
        price = pd.DataFrame({'Date': pd.bdate_range('2020-01-01', periods=4),
                              'Open': [100.0] * 4, 'Close': [100.0] * 4})
        target = pd.Series([False, True, True, True])
        result = simulate(price, target, first_row=1, starting_cash=250, cost_bps=0)
        self.assertEqual(result.trades.Date.iloc[0], price.Date.iloc[2])

    def test_fees_hurt_flat_market(self):
        price = pd.DataFrame({'Date': pd.bdate_range('2020-01-01', periods=4),
                              'Open': [100.0] * 4, 'Close': [100.0] * 4})
        target = pd.Series([True] * 4)
        no_cost = simulate(price, target, first_row=1, cost_bps=0)
        with_cost = simulate(price, target, first_row=1, cost_bps=10)
        self.assertAlmostEqual(no_cost.curve.Equity.iloc[-1], 250)
        self.assertLess(with_cost.curve.Equity.iloc[-1], 250)

    def test_cash_never_trades(self):
        results = evaluate(self.df)
        self.assertEqual(len(results['Cash'].trades), 0)
        self.assertAlmostEqual(statistics(results['Cash'])['Final (£)'], 250)
        self.assertEqual(results['Buy & hold'].trades.Side.iloc[0], 'BUY')

    def test_research_dataset_excludes_2025_onwards(self):
        fake = synthetic_prices(days=1800)
        sliced = research_slice(fake)
        self.assertLess(sliced.Date.max(), pd.Timestamp('2025-01-01'))

    def test_invalid_lookahead_prices_rejected(self):
        bad = self.df.copy()
        bad.loc[0, 'Open'] = -5
        with self.assertRaises(ValueError):
            research_slice(bad)


if __name__ == '__main__':
    unittest.main()
