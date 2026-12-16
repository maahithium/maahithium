"""Long/cash daily research backtester with prior-close decision / next-open fill.

No brokerage connection. Uses adjusted historical prices as a total-return proxy,
not tradeable quotations. Assumes fractional shares and constant impact cost.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd
from .data import RESEARCH_CUTOFF, validate_prices


def _ordered_research_prices(prices: pd.DataFrame) -> pd.DataFrame:
    """Validate without silently reordering a position-aligned signal."""
    clean = validate_prices(prices)
    dates = pd.to_datetime(prices['Date'], errors='raise').dt.tz_localize(None)
    if not dates.is_monotonic_increasing:
        raise ValueError('Prices must be in chronological order')
    if (clean.Date.dt.date >= RESEARCH_CUTOFF).any():
        raise ValueError('Reserved 2025+ observations must not enter development runs')
    clean.index = prices.index
    if not clean.index.is_unique:
        raise ValueError('Price index must be unique')
    return clean


@dataclass
class Result:
    curve: pd.DataFrame
    trades: pd.DataFrame
    starting_cash: float


def momentum_signal(prices: pd.DataFrame, ma_window: int = 200, mom_window: int = 63) -> pd.Series:
    # Type check first: comparing a string with an int would raise TypeError instead.
    if not isinstance(ma_window, int) or not isinstance(mom_window, int):
        raise ValueError('Windows must be integers')
    if ma_window < 2 or mom_window < 1:
        raise ValueError('Invalid window')
    close = _ordered_research_prices(prices)['Close']
    moving_average = close.rolling(ma_window, min_periods=ma_window).mean()
    # This signal is formed AFTER each day's close, and never acted on that day.
    return (close > moving_average) & (close > close.shift(mom_window))


def simulate(prices: pd.DataFrame, daily_target: pd.Series, *,
             starting_cash: float = 250.0, cost_bps: float = 10.0,
             first_row: int = 200) -> Result:
    """Execute signal from *previous* close at today's adjusted open.

    `daily_target[i]` is a signal available after day i closes.
    `first_row` is an inclusive index; benchmark and momentum start same day.
    Costs apply to each buy/sell notional; no final forced liquidation.
    Fractional shares, no taxes, no borrow, no shorting, no leverage.
    """
    if not np.isfinite(starting_cash) or starting_cash <= 0 or not np.isfinite(cost_bps) or not (0 <= cost_bps < 10000):
        raise ValueError('Invalid cash or trading cost')
    prices = _ordered_research_prices(prices)
    if not isinstance(first_row, int) or first_row < 1 or first_row >= len(prices):
        raise ValueError('Not enough data for selected warm-up')
    if not isinstance(daily_target, pd.Series) or not daily_target.index.equals(prices.index):
        raise ValueError('Target index must match price index exactly')
    if not all(isinstance(value, (bool, np.bool_)) for value in daily_target.dropna()):
        raise ValueError('Targets must be booleans or missing')
    fee_rate = cost_bps / 10000.0
    cash = float(starting_cash)
    shares = 0.0
    trades: list[dict] = []
    history: list[dict] = []
    targets = daily_target.fillna(False).astype(bool).to_numpy()

    for i in range(first_row, len(prices)):
        row = prices.iloc[i]
        dt = pd.Timestamp(row['Date'])
        op, close = float(row['Open']), float(row['Close'])
        desired = bool(targets[i - 1])  # cannot use today's close to trade today's open
        holding = shares > 1e-10
        if desired and not holding:
            qty = cash / (op * (1.0 + fee_rate))
            notional = qty * op
            charge = notional * fee_rate
            cash -= notional + charge
            shares += qty
            trades.append({'Date': dt, 'Side': 'BUY', 'Open': op, 'Shares': qty,
                           'Notional': notional, 'EstimatedCost': charge})
        elif not desired and holding:
            qty = shares
            notional = qty * op
            charge = notional * fee_rate
            cash += notional - charge
            shares = 0.0
            trades.append({'Date': dt, 'Side': 'SELL', 'Open': op, 'Shares': qty,
                           'Notional': notional, 'EstimatedCost': charge})
        equity = cash + shares * close
        history.append({'Date': dt, 'Equity': equity, 'Cash': max(cash, 0),
                        'Shares': shares, 'InMarket': bool(shares > 1e-10)})
    return Result(pd.DataFrame(history), pd.DataFrame(trades,
                  columns=['Date', 'Side', 'Open', 'Shares', 'Notional', 'EstimatedCost']),
                  starting_cash)


def evaluate(prices: pd.DataFrame, *, starting_cash: float = 250.0,
             cost_bps: float = 10.0, ma_window: int = 200,
             mom_window: int = 63) -> dict[str, Result]:
    warmup = max(ma_window, mom_window) + 1
    if len(prices) < warmup + 60:
        raise ValueError('Insufficient history after strategy warm-up')
    momentum = momentum_signal(prices, ma_window=ma_window, mom_window=mom_window)
    buyhold = pd.Series(True, index=prices.index)
    cash = pd.Series(False, index=prices.index)
    return {
        'Cash': simulate(prices, cash, starting_cash=starting_cash,
                         cost_bps=cost_bps, first_row=warmup),
        'Buy & hold': simulate(prices, buyhold, starting_cash=starting_cash,
                               cost_bps=cost_bps, first_row=warmup),
        'Trend filter': simulate(prices, momentum, starting_cash=starting_cash,
                                cost_bps=cost_bps, first_row=warmup),
    }


def statistics(result: Result) -> dict[str, float | int]:
    equity = result.curve.Equity.to_numpy(float)
    cash = result.starting_cash
    returns = np.diff(np.r_[cash, equity]) / np.r_[cash, equity[:-1]]
    peaks = np.maximum.accumulate(np.r_[cash, equity])
    drawdown = np.r_[cash, equity] / peaks - 1
    elapsed_days = (result.curve.Date.iloc[-1] - result.curve.Date.iloc[0]).days
    years = elapsed_days / 365.25 if elapsed_days else 0
    vol = float(np.std(returns, ddof=1)) if len(returns) > 1 else 0
    return {
        'Final (£)': float(equity[-1]),
        'Total return (%)': float((equity[-1] / cash - 1) * 100),
        'CAGR (%)': float(((equity[-1] / cash) ** (1 / years) - 1) * 100) if years else float('nan'),
        'Max drawdown (%)': float(drawdown.min() * 100),
        'Annual volatility (%)': vol * np.sqrt(252) * 100,
        'Sharpe (zero rf)': float((np.mean(returns) / vol) * np.sqrt(252)) if vol > 0 else float('nan'),
        'Trades': len(result.trades),
        'Market exposure (%)': float(result.curve.InMarket.mean() * 100),
        'Estimated costs (£)': float(result.trades.EstimatedCost.sum()) if len(result.trades) else 0.0,
    }
