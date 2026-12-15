"""Research-only, adjusted historical market data ingestion."""
from __future__ import annotations

from datetime import date
from pathlib import Path
import json
import pandas as pd
import numpy as np

RESEARCH_CUTOFF = date(2025, 1, 1)  # exclusive; 2025 onwards is reserved


def validate_prices(frame: pd.DataFrame) -> pd.DataFrame:
    if not {'Date', 'Open', 'Close'}.issubset(frame.columns):
        raise ValueError('Data must contain Date, Open and Close columns')
    df = frame[['Date', 'Open', 'Close']].copy()
    df['Date'] = pd.to_datetime(df['Date'], errors='raise').dt.tz_localize(None)
    df['Open'] = pd.to_numeric(df['Open'], errors='raise')
    df['Close'] = pd.to_numeric(df['Close'], errors='raise')
    if df[['Date', 'Open', 'Close']].isna().any().any():
        raise ValueError('Missing dates or prices')
    if not np.isfinite(df[['Open', 'Close']].to_numpy(dtype=float)).all():
        raise ValueError('Non-finite prices')
    if (df[['Open', 'Close']] <= 0).any().any():
        raise ValueError('Non-positive prices')
    df = df.sort_values('Date').reset_index(drop=True)
    if df['Date'].duplicated().any():
        raise ValueError('Duplicate dates')
    return df


def research_slice(df: pd.DataFrame) -> pd.DataFrame:
    """Always exclude the reserved 2025+ evaluation period."""
    data = validate_prices(df)
    data = data.loc[data.Date.dt.date < RESEARCH_CUTOFF].reset_index(drop=True)
    if len(data) < 260:
        raise ValueError('Need at least 260 research-session observations before 2025')
    return data


def download_research(ticker: str, start: str, output_dir: str | Path = 'data') -> Path:
    """Download only the pre-2025 development set; requires internet and yfinance."""
    import yfinance as yf

    if date.fromisoformat(start) >= RESEARCH_CUTOFF:
        raise ValueError('Start date must precede 2025-01-01')
    ticker = ticker.strip().upper()
    if not ticker or not all(c.isalnum() or c in '.-^' for c in ticker):
        raise ValueError('Invalid ticker format')
    prices = yf.download(
        tickers=ticker, start=start, end=RESEARCH_CUTOFF.isoformat(),
        auto_adjust=True, interval='1d', progress=False,
        multi_level_index=False, threads=False,
    )
    if prices is None or prices.empty:
        raise RuntimeError(f'No historical data returned for {ticker}')
    prices = prices.reset_index()
    if 'Date' not in prices.columns and 'Datetime' in prices.columns:
        prices = prices.rename(columns={'Datetime': 'Date'})
    data = research_slice(prices)
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    slug = ticker.replace('.', '_').replace('^', 'INDEX_')
    path = destination / f'{slug}_research.csv'
    data.to_csv(path, index=False, date_format='%Y-%m-%d')
    metadata = {
        'ticker': ticker, 'source': 'yfinance / Yahoo Finance (research only)',
        'start_requested': start, 'end_exclusive': RESEARCH_CUTOFF.isoformat(),
        'auto_adjust': True, 'rows': int(len(data)),
        'note': 'Adjusted OHLC proxies for total-return accounting; not live executable quotes.',
    }
    path.with_suffix('.json').write_text(json.dumps(metadata, indent=2) + '\n')
    return path


def synthetic_prices(days: int = 800, seed: int = 123) -> pd.DataFrame:
    """Deterministic fake prices for software testing only, not trading evidence."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range('2019-01-01', periods=days)
    overnight = rng.normal(0, 0.004, days)
    intraday = rng.normal(0.00015, 0.009, days)
    opens, closes = [], []
    prior_close = 100.0
    for gap, step in zip(overnight, intraday):
        op = prior_close * np.exp(gap)
        close = op * np.exp(step)
        opens.append(op)
        closes.append(close)
        prior_close = close
    return pd.DataFrame({'Date': dates, 'Open': opens, 'Close': closes})
