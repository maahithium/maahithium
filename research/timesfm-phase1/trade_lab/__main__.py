from __future__ import annotations
import argparse
import sys
from pathlib import Path
import pandas as pd
from .data import download_research, research_slice, synthetic_prices
from .backtest import evaluate
from .report import write_report


def main() -> None:
    cli = argparse.ArgumentParser(description='Research-only quantitative trading laboratory. NO BROKER ORDERS.')
    sub = cli.add_subparsers(dest='command', required=True)
    p_fetch = sub.add_parser('fetch', help='Download pre-2025 historical data (internet required)')
    p_fetch.add_argument('--ticker', default='VUAG.L')
    p_fetch.add_argument('--start', default='2019-06-01')
    p_fetch.add_argument('--out', default='data')
    p_run = sub.add_parser('backtest', help='Research baseline on a fetched CSV')
    p_run.add_argument('--csv', default='data/VUAG_L_research.csv')
    p_run.add_argument('--ticker', default='VUAG.L')
    p_run.add_argument('--capital', type=float, default=250)
    p_run.add_argument('--cost-bps', type=float, default=10)
    p_run.add_argument('--out', default='outputs/research')
    p_demo = sub.add_parser('demo', help='Offline synthetic data smoke test')
    p_demo.add_argument('--out', default='outputs/synthetic_test')
    args = cli.parse_args()
    try:
        if args.command == 'fetch':
            path = download_research(args.ticker, args.start, args.out)
            print(f'Downloaded research-only prices: {path}\n2025 onwards intentionally excluded.')
            return
        if args.command == 'demo':
            data = synthetic_prices()
            results = evaluate(data)
            write_report(results, args.out, ticker='FAKE-TEST-DATA', synthetic=True, cost_bps=10)
            return
        if args.command == 'backtest':
            data = research_slice(pd.read_csv(Path(args.csv)))
            results = evaluate(data, starting_cash=args.capital, cost_bps=args.cost_bps)
            write_report(results, args.out, ticker=args.ticker,
                         synthetic=False, cost_bps=args.cost_bps)
    except (ValueError, RuntimeError, FileNotFoundError) as exc:
        cli.exit(2, f'ERROR: {exc}\n')


if __name__ == '__main__':
    main()
