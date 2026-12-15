"""Console and file reporting with explicit research limitations."""
from pathlib import Path
import pandas as pd
from .backtest import statistics, Result


def write_report(results: dict[str, Result], destination: str | Path,
                 *, ticker: str, synthetic: bool, cost_bps: float) -> Path:
    out = Path(destination)
    out.mkdir(parents=True, exist_ok=True)
    stats = pd.DataFrame({name: statistics(result) for name, result in results.items()}).T
    stats.index.name = 'Strategy'
    stats.to_csv(out / 'metrics.csv', float_format='%.6f')
    comparison = pd.DataFrame({'Date': next(iter(results.values())).curve.Date})
    for name, result in results.items():
        comparison[name] = result.curve.Equity
        result.trades.to_csv(out / f'trades_{name.lower().replace(" ", "_").replace("&", "and")}.csv', index=False)
    comparison.to_csv(out / 'equity_curves.csv', index=False, date_format='%Y-%m-%d')
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(10, 5.5))
        for name in results:
            ax.plot(comparison.Date, comparison[name], label=name, linewidth=1.5)
        ax.set(xlabel='Date', ylabel='Simulated portfolio value (£)',
               title=f'{ticker} — {"SYNTHETIC SMOKE TEST" if synthetic else "RESEARCH ONLY"}')
        ax.grid(alpha=.2)
        ax.legend()
        fig.tight_layout()
        fig.savefig(out / 'equity_curves.png', dpi=170)
        plt.close(fig)
    except ImportError:
        pass
    disclaimer = (
        f'Dataset: {ticker}; {"SYNTHETIC TEST DATA (NOT STOCK DATA)" if synthetic else "yfinance research data"}\n'
        f'Trading cost assumption: {cost_bps:.1f} basis points per side.\n'
        'Model: prior-close signal, next-day adjusted-open execution. Adjusted prices approximate total return, '
        'but are not directly executable trade quotes.\n'
        'Assumes fractional shares, zero cash interest and constant price impact, and excludes tax and platform costs.\n'
        'Only pre-2025 data. No TimesFM forecasts, broker connections, orders or real returns.\n'
        'This is software validation / exploratory research, NOT evidence of profitable trading.\n'
    )
    (out / 'ASSUMPTIONS.txt').write_text(disclaimer)
    print('\n' + disclaimer)
    print(stats.to_string(float_format=lambda x: f'{x:,.2f}'))
    print(f'\nReports saved in: {out.resolve()}')
    return out
