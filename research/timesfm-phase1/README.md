# Quantitative research lab — Phase 1 (31 October 2026)

Recovered from my original TimesFM Trading Research Phase 1 archive. This is the baseline research implementation preceding the later forecasting-model study. **It does not implement TimesFM itself.** The six original automated tests passed when the archive was recovered on 15 December 2026. The portfolio copy preserves the original research logic and tests, with a shortened README and no automatic market-data download script.

## Research design

- Compare cash, buy-and-hold and a mechanical trend filter over the same evaluation period.
- Compute signals after each close and execute only at the next adjusted open.
- Account for hypothetical per-side transaction costs and fractional units.
- Reserve observations from 1 January 2025 onwards for later evaluation.
- Calculate equity, drawdown, annualised volatility, estimated costs and exposure.

## Reproduce with synthetic data

Python 3.12 recommended. From this directory:

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m trade_lab demo
```

The demo generates fictional prices and writes a research report under outputs/synthetic_test. No data or generated plots are committed. The historical-download code is retained for provenance, but automated tests and CI do not use market data. Any use of an external data source must comply with its terms.

## Scope

No broker, order placement or real-money execution. Adjusted prices are not executable quotations, costs are illustrative, and tax, real fills, cash interest, corporate-action mechanics and other practical constraints are not fully modelled. This initial baseline is not investment evidence. The later 3,522-path TimesFM study and its reported 59 tests are described separately in [research notes](../../RESEARCH.md); their original execution artefacts have not yet been recovered.

Original archive: TimesFM_Trading_Research_Phase1.zip (31 October 2026).
