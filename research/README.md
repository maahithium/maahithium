# Reproducible Python example: rolling forecast evaluation

This is a small, newly created portfolio example, not the original TimesFM code or a backtest of financial assets. It demonstrates a chronological split, one-step random-walk and AR(1) baselines, mean absolute error and a regression test for future-data leakage.

Run from the repository root with Python 3.11 or later:

```sh
python3 research/evaluate.py
python3 -m unittest discover -s research -p 'test_*.py' -v
```

No packages, credentials or downloads are required. The signal is synthetic and deterministic; no results should be interpreted as evidence of model superiority in real markets. See [research notes](../RESEARCH.md) for the earlier study and its evidence boundary.
