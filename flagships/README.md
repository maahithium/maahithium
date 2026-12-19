# Flagship projects

The two benchmarked projects now have their own repositories. Each is a Python package with pinned requirements, tests and a CI workflow that recomputes committed results.

| Project | Data | Headline result | CI |
|---|---|---|---|
| [AeroPredict](https://github.com/maahithium/cmapss-rul-benchmark) | NASA C-MAPSS FD001–FD004 | Gradient-boosted trees: test RMSE 12.0–13.9 cycles, ahead of a CNN and an LSTM, over 5 seeds | Tests, lint, and recomputation of committed FD001/FD004 results |
| [Hybrid retrieval](https://github.com/maahithium/beir-hybrid-retrieval) | BEIR SciFact, NFCorpus, FiQA, ArguAna | BM25 + dense fusion: +0.03 to +0.12 nDCG@10 over BM25, p ≤ 0.015 on all four | Tests, lint, recomputation of SciFact results, container smoke test |
| [Tool-call harness](agent-reliability/) | 10 hand-written cases | None yet: the harness is tested, but no real model has been scored | Tests and an oracle run |

These projects were built with substantial help from an AI coding assistant. Every published number comes from the committed code, and the commands in each README regenerate it.
