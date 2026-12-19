# Maahith Malhotra

I build and evaluate machine-learning and software systems. The two projects below each have their own repository, run on public data, have tests and CI, and publish their results with the code that produced them. On every change to a project, CI downloads its data and recomputes part of its benchmark.

## Machine learning projects

### [AeroPredict: remaining-useful-life prediction on NASA C-MAPSS](https://github.com/maahithium/cmapss-rul-benchmark)

[![AeroPredict CI](https://github.com/maahithium/cmapss-rul-benchmark/actions/workflows/ci.yml/badge.svg)](https://github.com/maahithium/cmapss-rul-benchmark/actions/workflows/ci.yml)

I compare five models on all four turbofan subsets, with 5 seeds each and engine-level validation splits. Gradient-boosted trees on window features reach a test RMSE of **12.0 / 13.0 / 12.7 / 13.9 cycles** (FD001–FD004). They beat a 1D CNN and an LSTM on every subset, and train 7 to 41 times faster. An ablation shows that normalising sensors per operating condition drives most of the FD002/FD004 result (RMSE 16.5 → 13.0 and 18.7 → 13.9). As a leakage check, a model trained on shuffled labels scores no better than the constant baseline.

![Predicted against true remaining life for each test engine, one panel per subset](https://raw.githubusercontent.com/maahithium/cmapss-rul-benchmark/main/results/figures/predictions.png)

`Python` `PyTorch` `scikit-learn` · [repository](https://github.com/maahithium/cmapss-rul-benchmark) · [full results](https://github.com/maahithium/cmapss-rul-benchmark/blob/main/results/summary.md)

### [Hybrid retrieval evaluated on BEIR](https://github.com/maahithium/beir-hybrid-retrieval)

[![Hybrid retrieval CI](https://github.com/maahithium/beir-hybrid-retrieval/actions/workflows/ci.yml/badge.svg)](https://github.com/maahithium/beir-hybrid-retrieval/actions/workflows/ci.yml)

This search engine combines BM25 (SQLite FTS5), MiniLM embeddings, reciprocal-rank fusion and cross-encoder re-ranking. I scored it on four BEIR test sets, 2,677 queries in total. Hybrid search beats BM25 on all four, by **+0.03 to +0.12 nDCG@10** (paired permutation tests, p ≤ 0.015). Re-ranking the hybrid results with a cross-encoder made queries 12 to 189 times slower and never improved nDCG@10. Metrics are checked against `pytrec_eval`. The project also includes a FastAPI service and a Docker image.

![nDCG@10 against median query latency for six retrieval methods on four datasets](https://raw.githubusercontent.com/maahithium/beir-hybrid-retrieval/main/results/figures/quality_latency.png)

`Python` `sentence-transformers` `FastAPI` `Docker` · [repository](https://github.com/maahithium/beir-hybrid-retrieval) · [full results](https://github.com/maahithium/beir-hybrid-retrieval/blob/main/results/summary.md)

## Software projects

| Project | What it is | Evidence |
|---|---|---|
| **[VIGIL](https://github.com/maahithium/Vigil)** | Astronaut health-telemetry simulation with baseline-relative anomaly detection (NASA Space Apps) | TypeScript/React source, unit tests, [CI](https://github.com/maahithium/Vigil/actions/workflows/verify.yml), [live simulation](https://maahithium.github.io/maahithium/vigil/) |
| **[Clarify](https://github.com/maahithium/Clarify-beta)** | Barcode-based UK recycling guidance with Firebase and optional AI tips | JavaScript/React source. [PR #23](https://github.com/maahithium/Clarify-beta/pull/23) adds Firestore security rules with 22 emulator tests and a server-side AI proxy with daily quotas |
| **[MarineScope](PROJECTS.md#marinescope--human-reviewed-underwater-video-analysis)** | Underwater video review: a multimodal model proposes sightings, a person accepts or rejects them | Private repository; [case study](PROJECTS.md#marinescope--human-reviewed-underwater-video-analysis) and [browser demo](demos/) |
| **[StoryTrail](PROJECTS.md#storytrail--location-aware-audio-experiences)** | Location-gated audio stories that account for GPS uncertainty | Private repository; [case study](PROJECTS.md#storytrail--location-aware-audio-experiences) and [browser demo](demos/) |

In progress: a [tool-call evaluation harness](flagships/agent-reliability/) for local LLMs (tested; no model results yet) and [FigDock](PROJECTS.md#figdock--small-business-financial-software), an Android bookkeeping app in Flutter.

## Research notes

[RESEARCH.md](RESEARCH.md) describes earlier work: a TimesFM forecasting study, the VIBRA-BONE vibration-response simulation, and local LLM inference on a mini-PC. Most of its numbers come from my own project records. The original code or raw outputs are not public, so those numbers are labelled as unreproduced. The [recovered backtester](research/timesfm-phase1/) and an [identifiability example](research/vibra-identifiability/) are runnable.

## What these projects show

- **Experimental design.** Splits by engine and by query, multiple seeds, ablations, a shuffled-label leakage control, bootstrap confidence intervals and paired permutation tests.
- **Machine learning.** PyTorch sequence models, gradient boosting, and sparse, dense and hybrid retrieval with cross-encoder re-ranking.
- **Software engineering.** Python packages with pytest and ruff, TypeScript/React apps, FastAPI, Docker, and GitHub Actions jobs that recompute published numbers.
- **Performance debugging.** A documented fix for thread contention between NumPy and PyTorch, which cut dense query encoding from about 118 ms to 7.5 ms (see the [retrieval README](https://github.com/maahithium/beir-hybrid-retrieval#a-performance-bug-found-along-the-way)).

[Verification index](VERIFICATION.md) · [Portfolio website](https://maahithium.github.io/maahithium/)

I am looking for roles in machine-learning engineering, applied AI and software engineering.
