# Verification index

Where to check each claim in this portfolio, and what each check does and does not cover.

## Recomputed in CI

These GitHub Actions jobs download public data and recompute numbers that are committed in the repository. A job fails if a result differs from the committed value by more than its tolerance.

| Project | What CI recomputes | Tolerance | Workflow |
|---|---|---|---|
| AeroPredict | FD001 and FD004 test RMSE for the constant, ridge and gradient-boosted tree models, seed 0, from the NASA archive (SHA-256 checked) | 0.05 cycles | [cmapss-rul-benchmark CI](https://github.com/maahithium/cmapss-rul-benchmark/actions/workflows/ci.yml) |
| Hybrid retrieval | SciFact nDCG@10 for BM25 (with and without stemming), dense and hybrid retrieval, using the pinned encoder revision | 0.002 | [beir-hybrid-retrieval CI](https://github.com/maahithium/beir-hybrid-retrieval/actions/workflows/ci.yml) |

The remaining results were produced locally with the commands in each README:

- AeroPredict: the other seeds and subsets, and the CNN and LSTM runs.
- Hybrid retrieval: the other datasets, and cross-encoder re-ranking.

Each results folder records the code commit, library versions and dataset hash. On the same library versions, reruns matched the committed numbers exactly, including the PyTorch models. When the two projects moved to their own repositories, I reran every AeroPredict run and every retrieval method there. All accuracy metrics and predictions matched the earlier runs exactly; only timings changed.

## Tested in CI

| Project | Checks | Workflow |
|---|---|---|
| VIGIL | 13 unit tests, type check, production build | [Vigil verify.yml](https://github.com/maahithium/Vigil/actions/workflows/verify.yml) |
| Tool-call harness | 8 unit tests and an oracle run (no model) | [agent-reliability.yml](https://github.com/maahithium/maahithium/actions/workflows/agent-reliability.yml) |
| Backtester (TimesFM Phase 1) | 14 unit tests and a synthetic-data run | [timesfm-phase1.yml](https://github.com/maahithium/maahithium/actions/workflows/timesfm-phase1.yml) |
| VIBRA-BONE identifiability example | 5 unit tests and the numerical experiment | [inverse-example.yml](https://github.com/maahithium/maahithium/actions/workflows/inverse-example.yml) |
| Browser demos | Node tests; Playwright navigation, CSV export and layout checks | [demos.yml](https://github.com/maahithium/maahithium/actions/workflows/demos.yml), [browser-demo.yml](https://github.com/maahithium/maahithium/actions/workflows/browser-demo.yml) |
| Clarify | Lint, 11 server unit tests, quota tests and 22 Firestore rules and seed tests in the emulator, on the [PR #23](https://github.com/maahithium/Clarify-beta/pull/23) branch | [Clarify Actions](https://github.com/maahithium/Clarify-beta/actions) |

## Not independently verifiable

- **Earlier research results** in [RESEARCH.md](RESEARCH.md): the TimesFM study, the VIBRA-BONE mission benchmark and the Chuck throughput run. They come from my own records, and the code or raw outputs are not public.
- **MarineScope, StoryTrail and FigDock.** Their repositories are private. The [case studies](PROJECTS.md) describe them, and the [browser demos](demos/) are separate, simplified reimplementations.

## Security checks

[history-audit.yml](https://github.com/maahithium/maahithium/actions/workflows/history-audit.yml) runs Gitleaks over the full history of the public repositories and checks that the deployed pages respond. A clean scan does not prove that no secrets exist.
