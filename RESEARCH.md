# Earlier research notes

This page describes earlier work. Some sections link to runnable code. In every other case, the numbers come from my own project records and have not been reproduced in this repository. For results that CI recomputes, see [AeroPredict](https://github.com/maahithium/cmapss-rul-benchmark) and [hybrid retrieval](https://github.com/maahithium/beir-hybrid-retrieval).

## TimesFM — empirical forecast evaluation (2026)

**Question.** Does a pretrained time-series forecasting model produce useful improvements over simple baselines, and do any improvements survive transaction costs?

**Approach.** I designed and iterated an AI-assisted Python evaluation workflow comparing TimesFM with random-walk and rolling AR(1) baselines. Historical strategy experiments used 2018–2024 data, with 2025 onwards reserved for future holdout evaluation. The work examined chronological separation, data leakage, reproducibility and after-cost performance.

**Reported result.** My project records describe 3,522 forecast paths and 59 passing automated tests. The study did not find a convincing after-cost advantage over passive benchmarks, so I recommended against live deployment.

**Evidence boundary.** These figures are reported from my earlier project/CV records. The later forecasting-model pipeline, dataset and execution artefacts have not been independently reproduced here. The [original Phase 1 quantitative research code](research/timesfm-phase1/) dated 31 October 2026 has now been recovered and published; its six original tests passed locally. It is a baseline backtester, not a TimesFM inference implementation. The [separate synthetic Python example](research/README.md) illustrates the evaluation principles without claiming to reproduce TimesFM or the historical results.

## Aerospace signal-processing research

[VIBRA-BONE 3.2](research/VIBRA-BONE.md) documents a simulation-based study of longitudinal mechanical-response estimation, identifiability and robust numerical inversion. The case study includes the corrected benchmark denominators and known failure mode. A [runnable numerical companion](research/vibra-identifiability/) demonstrates why identical-signature nuisance states cannot be separated.

## Local language-model systems (2026–present)

**Question.** How can a locally hosted model support tool-using workflows within a constrained memory and compute budget?

**Approach.** My Chuck project uses llama.cpp on consumer mini-PC hardware. Work has included quantised model deployment, measuring inference trade-offs, context management, agent orchestration and isolating or controlling external actions.

**Evaluation focus.** Compare configurations under consistent prompts and hardware settings, record memory and throughput, and distinguish benchmark performance from end-to-end agent reliability. Different configurations have been explored over time; this portfolio does not present a single unverified benchmark as a current system guarantee.

See the [recorded November inference observation and reproducibility protocol](research/CHUCK.md) and the [systems case study](PROJECTS.md#local-ai-agent--self-hosted-inference-and-automation). Original logs, private configuration and operational endpoints are not published.
