# Empirical AI and engineering research

## TimesFM — empirical forecast evaluation (2026)

**Question.** Does a pretrained time-series forecasting model produce useful improvements over simple baselines, and do any improvements survive transaction costs?

**Approach.** I designed and iterated an AI-assisted Python evaluation workflow comparing TimesFM with random-walk and rolling AR(1) baselines. Historical strategy experiments used 2018–2024 data, with 2025 onwards reserved for future holdout evaluation. The work examined chronological separation, data leakage, reproducibility and after-cost performance.

**Reported result.** My project records describe 3,522 forecast paths and 59 passing automated tests. The study did not find a convincing after-cost advantage over passive benchmarks, so I recommended against live deployment.

**Evidence boundary.** These figures are reported from my earlier project/CV records. The original pipeline, dataset and execution artefacts are not available in this public repository and have not been independently reproduced here. The [separate synthetic Python example](research/README.md) illustrates the evaluation principles without claiming to reproduce TimesFM or the historical results.

## Local language-model systems (2026–present)

**Question.** How can a locally hosted model support tool-using workflows within a constrained memory and compute budget?

**Approach.** My Chuck project uses llama.cpp on consumer mini-PC hardware. Work has included quantised model deployment, measuring inference trade-offs, context management, agent orchestration and isolating or controlling external actions.

**Evaluation focus.** Compare configurations under consistent prompts and hardware settings, record memory and throughput, and distinguish benchmark performance from end-to-end agent reliability. Different configurations have been explored over time; this portfolio does not present a single unverified benchmark as a current system guarantee.

See the [systems case study](PROJECTS.md#local-ai-agent--self-hosted-inference-and-automation). Original logs, private configuration and operational endpoints are not published.
