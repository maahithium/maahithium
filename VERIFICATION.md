# Verification and reproducibility

A selected evidence index for the portfolio. A successful build or test run establishes the checks executed in that environment, not a production certification or a guarantee of correctness. Synthetic data and private-project case studies are labelled accordingly.

| Project | Inspectable evidence | Scope |
|---|---|---|
| VIGIL | [Source](https://github.com/maahithium/Vigil) · [Locked build and tests](https://github.com/maahithium/Vigil/actions/runs/49695545880) · [Live simulation](https://maahithium.github.io/maahithium/vigil/) | Educational telemetry simulation; not clinical or flight validation |
| VIBRA-BONE | [Numerical example](research/vibra-identifiability/) · [Five tests and numerical experiment](https://github.com/maahithium/maahithium/actions/runs/49587038866) | New reproducible example of the documented inverse model; original 416-mission benchmark not rerun |
| TimesFM research | [Recovered original baseline and subsequent improvements](research/timesfm-phase1/) · [13 tests and synthetic run](https://github.com/maahithium/maahithium/actions/runs/49600591509) | No live trading or TimesFM inference; later original study results are reported separately |
| Clarify | [Public source](https://github.com/maahithium/Clarify-beta) · [Backend candidate](https://github.com/maahithium/Clarify-beta/pull/23) · [Integration checks](https://github.com/maahithium/Clarify-beta/actions/runs/49600724920) | Candidate only; isolated emulator checks, no production enablement |
| MarineScope / StoryTrail | [Case studies](PROJECTS.md) · [Browser examples](https://maahithium.github.io/maahithium/demos/) · [Browser checks](https://github.com/maahithium/maahithium/actions/runs/49587152753) | Synthetic public companions; original application sources are private |
| FigDock | [Case study](PROJECTS.md#figdock--small-business-financial-software) | Internal testing; no production or independent acceptance claim |
| Chuck | [Inference observation](research/CHUCK.md) | Historical reported measurement and proposed benchmark protocol; not a new measurement |

## Public infrastructure

- [Public repository history and deployed-link audit](https://github.com/maahithium/maahithium/actions/runs/49652591919): Gitleaks scan of four active public repositories and HTTP/content checks of the portfolio and policy pages. A negative scan does not guarantee the absence of secrets.
- [Latest portfolio workflows](https://github.com/maahithium/maahithium/actions): ongoing checks as the source changes.
- [Current VIGIL build provenance](https://maahithium.github.io/maahithium/vigil/SOURCE.txt): source revision of the deployed static simulation.

Run instructions are in each public example's README. The portfolio website has no live AI credentials or access to private operational systems.
