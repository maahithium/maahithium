# Selected engineering case studies

These short case studies describe the design and scope of personal projects whose operational repositories are not public. They contain no private source code, credentials, personal data or deployment configuration. Prototype status is distinguished from verified production use.

## MarineScope — human-reviewed underwater video analysis

**Problem.** Reviewing underwater footage manually is time-consuming, and automated identification can be unreliable in low visibility or when organisms pass through the frame quickly.

**Design.** A React and TypeScript interface supports short video uploads, candidate observations with timestamps, and a human review workflow. An Express backend provides multimodal model integration. The reviewer can inspect, amend or reject candidate observations and export structured findings.

```mermaid
flowchart LR
    A[Video] --> B[Input validation]
    B --> C[AI candidate observations]
    C --> D[Human evidence review]
    D --> E[CSV or PDF report]
```

**Engineering evidence.** The private repository includes unit tests for timestamp formatting, taxon normalisation, upload size and format validation, duration limits and CSV generation. On the private sanitised review branch, automated tests, type checking, build and clean-source credential scanning passed, including CSV formula-like input and multiline metadata regression tests. No live provider or deployment verification is claimed.

**Limitations.** This is an evidence-review prototype, not a scientifically validated species census. Sampling and environmental conditions can affect results.

## StoryTrail — location-aware audio experiences

**Problem.** Connect a walking route to audio narratives while accounting for real-world GPS uncertainty.

**Design.** A mobile-oriented React and TypeScript interface uses a Leaflet map, browser geolocation and distance calculations to determine proximity. A clearly identified demo mode allows remote evaluation. Audio playback supports narration and a browser speech-synthesis fallback.

```mermaid
flowchart LR
    A[Location permission] --> B[GPS position and accuracy]
    B --> C[Distance and proximity calculation]
    C --> D[Unlock decision]
    D --> E[Audio playback]
```

**Engineering evidence.** The private sanitised review branch passed automated tests, type checking, build and clean-source credential scanning, including invalid coordinates, non-finite accuracy, and uncertainty crossing the unlock radius. No live Firebase deployment or physical-presence validation is claimed.

**Limitations.** GPS uncertainty and straight-line distances do not establish a reliable pedestrian route or physical presence.

## FigDock — small-business financial software

**Problem.** Provide small businesses with an organised way to record and review financial information across users and devices.

**Design focus.** Android-first Flutter application, structured financial records, configurable fields, role-based access and offline-first behaviour. Development has included validation, data integrity, recovery and access-control considerations.

**Status.** Under development and internal testing. No general production release or independent audit acceptance is claimed. The [public legal documentation repository](https://github.com/maahithium/FigDock-Legal) is separate from the application source.

## Local AI agent — self-hosted inference and automation

**Problem.** Explore how language models can support repeatable tasks using locally hosted compute rather than depending entirely on a remote model API.

**Design focus.** Linux-based service orchestration, local llama.cpp inference, agent workflows, browser integration and Python automation. Separating inference from orchestration enables individual service monitoring and controlled workflow execution.

**Status.** Personal experimental infrastructure. A [historical inference observation and reproducibility protocol](research/CHUCK.md) distinguishes reported throughput from validated repeatable measurements. No public operational endpoints, credentials, private prompts or deployment details are included in this portfolio.

---

Public source examples: [VIGIL](https://github.com/maahithium/Vigil) and [Clarify](https://github.com/maahithium/Clarify-beta).

## Runnable examples

[Run the standalone MarineScope and StoryTrail demonstrations](demos/README.md). They use synthetic inputs and are newly implemented, dependency-free illustrations rather than the original applications.
