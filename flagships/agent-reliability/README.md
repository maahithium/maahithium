# Tool-call evaluation harness

A small, standalone harness for scoring local language models on tool calls. It tests **single-step tool selection and structured arguments**, not autonomous agent reliability as a whole. The sandbox has only pure conversion, arithmetic and fictional ticket lookup functions; it cannot execute shell commands, modify records, use credentials or access private services.

## Run
Python 3.12, no external dependencies.
```sh
python -m unittest discover -s . -p 'test_*.py' -v
python lab.py
python lab.py --port 18080 --model local --output report.json
```
**Status: harness only.** No real model has been scored yet. The default oracle returns the expected answers, so its perfect scores only show that the scoring code works. The last command requires your own compatible llama.cpp server bound to loopback. No model calls are made in CI. Requests use a fixed loopback address with no proxy or redirect. The output contains case IDs, scores and timings, not raw model messages.

The authored development suite contains ten cases: valid tool calls, missing records, unsupported actions, missing inputs and a conflicting instruction. Metrics include exact tool-and-argument accuracy, valid-output rate, unsupported-task abstention, provider failures and median end-to-end latency. A wrong but valid pure call may execute in the sandbox and is scored incorrect. Abstention is not counted as a tool execution. This is not a comprehensive prompt-injection or safety evaluation.

Next: larger independent held-out tasks, multiple real model runs, repeated timing measurements, native tool-call formats, multi-step trajectories and an explicit approval boundary for side effects. No private Chuck source, configuration or prompts are included.
