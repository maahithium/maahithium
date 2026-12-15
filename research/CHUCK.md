# Chuck — local language-model inference engineering

## System

A personal experimental inference and agent environment on a Minisforum SER8, with an AMD Ryzen 7 8745HS and Radeon 780M integrated graphics. The system separates llama.cpp inference from agent orchestration and local service management.

## Reported inference observation (9 November 2026)

An earlier project record documents one successful generation run with the Qwen3.8-27B-UD-Q4_K_M model, Vulkan, a configured context capacity of 65,536 tokens, Flash Attention, Q8_0 key/value cache and speculative MTP decoding (maximum draft length two). Memory-mapped loading was used.

| Quantity | Recorded value |
|---|---:|
| Generated tokens | 479 |
| Prompt processing rate | 13.84 tokens/s |
| Generation rate | 6.2055 tokens/s |
| Reported generation duration | 77.03 s |
| Drafted tokens | 444 |
| Accepted drafted tokens | 257 |
| Derived draft acceptance fraction | 57.9% |

These are user-reported values from a historical run, not a newly reproduced llama-bench result. Configured context capacity is not proof that the prompt filled that capacity. The original prompt, raw trace, exact build revision and repeat trials are unavailable in this repository. Acceptance fraction describes speculative draft acceptance, not answer accuracy. No throughput improvement or performance comparison can be established from this single observation.

## Reproduction protocol

For a new benchmark, record the model file hash and llama.cpp build revision, backend and offload, KV-cache precision, context capacity and actual input length, thread settings, batch sizes, speculative settings, memory usage, warm-up policy and power state. Repeat fixed-prompt and fixed-token generation runs at least five times; report per-run values, median and spread. Keep provider/model quality evaluation separate from speed measurements. Preserve raw machine-readable logs and remove operational paths, endpoints, secrets and prompt content before publication.

No model weights, private agent prompts, customer data or operational infrastructure are included here.
