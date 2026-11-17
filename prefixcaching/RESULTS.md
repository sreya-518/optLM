# Prefix-caching results

## Pilot setup

| Parameter | Value |
| --- | --- |
| Runs | 16 November 2026 UTC; one repeat per workload |
| Model | Llama 3.1 8B Instruct, BF16; revision `0e9e39f249a16976918f6564b8830bc894c89659` |
| Server / GPU | vLLM 0.31.0; one NVIDIA L4, 23,034 MiB reported memory |
| Context / KV budget | 8,192 tokens / fixed 2 GiB for every configuration |
| Workloads | 1,000 chat requests; 200 agent sessions containing 1,002 requests |
| Offered traffic | Frozen BurstGPT arrivals; chat 1 request/s, agent 1 session start/s |
| Cache protocol | Fresh server per configuration; 20 warm-up requests excluded; prefix cache reset after warm-up for cache-on |
| Other optimizations | Continuous batching and PagedAttention enabled; speculative decoding disabled |
| Cost assumption | $10/hour, as entered for these pilots |
| Latency targets | p99 TTFT ≤2 s; p99 per-request average TPOT ≤100 ms |

## Measured results

| Workload | Prefix cache | p99 TTFT (s) | p99 TPOT (ms) | Output tokens/s | $/million output tokens | Meets targets |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Chat | Off | 0.433 | 73.7 | 163.45 | 16.995 | Yes |
| Chat | On | 0.402 | 72.3 | 163.49 | 16.990 | Yes |
| Agent | Off | 12.908 | 277.1 | 83.46 | 33.284 | No |
| Agent | On | 0.497 | 107.2 | 107.49 | 25.843 | No |

| Workload | Prefix cache | Token cache-hit rate | Sampled peak KV usage | Peak running requests | KV preemptions |
| --- | --- | ---: | ---: | ---: | ---: |
| Chat | Off | — | 50.9% | 27 | 0 |
| Chat | On | 32.7% | 45.2% | 26 | 0 |
| Agent | Off | — | 100.0% | 33 | 15 |
| Agent | On | 72.4% | 85.3% | 20 | 0 |

All four trials completed every request with zero request or metrics errors.
Their protocol IDs match. Request IDs, output lengths, frozen arrival schedules
and dependent agent steps were checked against the shared bundle. Client dispatch
lateness p99 was below 3.2 ms in all trials.

At this offered rate, agent cache-on throughput was 28.8% higher and p99 TTFT was
about 26 times lower. Cache-off exhausted its KV budget and had 15 preemptions.
Chat throughput was nearly identical between configurations. These pilots do
not isolate the contributions of prefix reuse, memory pressure and queueing.

## Limits and next measurements

| Item | Status |
| --- | --- |
| Shared budget for upcoming runs | 26,112 tokens = 3,422,552,064 bytes (3.1875 GiB); startup verification and new pilots pending |
| Full rate grid and repeats | Pending; rates 0.5, 1, 2, 4, 8 across three repeats |
| Cost at SLO-passing capacity | Pending full sweeps; the table reports costs at the pilot rate |
| Price normalization | Pilot costs assume $10/hour; the abstract uses $0.71/hour for the L4 |
| Hardware memory interpretation | Results apply to the selected 2 GiB KV budget |
| Combined optimization comparisons | Pending integration with the other workstreams |

## Provenance

| Artifact | Identifier |
| --- | --- |
| Shared bundle | `0f0d868b26c7c5a1c5aebc73dcf68bb5ba78fbcdd3af8fb01fde3b40e82a43da` |
| Chat run | `pilot-chat-r1-repeat0-20261116-022835` |
| Agent run | `pilot-agent-r1-repeat0-20261116-030847` |
| Benchmark script SHA-256 | `27e66f340e822735399e45640d1a1d520177a2d6121a303e7a8ed549e081402e` |

Raw pilot files are backed up locally under
`prefixcaching/results/pilot-review-20261116/` and are excluded from Git.
