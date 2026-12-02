# Continuous batching results (draft)

Bundle `0f0d868b26c7`, vLLM KV budget 3,422,552,064 bytes, prefix cache on, $0.71/hour, SLO p99 TTFT ≤ 2.0 s and p99 TPOT ≤ 100 ms.

## Chat

| Configuration | Repeats | Capacity (mean ± sd) | Output tokens/s at capacity | $ per million output tokens | $ per 1,000 requests |
| --- | ---: | ---: | ---: | ---: | ---: |
| continuous | 3 | 3.333 ± 0.289 | 502.3 ± 37.5 | 0.394 ± 0.031 | 0.066 ± 0.005 |
| static-b16 | 3 | below lowest tried rate | — | > 9.40 | — |
| static-b32 | 1 | below lowest tried rate | — | > 9.40 | — |
| static-b8 | 1 | below lowest tried rate | — | > 9.40 | — |

- continuous, repeat 0: capacity 3.5 (first fail 4), 1000 requests; p99 TTFT 0.455 s, 95% CI [0.429, 0.483]; p99 TPOT 97 ms
- continuous, repeat 1: capacity 3.0 (first fail 3.5), 1000 requests; p99 TTFT 0.481 s, 95% CI [0.446, 0.496]; p99 TPOT 97 ms
- continuous, repeat 2: capacity 3.5 (first fail 4), 1000 requests; p99 TTFT 0.460 s, 95% CI [0.428, 0.489]; p99 TPOT 97 ms
- **Check:** continuous, repeat 2, rate 4: 1 request(s) failed on the server; the trial counts as failed, so rerun it if it would otherwise have passed.

Full-load throughput (latency ignored; best trial that served every request):

| Configuration | Output tokens/s | $ per million output tokens | At rate(s) |
| --- | ---: | ---: | --- |
| continuous | 562.2 ± 33.2 | 0.351 | 4, 4, 3.5 |

- Continuous vs static-b16: at least 96% lower cost per token (static failed at every tried rate).
- Continuous vs static-b32: at least 96% lower cost per token (static failed at every tried rate).
- Continuous vs static-b8: at least 96% lower cost per token (static failed at every tried rate).

## Agent

| Configuration | Repeats | Capacity (mean ± sd) | Output tokens/s at capacity | $ per million output tokens | $ per 1,000 requests |
| --- | ---: | ---: | ---: | ---: | ---: |
| continuous | 3 | 0.792 ± 0.072 | 86.7 ± 7.3 | 2.285 ± 0.183 | 0.053 ± 0.004 |
| static-b16 | 3 | below lowest tried rate | — | > 27.34 | — |
| static-b32 | 1 | below lowest tried rate | — | > 27.34 | — |
| static-b8 | 1 | below lowest tried rate | — | > 27.34 | — |

- continuous, repeat 0: capacity 0.75 (first fail 0.875), 1002 requests; p99 TTFT 0.493 s, 95% CI [0.457, 0.513]; p99 TPOT 92 ms
- continuous, repeat 1: capacity 0.875 (first fail 1), 1002 requests; p99 TTFT 0.517 s, 95% CI [0.497, 0.547]; p99 TPOT 99 ms
- continuous, repeat 2: capacity 0.75 (first fail 0.875), 1002 requests; p99 TTFT 0.450 s, 95% CI [0.443, 0.490]; p99 TPOT 91 ms

Full-load throughput (latency ignored; best trial that served every request):

| Configuration | Output tokens/s | $ per million output tokens | At rate(s) |
| --- | ---: | ---: | --- |
| continuous | 107.4 ± 0.0 | 1.837 | 1, 1, 1 |

- Continuous vs static-b16: at least 92% lower cost per token (static failed at every tried rate).
- Continuous vs static-b32: at least 92% lower cost per token (static failed at every tried rate).
- Continuous vs static-b8: at least 92% lower cost per token (static failed at every tried rate).

