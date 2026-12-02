# Continuous batching results (draft)

Bundle `0f0d868b26c7`, vLLM KV budget 3,422,552,064 bytes, prefix cache on, $0.71/hour, SLO p99 TTFT ≤ 2.0 s and p99 TPOT ≤ 100 ms.

## Chat

| Configuration | Repeats | Capacity (mean ± sd) | Output tokens/s at capacity | $ per million output tokens | $ per 1,000 requests |
| --- | ---: | ---: | ---: | ---: | ---: |
| continuous | 1 | below lowest tried rate | — | > 0.29 | — |
| direct | 1 | below lowest tried rate | — | > 0.29 | — |


Full-load throughput (latency ignored; best trial that served every request):

| Configuration | Output tokens/s | $ per million output tokens | At rate(s) |
| --- | ---: | ---: | --- |
| continuous | 580.0 ± 0.0 | 0.340 | 4 |
| direct | 580.2 ± 0.0 | 0.340 | 4 |


