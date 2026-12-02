# Continuous batching results (draft)

Bundle `0f0d868b26c7`, vLLM KV budget 3,422,552,064 bytes, prefix cache on, $0.71/hour, SLO p99 TTFT ≤ 2.0 s and p99 TPOT ≤ 100 ms. `hf-b*` rows are the Hugging Face Transformers baseline (static batches, padded, no PagedAttention, no prefix cache).

## Chat

| Configuration | Repeats | Capacity (mean ± sd) | Output tokens/s at capacity | $ per million output tokens | $ per 1,000 requests |
| --- | ---: | ---: | ---: | ---: | ---: |
| continuous | 1 | below lowest tried rate | — | > 0.15 | — |
| hf-b16 | 1 | below lowest tried rate | — | > 0.15 | — |
| hf-b8 | 1 | below lowest tried rate | — | > 0.15 | — |
| static-b16 | 1 | below lowest tried rate | — | > 0.15 | — |


Full-load throughput (latency ignored; best trial that served every request):

| Configuration | Output tokens/s | $ per million output tokens | At rate(s) |
| --- | ---: | ---: | --- |
| continuous | 437.1 ± 0.0 | 0.451 | 8 |
| hf-b16 | 35.9 ± 0.0 | 5.500 | 8 |
| hf-b8 | 32.0 ± 0.0 | 6.162 | 8 |
| static-b16 | 72.7 ± 0.0 | 2.712 | 8 |


