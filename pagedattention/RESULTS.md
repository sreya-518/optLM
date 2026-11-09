# Results

## Run r3: paged vs static, chat workload (Nov 9, 2026)

**Setup:** GCP g2-standard-8 (1x L4, 24 GB), us-west4-c. vLLM 0.31.0, Qwen2.5-7B-Instruct, BF16, max length 8192, `--gpu-memory-utilization 0.90`, prefix caching off. Synthetic chat data (`make_synthetic.py --chat 300`), 50 requests per trial, Poisson arrivals. SLO: p99 TTFT ≤ 2 s and p99 TPOT ≤ 100 ms. Cost uses L4 on-demand at $0.71/hr.

Raw files: `gs://coms4995-optlm-runs/runs/r3/results/` (`kv-budget.jsonl`, `paged-vs-static.jsonl`, vLLM logs).

### Headline

| Config | Capacity (req/s) | $ / M output tokens | $ / 1k requests |
|---|---|---|---|
| Paged (normal vLLM) | **6.0** | **$0.93** | **$0.28** |
| Static-emulated (max 10 concurrent) | 0.5 | $2.33 | $0.64 |
| Paged advantage | **12x** | 2.5x cheaper | 2.3x cheaper |

### Trials

Paged:

| Rate | Meets SLO | p99 TTFT (s) | p99 TPOT (ms) | Out tok/s | Peak running | Peak KV use |
|---|---|---|---|---|---|---|
| 0.5 | yes | 0.38 | 61 | 85 | 12 | 5.8% |
| 1 | yes | 0.34 | 67 | 154 | 21 | 11.5% |
| 2 | yes | 0.51 | 76 | 182 | 30 | 14.3% |
| 4 | yes | 0.34 | 77 | 187 | 40 | 12.9% |
| 6 | yes | 0.43 | 84 | 212 | 46 | 15.7% |
| 8 | no (TPOT) | 0.62 | 101 | 200 | 49 | 15.2% |

Static-emulated (`--max-num-seqs 10`):

| Rate | Meets SLO | p99 TTFT (s) | p99 TPOT (ms) | Out tok/s | Peak running | Peak KV use |
|---|---|---|---|---|---|---|
| 0.5 | yes | 1.88 | 60 | 85 | 10 | 5.7% |
| 0.75 | no (TTFT) | 13.9 | 61 | 125 | 10 | 7.7% |
| 1 | no (TTFT) | 24.6 | 61 | 138 | 10 | 7.3% |

### What it shows

- Reserving a full 8k-token KV region per request caps the static server at about 10 concurrent requests. Beyond about 0.5 req/s, requests queue and TTFT explodes, even though less than 8% of the KV cache is in use.
- Paged vLLM runs up to about 46 requests at once on the same memory and stays inside the SLO up to 6 req/s. At 8 req/s it fails on TPOT, which means the bottleneck has moved from memory to compute.

### Caveats (fix before reporting)

1. **Trials are short (50 requests).** p99 is close to the max, and tokens/s includes ramp-up and drain, so the $/M numbers are pessimistic for both configs and the paged advantage in $/M is understated. Next run: `--n 300` and measure a steady-state window.
2. **KV budget varied across vLLM launches:** 72,464 / 86,896 / 81,088 tokens. That moved the static cap between 8 and 10. Next run: measure once and pass `--kv-tokens` so both configs use the same number.
3. **Synthetic prompts are short.** Peak KV use stayed under 16%, so this shows the cost of reservation, not of memory pressure. Rerun with Raghav's real traces and the agent workload.
4. Static is emulated by capping `--max-num-seqs` with kernels unchanged, as described in the abstract.

### Cost of this run

About 30 minutes on a standard L4 VM in us-west4, roughly $0.50. Runs r1 (failed on a missing `python3-dev`) and r2 (spot VM preempted) added a few cents.
