# Prefix-caching results

## Latest shared-budget rate grid — three verified repeats

Updated 22 November 2026. **Repeats 0, 1 and 2 are complete and verified** across both workloads, all five rates and both cache settings: **60 trials / 60,060 requests**, with zero request or metrics errors. The final archive was recovered from the retained disk using a temporary CPU-only VM, verified locally, and backed up. No inference was rerun during recovery; the recovery VM was deleted afterward.

### Setup

| Parameter | Value |
| --- | --- |
| Measurement date | 19–20 November 2026 UTC; repeats 0, 1 and 2 |
| Hardware | GCP g2-standard-8, one NVIDIA L4, Singapore (`asia-southeast1-c`); 23,034 MiB; driver 580.178.04 |
| Server / model | vLLM 0.31.0; Llama 3.1 8B Instruct, BF16; revision `0e9e39f249a16976918f6564b8830bc894c89659` |
| Context / fixed KV budget | 8,192-token context; **26,112 KV tokens = 3,422,552,064 bytes (3.1875 GiB)**; verified in startup logs |
| Chat workload | 1,000 independent requests per trial; rates 0.5, 1, 2, 4, 8 requests/s |
| Agent workload | 200 complete sessions / 1,002 model requests per trial; rates 0.5, 1, 2, 4, 8 session starts/s |
| Scheduling | Same frozen BurstGPT arrivals in each pair; agent steps wait for the previous response and recorded tool delay |
| Cache protocol | Fresh server per configuration; 20 warm-up requests excluded; cache-on reset after warm-up; repeats 0 and 2 off→on, repeat 1 on→off |
| Other optimizations | Continuous batching and PagedAttention enabled; speculative decoding disabled |
| Cost normalization | $0.71/hour, the team GPU-price convention; **not actual Singapore VM billing** |
| Targets | p99 TTFT ≤2 s and p99 per-request average TPOT ≤100 ms; strict `<` gives identical verdicts for these trials |

### Capacity and cost at capacity

Capacity is the highest **tested** rate that passes both targets with complete, error-free results. Every grid rate was tested; there is no bisection or extrapolation. Capacity is selected separately for each repeat. Throughput includes arrival ramp-up and response drain; cost is calculated from that measured throughput.

Values after `±` are the **sample standard deviation across three repeats**, not confidence intervals. No request-level pooling is used to decide whether a trial passes.

| Workload | Cache | Capacity, repeat 0 / 1 / 2 | Output tokens/s at capacity, mean ± SD | $/million output tokens, mean ± SD |
| --- | --- | --- | ---: | ---: |
| Chat | Off | 2 / 2 / 2 | 316.384 ± 0.039 | 0.623363 ± 0.000076 |
| Chat | On | 2 / 2 / 2 | 316.631 ± 0.038 | 0.622877 ± 0.000076 |
| Agent | Off | No passing tested rate in any repeat | — | — |
| Agent | On | 0.5 / 0.5 / 0.5 | 56.232 ± 0.008 | 3.507286 ± 0.000523 |

Capacity units are requests/s for chat and session starts/s for agent. The table above covers the original three-repeat grid (0.5–8). Agent cache-off failing at 0.5 does **not** mean zero capacity. A supplementary trial at 0.25 also fails TPOT (below); lower rates remain unmeasured. Since its passing capacity is unknown, an agent capacity ratio and cost saving at SLO-passing capacity cannot be calculated.

### Latency across the full rate grid

Each value is the mean ± sample SD of the three **per-trial p99 values**. The pass count is computed from the original individual-trial verdicts, not from the displayed averages. TTFT has 1,000 samples per chat trial and 1,002 per agent trial; TPOT has 973 chat samples (27 one-token outputs are excluded) and 1,002 agent samples.

| Workload | Offered rate | Cache | p99 TTFT (s), mean ± SD | p99 TPOT (ms), mean ± SD | Passing repeats |
| --- | ---: | --- | ---: | ---: | ---: |
| Chat | 0.5 | Off | 0.433 ± 0.020 | 65.8 ± 0.2 | 3/3 |
| Chat | 0.5 | On | 0.385 ± 0.013 | 65.2 ± 0.1 | 3/3 |
| Chat | 1 | Off | 0.432 ± 0.010 | 74.0 ± 0.3 | 3/3 |
| Chat | 1 | On | 0.402 ± 0.026 | 72.3 ± 0.4 | 3/3 |
| Chat | 2 | Off | 0.482 ± 0.016 | 84.0 ± 0.7 | 3/3 |
| Chat | 2 | On | 0.435 ± 0.012 | 80.1 ± 0.2 | 3/3 |
| Chat | 4 | Off | 7.640 ± 1.296 | 202.2 ± 20.7 | 0/3 |
| Chat | 4 | On | 0.477 ± 0.008 | 101.5 ± 1.2 | 0/3 |
| Chat | 8 | Off | 91.515 ± 3.761 | 289.6 ± 7.0 | 0/3 |
| Chat | 8 | On | 58.389 ± 3.828 | 395.3 ± 28.3 | 0/3 |
| Agent | 0.5 | Off | 1.453 ± 0.132 | 180.9 ± 2.3 | 0/3 |
| Agent | 0.5 | On | 0.373 ± 0.014 | 79.5 ± 1.1 | 3/3 |
| Agent | 1 | Off | 7.468 ± 0.905 | 388.5 ± 9.5 | 0/3 |
| Agent | 1 | On | 0.485 ± 0.008 | 106.2 ± 2.1 | 0/3 |
| Agent | 2 | Off | 19.868 ± 0.551 | 414.4 ± 17.4 | 0/3 |
| Agent | 2 | On | 9.932 ± 0.918 | 376.6 ± 16.0 | 0/3 |
| Agent | 4 | Off | 28.378 ± 0.718 | 469.4 ± 13.0 | 0/3 |
| Agent | 4 | On | 19.955 ± 0.525 | 416.7 ± 6.9 | 0/3 |
| Agent | 8 | Off | 30.903 ± 0.745 | 459.7 ± 11.4 | 0/3 |
| Agent | 8 | On | 25.093 ± 0.846 | 448.6 ± 8.8 | 0/3 |

### Prefix reuse under load

The rates below are token-weighted vLLM counter deltas during the measured portion of each cache-on trial, excluding warm-up. Displayed SD is in percentage points. Cache-off counters have no meaningful query denominator. These are per-trial aggregate hit rates, not a distribution of per-request cache hits.

| Offered rate | Chat cache-on hit rate, mean ± SD | Agent cache-on hit rate, mean ± SD |
| ---: | ---: | ---: |
| 0.5 | 33.00 ± 0.00% | 72.44 ± 0.01% |
| 1 | 32.94 ± 0.00% | 72.45 ± 0.01% |
| 2 | 32.96 ± 0.00% | 36.27 ± 1.45% |
| 4 | 32.88 ± 0.00% | 23.37 ± 0.02% |
| 8 | 32.50 ± 0.02% | 20.43 ± 0.05% |

### Interpretation

- **Chat:** both cache settings pass through 2 requests/s and fail at 4 and 8 in all three repeats. Caching reduces latency and pressure at 4 requests/s, but cache-on still narrowly exceeds the 100 ms TPOT target. The measured cost difference at the shared grid capacity is under 0.1%; these runs do not demonstrate a material chat capacity gain.
- **Agent:** cache-on passes at 0.5 sessions/s in all three repeats, while cache-off fails there. At 1 session/s, cache-on improves TTFT substantially but still fails TPOT. A supplementary cache-off test at 0.25 also fails TPOT; no passing cache-off capacity has yet been measured.
- **Reuse:** low-rate agent cache hits are about 72.4%, versus about 33% for chat. Agent hits fall at higher offered load; growing recorded history is a reuse opportunity, not a guarantee that cached prefixes remain available under pressure.
- **Workload differences:** agent prompts average 634 tokens with 23-token outputs, versus chat 107-token prompts and 168-token outputs. An agent session averages 5.01 requests. Equal numeric chat and agent rates therefore represent different offered loads and prefill/decode mixes.

### Supplementary rate-6 cache-off/on comparison

Measured 24 November 2026 UTC (23 November local time), **one trial per configuration**. Chat runs at 6 requests/s; agent runs at 6 session starts/s. All 1,000 chat requests and all 200 agent sessions / 1,002 requests are replayed in each configuration. Arrival schedules are the frozen 1.0 schedules divided by six: last initial arrival 166.667 s for chat and 33.333 s for agent, followed by response drain.

The original prefix-caching server and measurement helpers are reused. Excluding the supplementary scheduling metadata, the protocol matches the original grid exactly, including model/tokenizer revisions, vLLM/httpx versions, driver, code hashes, warm-up and the fixed 26,112-token KV budget. A fresh server is used for each configuration, with cache-off followed by cache-on for each workload.

| Workload | Cache | p99 TTFT (s) | p99 TPOT (ms) | Output tokens/s | Prefix hit rate | KV preemptions | Meets both targets |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| Chat | Off | 53.826 | 306.7 | 656.86 | — | 531 | No |
| Chat | On | 21.572 | 219.3 | 729.02 | 32.64% | 357 | No |
| Agent | Off | 30.327 | 457.4 | 97.49 | — | 4 | No |
| Agent | On | 23.596 | 441.8 | 118.36 | 21.69% | 6 | No |

All **4,004 requests completed with zero request or metrics errors**. Validation checked exact output lengths, unique request IDs, frozen arrival scaling, sequential agent dependencies, recomputed summaries and every server startup KV allocation.

At the same offered rate, cache-on reduced chat p99 TTFT by **59.9%** and p99 TPOT by **28.5%**, while output throughput increased **11.0%**. For agents, p99 TTFT fell **22.2%**, p99 TPOT fell **3.4%**, and output throughput increased **21.4%**. These are descriptive single-trial comparisons; no repeat-based uncertainty is estimated for rate 6.

**All four configurations fail both latency targets at this load.** These results show the latency/throughput trade-off under overload, not SLO-passing capacity or cost-at-capacity savings. They remain separate from the three-repeat grid averages above.

Raw archive and audit: `prefixcaching/results/rate6-20261123/results.tar.gz`, `verified-summary.json`, `verified-summary.csv`, `validate_trials.py` and `run_rate6.py` (Git-ignored).

### Supplementary agent cache-off test at 0.25 sessions/s

Measured 22–23 November 2026 UTC, **one trial**. This is separate from the three-repeat grid above; it is not pooled into that grid's means or standard deviations. The original prefix-caching `server_command`, `server` and `measure` helpers were reused, with the same model, software, context, warm-up and **3,422,552,064-byte KV budget**. The entire frozen 1.0-session/s schedule was divided by 0.25, preserving the arrival gaps across all 200 sessions / 1,002 requests. Last initial arrival: 800 s; measured duration: 806.9 s.

| Measurement | Cache off, 0.25 sessions/s | Target / status |
| --- | ---: | --- |
| p99 TTFT | 0.889 s | ≤2 s — passes |
| p99 TPOT | 119.4 ms | ≤100 ms — fails |
| Output tokens/s | 28.61 | Measured over the full replay and drain |
| $/million output tokens | 6.893 | Team $0.71/hour normalization; not SLO-passing capacity cost |
| Completed requests | 1,002 / 1,002 | Zero request or metrics errors |
| KV preemptions | 0 | None observed |
| Sampled peak KV use | 26.6% | Fixed shared budget |

**Verdict: fails the joint SLO because of TPOT.** A slow offered session rate does not by itself establish a passing tail latency. No other supplementary rates or cache-on trials were launched. Validation checked every recorded output length and all 802 dependent-step transitions against the rescaled frozen schedule, and recomputed the saved summary. With only one trial, no between-run uncertainty is estimated for this point.

Artifacts: `prefixcaching/results/agent-off-r025-20261122/results.tar.gz`, `verified-summary.json`, `validate_trial.py` and `run_agent_off.py` (Git-ignored). The VM was stopped after retrieval and removed, retaining the benchmark disk.

### Validation and limits

All 60 trials have matching protocol identities, the exact shared KV budget, complete request counts, no request/metrics errors, and summaries recomputed from saved request timings. Repeats 0 and 2 run off→on; repeat 1 runs on→off. The frozen data is **Llama-recorded and Llama-replayed**, not the Qwen recording proposed in the older abstract. Each replayed step uses the recorded history rather than newly generated replay answers.

Arrival windows span 125–2,000 s for chat and 25–400 s for agent, followed by response drain. Capacity here is empirical finite-trace grid capacity, not a confidence-bounded sustainable maximum. Roughly 1,000 requests leave only about ten observations in the top 1%; agent steps are dependent within 200 sessions. Three repeats provide descriptive variation, not a robust estimate of tail uncertainty. Borderline thresholds remain provisional.

The detailed token-length, shared-prefix, replay-dependency, and methodology audit is in [VALIDATION.md](VALIDATION.md). Its per-rate cache-hit and duration examples retain repeat 0 for traceability; the final validation checks all three repeats and is saved separately below. The Hugging Face 200-request baseline has not been verified and is not included in this comparison.

### Provenance and pending work

| Artifact / task | Location / status |
| --- | --- |
| Protocol ID, all three verified repeats | `2685c5b716d2004fd3eb604960cf375aabaf6a855de1290286490edfa454b69a` |
| Frozen bundle ID | `0f0d868b26c7c5a1c5aebc73dcf68bb5ba78fbcdd3af8fb01fde3b40e82a43da` |
| Local backup, all three repeats | `prefixcaching/results/final-three-repeats-20261122/all-repeats.tar.gz` |
| Final three-repeat machine-readable report | `prefixcaching/results/final-three-repeats-20261122/verified-report-three-repeats.json` |
| Full replay/protocol audit and CSV | `prefixcaching/results/final-three-repeats-20261122/validation.json`, `trial-summary.csv`, `validate_results.py` |
| Latest benchmark snapshot | `optlm-prefix-repeats-20261120`, READY, project `coms-4995-514220` |
| Repeat 2 | Recovered and verified; all 20 trials complete with no request or metrics errors. Included in current aggregates. |
| Final three-repeat mean / SD | Complete |
| Agent cache-off below the original grid | 0.25 sessions/s tested once: fails TPOT at 119.4 ms. Passing capacity below 0.25 remains unmeasured. |
| Combined optimization / Hugging Face comparisons | Not included |

Raw results are Git-ignored. No additional inference trials were launched to prepare this write-up.

---

## Earlier 2 GiB pilot write-up — preserved

The original 16 November pilot write-up is retained below. Its $10/hour assumption, 2 GiB budget, and pending-work entries describe that earlier experiment; the shared-budget results above supersede those status entries.

### Pilot setup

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

### Measured results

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

### Limits and next measurements

| Item | Status |
| --- | --- |
| Shared budget for upcoming runs | 26,112 tokens = 3,422,552,064 bytes (3.1875 GiB); startup verification and new pilots pending |
| Full rate grid and repeats | Pending; rates 0.5, 1, 2, 4, 8 across three repeats |
| Cost at SLO-passing capacity | Pending full sweeps; the table reports costs at the pilot rate |
| Price normalization | Pilot costs assume $10/hour; the abstract uses $0.71/hour for the L4 |
| Hardware memory interpretation | Results apply to the selected 2 GiB KV budget |
| Combined optimization comparisons | Pending integration with the other workstreams |

### Provenance

| Artifact | Identifier |
| --- | --- |
| Shared bundle | `0f0d868b26c7c5a1c5aebc73dcf68bb5ba78fbcdd3af8fb01fde3b40e82a43da` |
| Chat run | `pilot-chat-r1-repeat0-20261116-022835` |
| Agent run | `pilot-agent-r1-repeat0-20261116-030847` |
| Benchmark script SHA-256 | `27e66f340e822735399e45640d1a1d520177a2d6121a303e7a8ed549e081402e` |

Raw pilot files are backed up locally under
`prefixcaching/results/pilot-review-20261116/` and are excluded from Git.
