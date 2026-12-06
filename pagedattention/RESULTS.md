# Results

## Run r7: rerun after the proposal feedback (Nov 24, 2026)

**What changed from r5/r6**, to answer the grader's points:
- **Prefix caching is on for every config,** as agreed in the Nov 23 team meeting.
- **3 repeats per rate on different traffic.** Repeat k replays units k·n to (k+1)·n of the bundle, wrapping around, on the matching stretch of the frozen BurstGPT schedule. So the repeats see different requests and different bursts, not the same window three times.
- **Pooled decision with uncertainty.** At each rate, p99 TTFT and p99 TPOT are computed over all requests from the three repeats (120 to 2,880 requests per rate). Each comes with a 95% percentile-bootstrap interval (1,000 resamples). The run also records p95 and how many single repeats passed on their own.
- **Two capacity numbers.** Capacity is the highest rate whose pooled p99s meet the SLO (p99 TTFT ≤ 2 s, p99 TPOT ≤ 100 ms, no errors). Conservative capacity also requires the upper end of both bootstrap intervals to meet the SLO.
- **Overload handling.** A trial is cut off 120 s after its last scheduled arrival. Unfinished requests count as errors, so the trial fails. A config stops after two consecutive failing rates, except paged chat, which ran the full team grid (0.5, 1, 2, 4, 6, 8 req/s). Agent and static chat start lower (0.0625 to 0.25), because they already fail below the team grid.
- **Trial size.** Each trial covers at least 120 s of arrivals: chat 100 requests minimum (static: 40), agent 30 sessions minimum.
- **Same inputs everywhere:** Llama 3.1 8B BF16, vLLM 0.31.0, one L4, max length 8192, and a fixed KV budget of 26,112 tokens (so the static cap is 3).

Raw files: `gs://coms4995-optlm-runs/runs/r7c/results/` (chat, trace statistics) and `gs://coms4995-optlm-runs/runs/r7a/results/` (agent). Summaries: `summaries/r7c_summary.txt`, `summaries/r7a_summary.txt`.

### Headline (r7)

| Workload | Config | Capacity (pooled p99) | Conservative | Out tok/s at capacity | $ / M output tokens | $ / 1k requests or sessions |
|---|---|---|---|---|---|---|
| Chat | Paged | **2 req/s** | 2 | 302 | **$0.65** | **$0.11** |
| Chat | Static (3 slots) | 0.0625 req/s | 0.0625 | 9.9 | $19.83 | $3.27 |
| Chat | **Paged advantage** | **32x** | | | **30x cheaper** | |
| Agent | Paged | **0.5 sessions/s** | 0.5 | 59.4 | **$3.32** | **$0.39** |
| Agent | Static (3 slots) | 0.1875 sessions/s | 0.1875 | 24.6 | $8.01 | $0.89 |
| Agent | **Paged advantage** | **2.7x** | | | **2.4x cheaper** | |

Paged chat capacity lies between 2 and 4 req/s. At 4 req/s, two of three repeats passed on their own, but the pooled p99 TPOT is 102 ms (95% CI 99 to 108 ms), just over the SLO. r5's single trial at 4 req/s measured 97 ms and passed. That is exactly the kind of noise the grader flagged, so r7's number is the one to report. The grid has no rate between 2 and 4.

### Chat (r7c)

Paged:

| Rate (req/s) | Realized | Requests | Meets SLO (pooled) | Repeats passing | p99 TTFT (s) [95% CI] | p99 TPOT (ms) [95% CI] | p95 TPOT (ms) | Peak running | Peak KV use | Preemptions per trial | Prefix hit rate |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.5 | 0.45 | 300 | yes | 3/3 | 0.38 [0.32, 0.41] | 65 [64, 69] | 63 | 11 | 11% | 0 | 0.36 |
| 1 | 0.89 | 360 | yes | 3/3 | 0.41 [0.34, 0.45] | 70 [69, 73] | 68 | 19 | 18% | 0 | 0.35 |
| 2 | 1.80 | 720 | yes | 3/3 | 0.45 [0.39, 0.60] | 78 [77, 83] | 75 | 31 | 33% | 0 | 0.33 |
| 4 | 3.87 | 1,440 | no (TPOT) | 2/3 | 0.46 [0.45, 0.50] | 102 [99, 108] | 96 | 67 | 69% | 0 | 0.33 |
| 6 | 6.02 | 2,160 | no | 0/3 | 31.1 [30.8, 31.2] | 351 [294, 447] | 177 | 129 | 100% | 330 | 0.33 |
| 8 | 7.91 | 2,880 | no | 0/3 | 57.8 [57.6, 58.2] | 364 [317, 417] | 195 | 124 | 100% | 756 | 0.33 |

Static, 3 slots:

| Rate (req/s) | Realized | Requests | Meets SLO (pooled) | Repeats passing | p99 TTFT (s) [95% CI] | p99 TPOT (ms) [95% CI] | Peak KV use |
|---|---|---|---|---|---|---|---|
| 0.0625 | 0.06 | 120 | yes | 3/3 | 0.47 [0.23, 0.94] | 63 [61, 71] | 4% |
| 0.125 | 0.12 | 120 | no (TTFT) | 1/3 | 11.3 [3.5, 13.5] | 62 [61, 71] | 4% |
| 0.25 | 0.24 | 120 | no (TTFT) | 0/3 | 29.9 [18.9, 34.7] | 63 [62, 72] | 4% |

Static stopped after two failing rates; 0.5 to 8 req/s were not run. Its TTFT already exceeds the SLO several times over at 0.125 and 0.25, and it can only get worse at higher load. The r5 trial at 0.5 req/s had a p99 TTFT of 61 s.

### Agent (r7a)

Rates are sessions per second; each session averages 5 steps, so "Requests" counts steps.

Paged:

| Rate | Realized | Requests | Meets SLO (pooled) | Repeats passing | p99 TTFT (s) [95% CI] | p99 TPOT (ms) [95% CI] | p95 TPOT (ms) | Peak running | Peak KV use | Prefix hit rate |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.0625 | 0.07 | 435 | yes | 3/3 | 0.30 [0.27, 0.37] | 68 [67, 69] | 66 | 3 | 13% | 0.72 |
| 0.125 | 0.15 | 435 | yes | 3/3 | 0.28 [0.27, 0.29] | 68 [67, 70] | 66 | 4 | 13% | 0.72 |
| 0.1875 | 0.22 | 435 | yes | 3/3 | 0.30 [0.28, 0.31] | 70 [69, 71] | 67 | 4 | 18% | 0.72 |
| 0.25 | 0.30 | 435 | yes | 3/3 | 0.30 [0.29, 0.33] | 73 [71, 77] | 69 | 5 | 19% | 0.72 |
| 0.5 | 0.51 | 910 | yes | 3/3 | 0.38 [0.36, 0.40] | 80 [78, 81] | 76 | 9 | 28% | 0.73 |
| 1 | 1.01 | 1,811 | no (TPOT) | 0/3 | 0.48 [0.46, 0.49] | 108 [104, 110] | 97 | 18 | 53% | 0.73 |
| 2 | 2.02 | 3,006 | no (both) | 0/3 | 9.87 [9.75, 9.97] | 376 [371, 380] | 354 | 60 | 100% | **0.37** |

Static, 3 slots:

| Rate | Realized | Requests | Meets SLO (pooled) | Repeats passing | p99 TTFT (s) [95% CI] | p99 TPOT (ms) [95% CI] | Peak running | Peak KV use |
|---|---|---|---|---|---|---|---|---|
| 0.0625 | 0.07 | 435 | yes | 3/3 | 0.29 [0.26, 0.37] | 68 [67, 69] | 3 | 11% |
| 0.125 | 0.15 | 435 | yes | 3/3 | 0.88 [0.31, 1.19] | 67 [67, 69] | 3 | 11% |
| 0.1875 | 0.22 | 435 | yes | 3/3 | 1.25 [0.96, 1.41] | 68 [67, 69] | 3 | 13% |
| 0.25 | 0.30 | 435 | no (TTFT) | 1/3 | 2.47 [1.56, 2.85] | 69 [68, 70] | 3 | 13% |
| 0.5 | 0.51 | 910 | no (TTFT) | 0/3 | 11.8 [11.6, 12.1] | 70 [70, 71] | 3 | 17% |

### What r7 shows

- **Chat: paged is worth about 32x capacity and 30x lower $/M output tokens** (2 vs 0.0625 req/s; $0.65 vs $19.83). Static fails on TTFT with KV use at 4%: three reservation-sized slots fill up while most of the memory sits empty. Paged runs up to 67 requests at once and then hits the memory wall between 4 and 6 req/s, where the KV cache is full and vLLM preempts (330 to 756 preemptions per trial).
- **Agent: with prefix caching on, paged now has a real advantage: 2.7x capacity and 2.4x lower $/M** (0.5 vs 0.1875 sessions/s). In r6, without prefix caching, both configs topped out at about 0.19 sessions/s because TPOT was the limit. Prefix caching skips about 72% of agent prefill tokens, which lowers TPOT at a given load (p99 about 68 ms vs about 90 ms at 0.125 sessions/s in r6). That lifts paged until it can use its extra concurrency, while static stays capped by queueing behind its 3 slots. So the optimizations interact: PagedAttention's benefit for agent traffic only shows up once prefix caching removes the prefill bottleneck. This is a concrete reason for the combined ablation.
- **H2, the prefix-cache collapse, shows up under memory pressure, not under concurrency alone.** The hit rate holds at 0.72 to 0.73 from 0.0625 to 1 session/s (and from 1 to 16 concurrent sessions in r5). At 2 sessions/s the KV cache fills (100%), cached prefixes get evicted to make room for running requests, and the hit rate halves to 0.37. By then the server is already far past the latency SLO (p99 TTFT about 10 s), so the collapse is a symptom of overload rather than something that sets capacity on this GPU.
- **The stricter method changed the chat number.** One short trial per rate (r5) put paged chat capacity at 4 req/s. Three pooled repeats put it at 2, because the pooled p99 TPOT at 4 req/s is 102 ms (CI 99 to 108). Agent capacities were unaffected by pooling: every passing rate passed in all three repeats.


### Is the agent replay interpretable? (trace statistics, Llama 3.1 tokenizer)

| | Chat (1,000 requests) | Agent (200 sessions, 1,002 steps) |
|---|---|---|
| Prompt tokens, p50 / p90 / p99 / max | 62 / 255 / 551 / 828 | 588 / 1,274 / 1,800 / 2,008 |
| Output tokens, p50 / p90 / p99 / max | 105 / 414 / 733 / 1,246 | 18 / 29 / 104 / 147 |
| Steps per session, p50 / max | | 5 / 8 |
| Tool delay between steps | | median under 0.5 s, max 0.69 s |

- **Sequential dependency is preserved.** Every later step's prompt starts with the entire previous step's prompt (100% of later steps). The replay keeps the recorded context growth, waits for each response, and sleeps for the recorded tool delay before the next step.
- **Prefix reuse is realistic and fully captured.** A later step shares a median 68% of its tokens with the previous step (p10 36%, p90 84%). First steps share a system prompt of about 114 tokens across sessions. With 16-token blocks and an unlimited cache, at most 70% of agent prompt tokens could hit. vLLM measured 73% in r5's agent-concurrency run, so the cache captures essentially all the available reuse (the small excess comes from sharing beyond the first-step prefix, which the bound does not count).
- **Limitation:** the bundle's assistant turns were generated by the recording agent, not by Llama. The replay feeds those recorded turns back verbatim and forces Llama's output length to the recorded length (`min_tokens` = `max_tokens`, `ignore_eos`). So the *load* (prompt lengths, reuse, output lengths, timing) is the recorded agent's, while the compute is Llama's. That is what a serving benchmark needs, but it does not test whether Llama would have produced the same trajectory.

### What the static baseline does and does not isolate

"Static" is vLLM with `--max-num-seqs` capped at KV tokens ÷ 8192 = 3, with the same kernels, scheduler, prefix caching and memory pool as paged. It isolates one consequence of reservation-based allocation: **admission is capped at the number of full-length reservations that fit.** It does not reproduce:
- **The memory waste itself.** The pool stays paged, so the 3 running requests only use the KV they need (peak KV use 4%). A real reservation server would hold 3 × 8,192 tokens regardless. Throughput at a given concurrency is the same, so this matters for the explanation, not for the capacity numbers.
- **Fragmentation inside reserved regions, or a different attention kernel.** PagedAttention's kernel is reported as 20 to 26% slower than a contiguous one (vLLM paper). Our static config keeps the paged kernel, so it slightly overstates static's per-token cost. This works against paged, so the measured advantage is conservative on that axis.
- **Scheduling effects.** Capping concurrency also changes batching: at 3 slots, decode batches are small and TPOT is low (about 62 ms), while requests wait in the queue. That queueing is the mechanism by which reservation hurts, so we report it as part of the effect rather than as a confound. We do not claim the cap isolates memory allocation alone.

The incoming workload is identical across configs: same requests, same frozen arrival times, same repeats, same fixed KV budget.

### Memory headroom (measured, not assumed)

On the L4 at `--gpu-memory-utilization 0.90` with Llama 3.1 8B BF16 alone, vLLM gets 26,112 tokens of KV cache (3.19 GiB at 128 KiB/token). The estimate varies between launches (26k to 36k tokens), so the static cap is fixed from one measurement. The 1B draft model for speculative decoding is not loaded in these runs. Its memory pilot (target plus draft, both BF16) belongs with the speculative-decoding experiments; if it forces FP8, that should be reported as a separate experiment.

## Runs r5 + r6: Llama 3.1 8B on the shared traffic bundle (Nov 16, 2026)

Superseded by r7 for the capacity numbers: r5/r6 used one short trial per rate with prefix caching off. Kept for the KV budget, agent concurrency and block-size results, which r7 did not rerun.

**Setup:**
- Hardware: GCP g2-standard-8, one L4 (24 GB). r5 ran in europe-west4-a, r6 in us-east4-c, both standard (non-spot) VMs.
- Server: vLLM 0.31.0, `unsloth/Llama-3.1-8B-Instruct` (same weights and tokenizer as meta-llama), BF16, max length 8192, `--gpu-memory-utilization 0.90`.
- Data: Raghav's shared bundle `traffic/data/shared-v1`:
  - 1000 LMSYS chat requests;
  - 200 agent sessions (1002 steps, closed loop with tool delays);
  - frozen bursty BurstGPT arrival schedules.
- Trials replay the first n units of the bundle on its schedule, each covering at least about 2 minutes of arrivals.
- SLO: p99 TTFT ≤ 2 s and p99 TPOT ≤ 100 ms.
- Cost: L4 on-demand at $0.71/hr. $/M output tokens uses the throughput offered at capacity.
- Prefix caching is off for paged-vs-static and block-size, and on for agent-concurrency.

Static reservation is emulated by capping `--max-num-seqs` at KV tokens ÷ 8192. The KV budget was measured once and fixed for every config, so the cap doesn't drift between launches.

Rate grids:
- r5 searched 0.5, 1, 2, 4, 8 per second.
- r6 searched 0.0625, 0.125, 0.25, 0.5 per second, for the configs that already failed at 0.5 in r5.
- Both add one bisection step.

Raw files: `gs://coms4995-optlm-runs/runs/r5/results/` and `gs://coms4995-optlm-runs/runs/r6/results/`.

### KV budget

| | Value |
|---|---|
| KV cache vLLM gets on the L4 | **26,112 tokens = 3.19 GiB** (128 KiB/token: 32 layers × 8 KV heads × 128 dims × 2 × BF16) |
| Requests a full-8192-reservation server fits | **3** |

That is about 2.8x fewer tokens than Qwen2.5-7B on the same GPU, mainly because Llama 3.1 8B stores 128 KiB of KV per token where Qwen2.5-7B stores 56 KiB (8 KV heads vs 4, and 32 layers vs 28).

### Headline

| Workload | Config | Capacity | Out tok/s at capacity | $ / M output tokens | $ / 1k requests (chat) or sessions (agent) |
|---|---|---|---|---|---|
| Chat | Paged | **4 req/s** | 590 | **$0.33** | **$0.06** |
| Chat | Static (3 slots) | 0.0625 req/s | 7.2 | $27.22 | $3.84 |
| Chat | **Paged advantage** | **64x** | | **82x cheaper** | |
| Agent | Paged | 0.1875 sessions/s | 19.8 | $9.94 | $1.18 |
| Agent | Static (3 slots) | 0.1875 sessions/s | 19.8 | $9.94 | $1.18 |
| Agent | **Paged advantage** | **none at the SLO** | | | |

### Chat trials

Paged (r5):

| Rate (req/s) | Realized | Meets SLO | p99 TTFT (s) | p99 TPOT (ms) | Peak running | Peak KV use | Preemptions |
|---|---|---|---|---|---|---|---|
| 0.5 | 0.46 | yes | 0.44 | 68 | 9 | 8% | 0 |
| 1 | 0.93 | yes | 0.32 | 71 | 23 | 20% | 0 |
| 2 | 1.76 | yes | 0.40 | 79 | 35 | 25% | 0 |
| 4 | 3.43 | yes | 0.45 | 97 | 61 | 57% | 0 |
| 6 | 5.35 | no (both) | 8.27 | 209 | 119 | 100% | 101 |
| 8 | 7.85 | no (both) | 66.9 | 371 | 130 | 100% | 541 |

Static, 3 slots (r5 at 0.5; r6 below that; r6 trials are 30 requests, so p99 ≈ max):

| Rate (req/s) | Realized | Meets SLO | p99 TTFT (s) | p99 TPOT (ms) | Peak running | Peak KV use |
|---|---|---|---|---|---|---|
| 0.0625 | 0.05 | yes | 0.46 | 68 | 3 | 2% |
| 0.094 | 0.08 | no (TTFT) | 3.46 | 68 | 3 | 3% |
| 0.125 | 0.10 | no (TTFT) | 4.35 | 68 | 3 | 3% |
| 0.5 | 0.46 | no (TTFT) | 60.9 | 68 | 3 | 5% |

### Agent trials

Paged (r6; r5 at 0.5 failed TPOT with p99 167 ms):

| Rate (sessions/s) | Realized | Meets SLO | p99 TTFT (s) | p99 TPOT (ms) | Peak running | Peak KV use |
|---|---|---|---|---|---|---|
| 0.0625 | 0.06 | yes | 0.80 | 88 | 3 | 16% |
| 0.125 | 0.11 | yes | 0.83 | 90 | 4 | 16% |
| 0.1875 | 0.17 | yes | 0.92 | 97 | 4 | 24% |
| 0.25 | 0.22 | no (TPOT) | 1.08 | 104 | 7 | 25% |
| 0.5 (r5) | 0.50 | no (TPOT) | 1.47 | 167 | 13 | 29% |

Static, 3 slots (r6; r5 at 0.5 failed TTFT with p99 18.9 s):

| Rate (sessions/s) | Realized | Meets SLO | p99 TTFT (s) | p99 TPOT (ms) | Peak running | Peak KV use |
|---|---|---|---|---|---|---|
| 0.0625 | 0.06 | yes | 0.80 | 88 | 3 | 14% |
| 0.125 | 0.11 | yes | 0.86 | 89 | 3 | 14% |
| 0.1875 | 0.17 | yes | 1.65 | 100 | 3 | 15% |
| 0.25 | 0.22 | no (both) | 2.85 | 106 | 3 | 15% |

### Agent concurrency with prefix caching on (r5, 40 sessions closed loop)

| Concurrent sessions | Prefix hit rate | Preemptions | Out tok/s | p99 TTFT (s) | p99 TPOT (ms) |
|---|---|---|---|---|---|
| 1 | 0.729 | 0 | 14.0 | 0.15 | 60 |
| 2 | 0.729 | 0 | 25.0 | 0.26 | 67 |
| 4 | 0.728 | 0 | 44.9 | 0.32 | 74 |
| 8 | 0.728 | 0 | 72.3 | 0.42 | 89 |
| 16 | 0.729 | 0 | 104.7 | 0.75 | 122 |

### Block size (agent, paged, prefix caching off)

r6 used rates 0.0625 to 0.5 sessions/s. At 0.5 in r5, both block sizes failed TPOT (p99 182 ms and 173 ms).

| Block size | Capacity (sessions/s) | p99 TPOT at 0.1875 (ms) | p99 TPOT at 0.25 (ms) | Peak KV use at 0.25 |
|---|---|---|---|---|
| 16 | 0.1875 | 98 | 105 | 20% |
| 32 | 0.1875 | 98 | 104 | 25% |

No difference. With KV use under 30%, the internal fragmentation that a larger block adds (on average half a block per sequence) doesn't matter, and the attention kernel runs equally fast at both sizes. Block size 8 wasn't in this sweep.

### What it shows

- **Chat: paged is worth about 64x capacity and 82x lower $/M output tokens on this GPU.** Llama 3.1 8B's KV cache is large (128 KiB/token), so reserving 8k tokens per request leaves room for only 3 requests. Paged vLLM ran up to 61 requests at once and stayed inside the SLO up to 4 req/s. Static fails at less than 0.1 req/s, with peak KV use at 3%: the memory is reserved but empty.
- **Paged chat hits a memory wall at about 5 req/s.** At 6 req/s the KV cache is 100% full and vLLM preempts and recomputes (101 preemptions). TTFT jumps to 8 s and TPOT doubles. So on an L4 with this model, chat capacity is set by KV memory.
- **Agent: paged gives no capacity gain at this SLO.** Both configs top out at about 0.19 sessions/s. The limit is TPOT, not memory. Agent prompts are only moderately long (median about 600 tokens, at most about 2,000; see the r7 trace statistics), but each step generates very few tokens (median 18), so the GPU spends most of its time on prefills that interrupt other requests' decoding. That pushes p99 TPOT past 100 ms with only 4–7 sequences running. (An earlier version of this file blamed contexts of up to 8k tokens; the r7 trace statistics show that was wrong.) KV use never went above 30%. Static fails on TTFT first, because sessions queue behind its 3 slots, but only one step later than paged.
- **H2 is not supported in this range.** The prefix-cache hit rate stays at 0.73 from 1 to 16 concurrent sessions, with zero preemptions. At 16 concurrent sessions the KV cache still holds every session's prefix. The collapse we hypothesized would need more concurrency than the TPOT SLO allows on an L4 (TPOT already reaches 122 ms at 16).

### Caveats

1. Static is emulated by capping `--max-num-seqs`, with kernels unchanged. A real reservation server would also waste the reserved memory, which this emulation captures only through the concurrency cap.
2. Trials replay the start of the bundle, about 30–150 requests or steps each. p99 rests on few samples, especially in the r6 static chat trials (30 requests each).
3. The TPOT SLO of 100 ms decides the agent result. Under a looser TPOT target (for example 150 ms), paged agent capacity would rise and static would still be capped by TTFT queueing. That is worth a sentence in the report.
4. vLLM's own KV estimate varies between launches (26–36k tokens). Every config used the same fixed 26,112 tokens for the static cap.

### Cost of these runs

- r5: about 1 hour on a standard L4 (~$0.85).
- r6: about 2 hours 10 minutes (~$1.55).
- Network: Cloud NAT and egress for model downloads, a few cents.


## Earlier pilot: run r3 (Nov 9, Qwen2.5-7B, synthetic chat)

**Setup:** GCP g2-standard-8 (1x L4, 24 GB), us-west4-c. vLLM 0.31.0, Qwen2.5-7B-Instruct, BF16, max length 8192, `--gpu-memory-utilization 0.90`, prefix caching off. Synthetic chat data (`make_synthetic.py --chat 300`), 50 requests per trial, Poisson arrivals. SLO: p99 TTFT ≤ 2 s and p99 TPOT ≤ 100 ms. Cost uses L4 on-demand at $0.71/hr.

Raw files: `gs://coms4995-optlm-runs/runs/r3/results/` (`kv-budget.jsonl`, `paged-vs-static.jsonl`, vLLM logs).

#### Headline

| Config | Capacity (req/s) | $ / M output tokens | $ / 1k requests |
|---|---|---|---|
| Paged (normal vLLM) | **6.0** | **$0.93** | **$0.28** |
| Static-emulated (max 10 concurrent) | 0.5 | $2.33 | $0.64 |
| Paged advantage | **12x** | 2.5x cheaper | 2.3x cheaper |

#### Trials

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

#### What it shows

- Reserving a full 8k-token KV region per request caps the static server at about 10 concurrent requests. Beyond about 0.5 req/s, requests queue and TTFT explodes, even though less than 8% of the KV cache is in use.
- Paged vLLM runs up to about 46 requests at once on the same memory and stays inside the SLO up to 6 req/s. At 8 req/s it fails on TPOT, which means the bottleneck has moved from memory to compute.

#### Caveats (fix before reporting)

1. **Trials are short (50 requests).** p99 is close to the max, and tokens/s includes ramp-up and drain, so the $/M numbers are pessimistic for both configs and the paged advantage in $/M is understated. Next run: `--n 300` and measure a steady-state window.
2. **KV budget varied across vLLM launches:** 72,464 / 86,896 / 81,088 tokens. That moved the static cap between 8 and 10. Next run: measure once and pass `--kv-tokens` so both configs use the same number.
3. **Synthetic prompts are short.** Peak KV use stayed under 16%, so this shows the cost of reservation, not of memory pressure. Rerun with Raghav's real traces and the agent workload.
4. Static is emulated by capping `--max-num-seqs` with kernels unchanged, as described in the abstract.

#### Cost of this run

About 30 minutes on a standard L4 VM in us-west4, roughly $0.50. Runs r1 (failed on a missing `python3-dev`) and r2 (spot VM preempted) added a few cents.
