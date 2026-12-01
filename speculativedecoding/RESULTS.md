# Speculative decoding results

## Runs sd-r2 and sd-r3: 1B draft and n-gram vs. off, team capacity rule (Nov 25–28, 2026)

sd-r2 compares the 1B draft with spec off; sd-r3 compares n-gram with the same spec-off trials
(copied from sd-r2; n-gram never passed a rate spec off had not already run, so no extra spec-off trials were needed).

**Setup.** Same as sd-r1 (below) except:

| Parameter | Value |
|---|---|
| Hardware | One NVIDIA L4 (g2-standard-8), driver 580.178.04, vLLM 0.31.0 on every host. sd-r2 rep 1 and the start of rep 2 ran on `sd-l4` (us-west4-a, standard VM); the rest of sd-r2 and all of sd-r3 ran on `sd-l4b` (us-east4-a, spot VM). Each host's `gpu.txt` / `server-environment.txt` is kept (`*.sd-l4.*` for the first). |
| KV cache | Off and n-gram: fixed **26,112 tokens** (shared budget). 1B draft: fixed **10,496 tokens** (it can't fit the shared budget; see draft-fit). |
| Speculation | `draft1b`: Llama 3.2 1B Instruct, 4 tokens. `ngram`: prompt lookup, 4 tokens, lookup 2–4. |
| Trials | Whole workload per trial (1,000 chat requests, 1,002 agent sessions); rates 0.5, 1, 2, 4, 6, 8 (req/s chat, sessions/s agent); **3 repeats**; each repeat goes up until a rate fails both configs; early stop once a p99 TTFT failure is certain |
| SLO | p99 TTFT ≤ 2 s and p99 TPOT ≤ 100 ms, no errors; capacity = highest rate passing every lower rate |
| TPOT | Reported two ways until the team picks one: **all** requests (the team's current definition, used for the run's verdicts) and requests with **≥ 8 output tokens** |
| Greedy-match | Output text and top-2 logprobs saved at 0.5 for every request |

Logs in Git (timing, token counts, metrics, vLLM logs; no prompt or output text): `speculativedecoding/logs/{sd-r2,sd-r3}/`,
exported with `speculativedecoding/export_sd_logs.sh` and checked by `scan_logs.py`.
Raw files with output text and logprobs (local, not in Git): `speculativedecoding/results/{sd-r2,sd-r3}/`. Regenerate the tables with
`python3 speculativedecoding/summarize.py speculativedecoding/results/<run>` and
`python3 speculativedecoding/analyze_tpot.py speculativedecoding/results/<run>`.

### Capacity and cost (per repeat; TPOT over all requests unless marked)

| Workload | Off | N-gram | 1B draft (all) | 1B draft (≥ 8 tok) |
|---|---|---|---|---|
| Chat (req/s) | **4, 4, 2*** | 2, 2, 2 | none (fails at 0.5) | 2, 2, 2 |
| Agent (sessions/s) | 0.5, 0.5, 0.5 | **1, 1, 1** | **1, 1, 1** | 1, 1, 1 |

\* Rep 1 failed 4 req/s by 1 ms (p99 TPOT 101 ms); reps 2–3 passed it at 99–100 ms. 4 req/s is at the edge of the SLO.

| $ at capacity (L4 $0.71/hr) | Off | N-gram | 1B draft |
|---|---|---|---|
| Chat, $/M output tokens | $0.39 ± 0.17 | $0.59 | — (≥ 8 tok: $0.59) |
| Chat, $/1k requests | $0.07 ± 0.03 | $0.10 | — (≥ 8 tok: $0.10) |
| Agent, $/M output tokens | $3.42 | **$1.71** | **$1.71** |
| Agent, $/1k sessions | $0.39 | **$0.20** | **$0.20** |

Only the 1B draft's chat result depends on the TPOT definition; every other verdict is the same under both.

### Chat: speculation is slower; the 1B draft fails only because of very short replies

Mean over repeats (n = 3; n = 2 at 6 req/s, which rep 1 did not reach).

| Rate (req/s) | p99 TPOT ms: off / n-gram / draft all / draft ≥ 8 tok | p50 TPOT ms: off / n-gram / draft | p99 TTFT s: off / n-gram / draft | Meets SLO per rep: off / n-gram / draft (all) |
|---|---|---|---|---|
| 0.5 | 65 / 75 / **113** / 59 | 63 / 63 / 35 | 0.40 / 0.33 / 0.52 | yes·yes·yes / yes·yes·yes / no·no·no |
| 1 | 72 / 78 / **116** / 60 | 64 / 67 / 36 | 0.41 / 0.37 / 0.56 | yes·yes·yes / yes·yes·yes / no·no·no |
| 2 | 79 / 90 / **122** / 71 | 72 / 74 / 40 | 0.41 / 0.39 / 0.62 | yes·yes·yes / yes·yes·yes / no·no·no |
| 4 | 100 / **147** / **158** / 95 | 80 / 90 / 51 | 0.46 / 0.45 / 1.14 | no·yes·yes / no·no·no / no·no·no |
| 6 | **121** / **194** / **110** / 99 | 92 / 114 / 52 | 0.77 / 1.26 / 0.60 | no·no / no·no / no·no |

Acceptance: n-gram 0.32 (2.3 tokens/step), 1B draft 0.60 (3.4 tokens/step). The draft's p99 TPOT is set by the 68 replies (of 1,000) with 2–3 output tokens: each spans one whole draft-and-verify step (~115 ms), while longer replies average ~35 ms per token. Without them its p99 is 59–71 ms up to 2 req/s, below spec off. At 4 req/s the draft's 10,496-token KV cache is 99% full (preemptions, errors), so it fails there under either definition.

### Agent: both kinds of speculation double capacity

Mean over repeats (n = 3).

| Rate (sessions/s) | p99 TPOT ms: off / n-gram / draft | p50 TPOT ms: off / n-gram / draft | p99 TTFT s: off / n-gram / draft | Meets SLO per rep: off / n-gram / draft |
|---|---|---|---|---|
| 0.5 | 79 / 62 / 55 | 67 / 28 / 33 | 0.37 / 0.27 / 0.53 | yes·yes·yes / yes·yes·yes / yes·yes·yes |
| 1 | **104** / 75 / 95 | 79 / 33 / 40 | 0.51 / 0.37 / 1.48 | no·no·no / yes·yes·yes / yes·yes·yes |
| 2 | **327** / **139** / **131** | 145 / 57 / 54 | 1.73 / 0.80 / 2.08 | no·no·no / no·no·no / no·no·no |

Acceptance: n-gram 0.60 (3.4 tokens/step), 1B draft 0.64–0.66 (3.6 tokens/step). Every agent reply has ≥ 8 tokens, so both TPOT definitions agree. At 1 session/s n-gram has more headroom than the draft (p99 TPOT 75 vs. 95 ms, p99 TTFT 0.37 vs. 1.48 s).

### Greedy-match at 0.5: speculation does not change outputs

| Comparison | Chat | Agent |
|---|---|---|
| Off rep 1 vs. off rep 2 (noise floor) | 1,000 / 1,000 identical | 1,002 / 1,002 identical |
| 1B draft vs. off | 1,000 / 1,000 identical | 1,002 / 1,002 identical |
| N-gram vs. off | 1,000 / 1,000 identical | 1,002 / 1,002 identical |

All outputs match token for token. This settles the unexplained chat divergence in the sd-r1 pilot (62% identical): it does not reproduce under these settings.

### What it shows

- **Agent: speculation pays.** Agent prompts repeat earlier text, so acceptance is high (0.60–0.66). Both n-gram and the 1B draft double capacity (0.5 → 1 session/s) and halve $/M output tokens ($3.42 → $1.71). N-gram gets there with no extra model and more latency headroom.
- **Chat: speculation costs.** N-gram's low acceptance (0.32) makes verification more work than it saves: p99 TPOT is 8–15% worse up to 2 req/s and capacity halves (4 → 2 req/s, $0.39 → $0.59 /M tokens). The 1B draft makes typical chat tokens much faster (median 35 vs. 63 ms) but fails the p99 rule at every rate because of 2–3-token replies; even counting only ≥ 8-token replies, its smaller KV cache caps it at 2 req/s.
- **H3 (speculation stops paying off sooner on agents because of memory competition): not supported.** It stops paying off sooner on chat. Memory competition is real for the draft (2.5x smaller KV cache, full at 4 req/s chat), but on agents the draft still matches n-gram's capacity.

### Caveats

1. sd-r3's two arms did not run back to back on one host (spec off came from sd-r2). Same GPU type, driver, vLLM version and KV budget.
2. sd-r2 ran on two hosts (rep 1 and the start of rep 2 on one, the rest on another).
3. Spec-off chat capacity at 4 req/s is within 1 ms of the TPOT limit (rep 1 fails, reps 2–3 pass).
4. The draft's chat verdict depends on the TPOT definition, which the team has not chosen yet.
5. Grid steps are coarse (no bisection): agent capacity is "≥ 1, < 2 sessions/s" for both speculation configs.

---

## Run sd-r1: n-gram vs. off, and draft-fit (Nov 17, 2026) — PILOT

> **Pilot run, not comparable with the team's capacity results.** sd-r1 predates the shared
> capacity rule: 1 repeat, ~60-request chat / ~30-session agent trials (p99 of 60 requests is
> close to the single slowest request), no midpoint steps, no bootstrap intervals, and agent
> rates stopped at 0.5 sessions/s.
>
> | Still valid | Pilot only (do not compare across workstreams) |
> |---|---|
> | Draft-fit: the 1B draft does not fit in the shared 26,112-token KV budget; 10,496 tokens with all remaining memory | Capacities (chat 4 vs. 2 req/s; agent ≥ 0.5 sessions/s) |
> | N-gram acceptance (~33% chat, ~56–59% agent) and tokens per step | $/M output tokens and $/1k requests |
> | Direction: n-gram slower on chat and faster on agent at every rate tested | The n-gram chat failure at 4 req/s (102 ms vs. the 100 ms target) |
> | Spec-off chat reproducing the PagedAttention r5 paged chat result | |
> | Greedy-match rates (sequential, unaffected by trial size); divergence still unexplained | |
>
> Run sd-r2 measures the 1B draft vs. spec off with the team checklist rule: rates 0.5–8 (incl. 6),
> 3 repeats, stop at the first rate failing both configs (see `vm/plan_sd_r2.sh`).

**Setup**

| Parameter | Value |
|---|---|
| Hardware | GCP g2-standard-8, one NVIDIA L4 (driver 580.178.04), europe-west4-b, standard (non-spot) VM, project `coms4995-jg5150` |
| Server | vLLM 0.31.0, `unsloth/Llama-3.1-8B-Instruct` (same weights/tokenizer as meta-llama), BF16, max length 8192, seed 0 |
| KV cache | Fixed at **26,112 tokens** (`--kv-cache-memory-bytes 3422552064`), same as PagedAttention r5/r6 and prefix caching; confirmed in every vLLM log ("GPU KV cache size: 26,112 tokens") |
| Other optimizations | Full vLLM setup: continuous batching, PagedAttention, **prefix caching on** (reset before each trial) |
| Speculation | `none`, or `ngram` (prompt lookup, 4 draft tokens, lookup 2–4) |
| Data | Shared bundle `traffic/data/shared-v1`, bundle_id `0f0d868b26c7c5a1c5aebc73dcf68bb5ba78fbcdd3af8fb01fde3b40e82a43da`; chat.jsonl `bf954920…`, agent.jsonl `64910f42…`, arrivals.json `2d349683…` (match the manifest) |
| Trials | Replay the first n units on the frozen BurstGPT schedule, ≥ 2 min of arrivals (chat n ≥ 60 requests, agent n ≥ 30 sessions); 1 repeat |
| Output length | Fixed per request (`max_tokens` = `min_tokens` = recorded length, `ignore_eos`), temperature 0 |
| TPOT | (last token − first token) / (generated tokens − 1), token count from the server's usage report (one streamed chunk can hold several tokens under speculation) |
| SLO | p99 TTFT ≤ 2 s and p99 TPOT ≤ 100 ms; capacity = highest rate passing before the first failure (no bisection) |
| Cost | L4 $0.71/hr; $/M output tokens uses the offered output rate at capacity |

Raw files (local, not in Git): `speculativedecoding/results/sd-r1/results/`. Every table below is regenerated by
`python3 speculativedecoding/summarize.py speculativedecoding/results/sd-r1/results` (percent changes computed there).
Metric definitions are in `experiments_sd.py` (TTFT/TPOT, acceptance, capacity) and Mikul's `client.py` / `experiments.py` (percentiles, SLO check, offered rate, cost).

### Draft-fit: the 1B draft model vs. the KV cache

| Setup | Starts? | KV cache | Full 8k requests at once |
|---|---|---|---|
| 8B alone (team setup) | yes | 26,112 tokens | 3 |
| 8B + Llama 3.2 1B draft, shared 3.19 GiB KV budget | **no: CUDA out of memory** during CUDA graph capture | (would be 20,880) | (2) |
| 8B + 1B draft, all remaining memory (`--gpu-memory-utilization 0.90`) | yes | **10,496 tokens** | 1 |

Weights alone take 17.32 GiB (8B 14.96 GiB + 1B 2.30 GiB). The draft adds its own KV per token (~32 KiB on top of the 8B's 128 KiB), so the same budget holds fewer tokens, and with the budget fixed there is no room left for CUDA graphs. With everything left over, the KV cache is **2.5x smaller** than without the draft. This is the memory competition H3 describes.

### Chat: n-gram is slower at every rate

| Rate (req/s) | Realized | p99 TPOT off → n-gram (ms) | p50 TPOT off → n-gram (ms) | p99 TTFT off → n-gram (s) | Meets SLO off / n-gram | Acceptance | Tokens/step | Peak running | Peak KV |
|---|---|---|---|---|---|---|---|---|---|
| 0.5 | 0.46 | 63 → 69 | 62 → 59 | 0.41 → 1.87* | yes / yes | 0.34 | 2.37 | 9 / 7 | 9% / 6% |
| 1 | 0.93 | 70 → 77 | 63 → 64 | 0.31 → 0.25 | yes / yes | 0.32 | 2.29 | 23 / 23 | 22% / 22% |
| 2 | 1.76 | 75 → 80 | 70 → 68 | 0.36 → 0.29 | yes / yes | 0.32 | 2.29 | 35 / 34 | 29% / 24% |
| 4 | 3.43 | 89 → **102** | 78 → 82 | 0.39 → 0.36 | yes / **no (TPOT)** | 0.33 | 2.30 | 53 / 53 | 60% / 53% |
| 6 | 5.35 | 124 → 176 | 92 → 113 | 1.32 → 3.28 | no / no | 0.33 | 2.33 | 96 / 103 | 100% / 100% |

\* First trial after the n-gram server started; likely warm-up, not load (TTFT is 0.25 s at the next rate).

| | Capacity | Out tok/s at capacity | $ / M output tokens | $ / 1k requests |
|---|---|---|---|---|
| Off | 4 req/s | 590 | **$0.33** | $0.06 |
| N-gram | 2 req/s | 307 | **$0.64** | $0.11 |

Spec-off chat reproduces PagedAttention r5 paged chat exactly (4 req/s, 590 tok/s, $0.33), a consistency check on the shared setup.

### Agent: n-gram is faster at every rate

| Rate (sessions/s) | Realized | p99 TPOT off → n-gram (ms) | p50 TPOT off → n-gram (ms) | p99 TTFT off → n-gram (s) | Meets SLO off / n-gram | Acceptance | Tokens/step | Peak running | Peak KV | Prefix hit rate |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.0625 | 0.06 | 68 → 55 | 61 → 26 | 0.27 → 1.08* | yes / yes | 0.56 | 3.24 | 3 / 3 | 16% / 16% | 0.73 |
| 0.125 | 0.11 | 68 → 55 | 62 → 26 | 0.28 → 0.20 | yes / yes | 0.56 | 3.23 | 4 / 3 | 16% / 14% | 0.73 |
| 0.25 | 0.22 | 70 → 55 | 63 → 26 | 0.30 → 0.25 | yes / yes | 0.57 | 3.28 | 4 / 4 | 22% / 16% | 0.73 |
| 0.5 | 0.50 | 81 → 59 | 67 → 27 | 0.40 → 0.27 | yes / yes | 0.59 | 3.35 | 9 / 6 | 28% / 22% | 0.72 |

\* First trial after the server started (warm-up).

Both configs pass at 0.5 sessions/s, the top of the grid, so **capacity is capped by the grid** (both show 0.5 sessions/s, $3.38/M output tokens, $0.40 per 1k sessions) and the agent crossover was not reached.

Spec-off agent passes at 0.5 sessions/s here, while PagedAttention r5 paged agent failed TPOT there (167 ms). The setups differ: prefix caching is on here (hit rate 0.72) and off in paged-vs-static, and the trial sizes differ.

### Greedy-match: n-gram vs. off at temperature 0

50 chat + 50 agent prompts, up to 128 output tokens, one request at a time.

| Comparison | Exactly identical | Mean shared prefix (fraction of output) |
|---|---|---|
| Off vs. off (same server, rerun): noise floor | 95% | 0.99 |
| N-gram vs. off, all | 76% | 0.89 |
| N-gram vs. off, chat | **62%** | 0.80 |
| N-gram vs. off, agent | 90% | 0.98 |

**Not yet a pass.** Chat diverges well above the 5% noise floor. Outputs share most of their prefix before diverging, which points to BF16 near-ties flipping under different batch shapes (speculation verifies several tokens per step), not changed answers, but this run did not record where outputs diverge or the log-prob gap there. **Resolved in sd-r2/sd-r3 (above): 100% identical, including the noise floor.**

### What it shows

- **Chat: n-gram costs more.** Only ~33% of guessed tokens are accepted (2.3 tokens per step), so verifying guesses adds more work than it saves. p99 TPOT rises at every rate (+5 to +13 ms, +7% to +14%, from 0.5 to 4 req/s; +52 ms, +42%, at 6 req/s), capacity halves (4 → 2 req/s) and $/M output tokens doubles ($0.33 → $0.64). The chat crossover is below 0.5 req/s: n-gram never helps chat in this range.
- **Agent: n-gram helps, more under load.** Agent prompts repeat earlier text (tool outputs, previous steps), so ~56–59% of guesses are accepted (3.2–3.4 tokens per step). Median TPOT drops 2.4x (61–67 → 26–27 ms) and p99 TPOT 18–26%, with the gap widening from 0.0625 to 0.5 sessions/s.
- **H3, n-gram part: opposite of the prediction.** Speculation stops paying off sooner on chat, not on agents. The memory competition H3 expects is real for the 1B draft (draft-fit), but n-gram needs no extra memory.

### Caveats

1. One repeat; p99 rests on 60–720 requests per trial.
2. Agent rates only reach 0.5 sessions/s, so agent capacity and crossover are unmeasured.
3. The first trial after each n-gram server start shows a TTFT spike (warm-up).
4. Greedy-match divergence is not yet explained (see above).
5. Goodput and per-request data were not recorded in this run.
6. The draft model was only checked for fit, not swept.
