# Speculative decoding results

## Four-factor ablation: CPKS 1100, 1101, 1110, 1111 (Dec 2–3, 2026)

This workstream's share of the team ablation (`ablations/README.md`): continuous batching (C) and the PagedAttention
proxy (P) are **on** in all four configs, so this share measures **prefix caching (K)** and **n-gram speculation (S)**
and their interaction. C and P effects come from the other three shares.

**Setup.** The team's runner (`python -m ablations.run --person joshita`), unchanged, at commit `b95fedd`.

| Parameter | Value |
|---|---|
| Hardware | One NVIDIA L4 (g2-standard-8, standard VM `sd-abl`, asia-northeast3-a), driver 580.178.04, vLLM 0.31.0. All 120 trials on this one host. |
| Configs | 1100 (K off, S off), 1101 (S on), 1110 (K on), 1111 (K and S on). S = 4-token n-gram, prompt lookup 2–4. |
| Trials | Whole workload per trial (1,000 chat requests, 1,002 agent sessions); rates 0.5, 1, 2, 4, 8 (req/s chat, sessions/s agent); **3 repeats**; every rate runs (no early stop) |
| SLO | p99 TTFT ≤ 2 s and p99 TPOT ≤ 100 ms, no errors; capacity = highest passing tested rate (no config passed a rate above one it failed, so this equals the sd-r2 rule here) |
| TPOT | Both definitions computed; they **never disagree** in this ablation (n-gram has no draft step to make short replies slow) |
| Price | $0.71/hr (the runner's fixed L4 price) |

Validity: 120/120 trials, 0 failures, 0 gate upstream retries, p99 dispatch lateness ≤ 15 ms in every trial, and no
vLLM preemptions at any passing rate. Six trials cut off by the VM's 4-hour stop were rerun from the start (`attempt-002`).
All results in Git (no prompt or output text; scanned by `scan_logs.py`): `speculativedecoding/logs/ablation/`, with
every trial (`full/`, `pilot/`), the team report (`report/summary.md`, `trials.csv`, `comparisons.csv`) and the
two-definition TPOT table (`report/tpot_two_definitions.md`), exported by `speculativedecoding/export_ablation_logs.sh`.
Regenerate the tables with `python3 -m ablations.report speculativedecoding/logs/ablation/full --out <dir>` and
`python3 speculativedecoding/analyze_ablation_tpot.py speculativedecoding/logs/ablation/full`.

### Capacity and cost (identical in all 3 repeats)

| Workload | 1100 | 1101 (+S) | 1110 (+K) | 1111 (+K+S) |
|---|---|---|---|---|
| Chat (req/s) | 2 | 2 | 2* | 2 |
| Agent (sessions/s) | none (fails at 0.5) | none (fails at 0.5) | 0.5 | **1** |
| Chat, $/M output tokens at capacity | $0.62 | $0.62 | $0.62 | $0.62 |
| Agent, $/M output tokens at capacity | — | — | $3.51 | **$1.77** |

\* 1110 fails 4 req/s by 0.1–2.8 ms (p99 TPOT 100.1, 102.8, 102.2 ms): at the edge of the SLO, like spec-off chat in sd-r2.

### Chat: K helps under load, S costs a little, neither moves capacity

Mean over repeats (n = 3). Meets SLO per repeat shown as y/n.

| Rate (req/s) | p99 TPOT ms: 1100 / 1101 / 1110 / 1111 | p99 TTFT s: 1100 / 1101 / 1110 / 1111 | Meets SLO |
|---|---|---|---|
| 0.5 | 66 / 75 / 65 / 74 | 0.44 / 0.38 / 0.40 / 0.34 | all yyy |
| 1 | 74 / 79 / 72 / 78 | 0.46 / 0.39 / 0.40 / 0.35 | all yyy |
| 2 | 84 / 93 / 80 / 90 | 0.48 / 0.42 / 0.41 / 0.39 | all yyy |
| 4 | **190** / **189** / **102** / **143** | **7.49** / **7.63** / 0.48 / 0.43 | all nnn |
| 8 | **334** / **372** / **362** / **446** | **90** / **94** / **57** / **69** | all nnn |

Acceptance (S on): 0.32. Prefix-cache hit rate (K on): 0.33. At 4 req/s, K removes the TTFT blow-up (7.5 → 0.5 s) and
the preemptions (145 → 0 per trial) but TPOT stays just over the limit; adding S on top makes TPOT worse (102 → 143 ms).

### Agent: K is required, and S doubles capacity only with K

Mean over repeats (n = 3).

| Rate (sessions/s) | p99 TPOT ms: 1100 / 1101 / 1110 / 1111 | p99 TTFT s: 1100 / 1101 / 1110 / 1111 | Meets SLO: 1100 / 1101 / 1110 / 1111 |
|---|---|---|---|
| 0.5 | **187** / **115** / 79 / 60 | 1.54 / 1.25 / 0.37 / 0.27 | nnn / nnn / yyy / yyy |
| 1 | **397** / **382** / **107** / 74 | **7.35** / **3.85** / 0.49 / 0.39 | nnn / nnn / nnn / yyy |
| 2 | **413** / **437** / **394** / **138** | **19.8** / **17.3** / **9.4** / 0.72 | all nnn |
| 4–8 | 409–456 for all | 16.8–31.4 for all | all nnn |

Acceptance (S on): 0.61. Prefix-cache hit rate (K on): 0.46 (1110), 0.53 (1111).

### What it shows

- **Prefix caching is what makes agent traffic servable.** Without K, no agent rate passes, even 0.5 sessions/s;
  agent prompts resend the growing conversation, and K skips recomputing it (TTFT 1.54 → 0.37 s at 0.5).
- **N-gram speculation pays on agents, but only on top of K.** With K it doubles capacity (0.5 → 1 session/s) and
  halves cost ($3.51 → $1.77 /M tokens); without K it lowers TPOT (187 → 115 ms at 0.5) but not enough to pass.
  This matches sd-r3 (n-gram 1 vs. off 0.5 sessions/s, $1.71 vs. $3.42) within 4% on cost.
- **On chat neither factor moves capacity off 2 req/s.** S adds 5–10 ms p99 TPOT at every passing rate (acceptance
  0.32 is too low to pay for verification), as in sd-r3. K keeps 4 req/s close (102 ms) but not passing.

### Caveats

1. Ran in asia-northeast3 (Seoul); sd-r2 and sd-r3 ran in US zones. Same GPU type, driver and vLLM version.
2. Grid steps are coarse: chat capacity is "≥ 2, < 4 req/s" for every config, and 1110 misses 4 req/s by ≤ 2.8 ms.
3. P is the runner's admission proxy (256 active sequences), not a separate KV-allocator implementation; see the README.
4. Chat capacity here (2 for every config) is lower than sd-r2's spec-off 4 req/s (edge case there too); the setups differ
   (same 26,112-token KV budget, but this runner adds the admission gate hop and its own warm-up, and ran on another
   host), so compare across runs with care.

---

## H4 and engine comparison: L4 vs. A100, vLLM vs. SGLang, CPKS 1111 (Dec 3–5, 2026)

Everything on (continuous batching, paged KV, prefix caching, 4-token n-gram speculation), same bundle, harness,
gate, SLO and rate grid as the four-factor ablation; 3 repeats per point. L4 vLLM = this workstream's ablation
1111; L4 SGLang = the PagedAttention workstream's run (`logs/l4-sglang/README.md`); A100 vLLM and A100 SGLang =
`logs/a100/`, `logs/a100-sglang/` (A100-SXM4-40GB). KV cache: L4 26,112 tokens (both engines, fixed); A100
154,032 tokens (5.9x). Prices: L4 $0.71/h, A100 $3.67/h.

Generated by `python3 speculativedecoding/h4/analyze_h4.py` (tables: `h4/summary.md`, per trial: `h4/trials.csv`);
figures by `bash speculativedecoding/figures/build_figures.sh` (`figures/h4_{cost,tpot,ttft,tok}.pdf`).
Capacity uses the team grid rule (highest grid rate passing with every lower rate passing), per repeat.

| Workload | Setup | Capacity per repeat | $ / M output tokens at capacity (mean ± SD) |
|---|---|---|---:|
| Chat | L4 vLLM | 2, 2, 2 req/s | 0.62 ± 0.00 |
| Chat | L4 SGLang | 1, 1, 1 | 1.20 ± 0.00 |
| Chat | A100 vLLM | 8, 8, 8 (top of grid) | ≤ 0.81 |
| Chat | A100 SGLang | 2, 8, 8 | 1.59 ± 1.29 |
| Agent | L4 vLLM | 1, 1, 1 sessions/s | 1.77 ± 0.00 |
| Agent | L4 SGLang | 0.5, 0.5, 0.5 | 3.45 ± 0.00 |
| Agent | A100 vLLM | 8, 8, 8 (top of grid) | ≤ 1.30 |
| Agent | A100 SGLang | 8, 4, 8 | 1.75 ± 0.55 |

### What it shows

- **H4, agents: supported.** The A100 is cheaper on agent traffic: at most $1.30 vs. $1.77 per million tokens on
  the L4 (at least 26% cheaper), even though it costs 5.2x more per hour. Its 5.9x larger KV cache keeps the growing agent
  histories cached; the L4 peaks at about 200 tokens/s on agents while the A100 keeps scaling (780 tokens/s at 8).
- **H4, chat: not settled.** The L4 ($0.62) is cheaper than the A100 at the top of our grid ($0.81), but the A100
  still passes there, so its true capacity and cost are unknown. It beats the L4 only if it sustains about 1.3x its
  8 req/s throughput (≈ 10.4 req/s) within the SLO; testing rates above 8 would settle it.
- **Engines on the L4: vLLM serves twice the load of SGLang** (chat 2 vs. 1 req/s, agent 1 vs. 0.5 sessions/s),
  so it costs half as much ($0.62 vs. $1.20 chat, $1.77 vs. $3.45 agent). SGLang's p99 TPOT crosses 100 ms one
  grid step earlier on both workloads, and at 8 chat req/s it ran out of memory in every attempt.
- **Engines on the A100: about the same cost, vLLM steadier.** When both pass, cost per token is within 5–10%
  (at 8/s: chat $0.81 vs. $0.85, agent $1.30 vs. $1.43). SGLang's tail is wider (p99 TPOT at 8/s: 72 vs. 26 ms
  chat, 95 vs. 33 ms agent) and it failed one repeat on each workload: chat at 4 req/s on a single TTFT spike
  (6.7 s vs. 0.11–0.15 s in the other repeats) and agent at 8 by 1.6 ms (TPOT 101.6 ms). The team rule counts
  both, which is what spreads SGLang's mean cost.

### Caveats

1. A100 vLLM passes the top tested rate on both workloads, so its capacity is ≥ 8 and its cost an upper bound.
2. SGLang's speculation counts acceptance differently (every verify step x 4, including steps with no match), so
   acceptance rates are not compared across engines; throughput and latency are.
3. One configuration only (1111). Engine and GPU differences with techniques switched off are not measured.

## Repeat 2 of the continuous-batching share: CPKS 0000, 0001, 0010, 0011 (Dec 2026)

Run here for the continuous-batching workstream with the team's runner (`python -m ablations.run --configs 0000 0001 0010 0011
--repeats 2`, see `vm/plan_cb_r2.sh`): 40 trials (4 configs x chat/agent x rates 0.5, 1, 2, 4, 8). httpx pinned to 0.28.1 as in
repeats 0 and 1, so all three repeats share one protocol_id.

**Where the logs are.** The 40 trials are with repeats 0 and 1 in `contbatching/logs/ablation/full/` (120 trials, one
protocol id; see that folder's README). Report all three repeats with
`python3 -m ablations.report contbatching/logs/ablation/full --out <dir>`. This folder keeps only the run-level files in
`speculativedecoding/logs/cb-r2/`: GPU and server environment, plan logs and the 8 pilot trials. The raw `progress.log`
and plan logs keep the VM paths as recorded (`~/sd_bench/results/<old run name>/...`); they were not edited.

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
