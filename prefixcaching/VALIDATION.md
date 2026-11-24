# Prefix caching: completed rate grid and replay validation

Validated 22 November 2026 from three repeats measured 19–20 November 2026 UTC on one NVIDIA L4 in `asia-southeast1-c`, vLLM 0.31.0, Llama 3.1 8B Instruct BF16, revision `0e9e39f249a16976918f6564b8830bc894c89659`, maximum context 8,192. All 60 server logs confirm exactly 26,112 KV tokens (3,422,552,064 bytes).

All 60 trials across repeats 0, 1 and 2 completed: chat and agent, rates 0.5/1/2/4/8, prefix caching off/on. Every trial has zero request errors and zero metrics errors. Raw files, logs, a checksum/protocol-checked report, CSV, audit JSON, and the offline validation script are backed up in the Git-ignored `prefixcaching/results/final-three-repeats-20261122/` directory. Per-rate hit-rate and duration tables below retain repeat 0 as examples; final three-repeat means and sample standard deviations are in [RESULTS.md](RESULTS.md).

## What the agent trace actually represents

The current shared-v1 bundle is **Llama-recorded and Llama-replayed**, not Qwen-recorded. All 200 raw session configurations identify `meta-llama/Llama-3.1-8B-Instruct` as the recording model. The older abstract proposed Qwen; that description does not match these experiments. These results cannot validate Qwen-to-Llama transfer.

The source is a recorded LangGraph Wikipedia-search agent answering HotpotQA questions: 200 complete sessions, 1,002 model requests, 3–8 steps per session (mean 5.01). Chat consists of 1,000 independent first-turn LMSYS prompts. Both use the pinned Llama tokenizer and fixed chat-template date.

Validation rerendered all 1,002 agent prompts from their recorded message histories, retokenized all 2,002 workload prompts, and checked that the exported raw-session rows exactly equal the replay rows. Recorded answer lengths were recomputed in Llama tokens. No prompt was truncated or padded; every prompt plus recorded output fits the context limit. Maximum actual prompt-plus-output is 2,104 tokens for agent and 1,770 for chat: the 8,192-token setting is a limit, not an observed prompt length.

Across all thirty agent trials, all 24,060 dependent-step transitions preserve the prior response-completion time plus the recorded tool delay. All 60,060 replayed requests have the expected identifier, output length, and frozen initial arrival time; summaries recomputed from individual requests match the saved summaries exactly.

**Scope of this validation:** later prompts contain the original recorded assistant answers and search observations. They do not incorporate newly generated replay answers, and Wikipedia is not called again. This preserves recorded workload structure and prefix-reuse opportunity; it is not a live-agent correctness or answer-quality evaluation. Query/answer schema and output allowances varied during recording and remain documented in the raw session configurations; the trace is a bounded research-agent workload, not a representative sample of all agent applications.

## Length distributions (Llama tokens)

Quantiles below use linear interpolation between sorted observations.

| Workload / measurement | n | Min | Mean | Median | p95 | p99 | Max |
|---|---:|---:|---:|---:|---:|---:|---:|
| chat prompt | 1000 | 42 | 107.3 | 62.0 | 374.0 | 551.1 | 828 |
| chat output | 1000 | 1 | 167.8 | 105.0 | 464.0 | 733.0 | 1246 |
| agent prompt | 1002 | 126 | 633.8 | 587.5 | 1501.9 | 1800.0 | 2008 |
| agent output | 1002 | 12 | 23.0 | 18.5 | 53.0 | 104.0 | 147 |

## Shared prefixes and measured cache hits

Shared-prefix length means the exact longest common prefix of the Llama token-ID sequences. It is a structural reuse opportunity, not a claim that those tokens remained resident in the serving cache.

| Comparison | n | Min | Mean | Median | p95 | p99 | Max |
|---|---:|---:|---:|---:|---:|---:|---:|
| Adjacent chat requests | 999 | 36 | 36.5 | 36.0 | 36.0 | 38.0 | 103 |
| Adjacent agent-session first prompts | 199 | 113 | 113.2 | 113.0 | 114.0 | 115.0 | 116 |
| Consecutive steps within the same agent session | 802 | 126 | 535.5 | 397.0 | 1314.8 | 1580.7 | 1738 |

All 802 agent continuations retain **100% of the previous prompt token sequence**, before adding the recorded answer and next search observation. This shared portion is a median 68.5% of the next prompt (p95 85.7%). All chat requests share a 36-token header; all agent requests share a 113-token header. Thus the workload comparison includes different system-prompt lengths as well as growing session history. Continuation prefixes exclude any extra reuse of generated answer tokens, which can differ from the recorded answer during replay.

Recorded search delays are median 0.268 s, p95 0.431 s, range 0.104–0.693 s. They are replayed after the preceding response, rather than overlapping dependent requests.

Measured cache-hit rate is the token-weighted delta of vLLM prefix-hit counters divided by prefix-query counters during the measured trial, excluding warm-up. These are aggregate per-trial rates; per-request cache-hit distributions were not recorded. Cache-off has caching disabled and no meaningful prefix-query denominator, so its rate is N/A rather than an estimated per-request zero.

| Offered rate | Chat cache-on hit rate | Agent cache-on hit rate |
|---:|---:|---:|
| 0.5 | 33.00% | 72.44% |
| 1 | 32.94% | 72.45% |
| 2 | 32.96% | 37.48% |
| 4 | 32.88% | 23.35% |
| 8 | 32.48% | 20.45% |

The larger agent reuse opportunity is observed at low rates (~72.4% hits versus ~33.0% chat). At higher agent rates, actual hits fall to 20.5–37.5% and preemptions occur; static prefix overlap alone does not guarantee reuse under load. Agent prompts are longer and outputs shorter (mean 634/23 tokens versus chat 107/168), so output-token throughput and cost also reflect different prefill/decode mixes. Agent rates count **sessions/s**, averaging 5.01 requests per session; chat rates count **requests/s**. Equal numeric rates are not equal request loads.

## Exact capacity rule and measurements

The prefix-caching runner evaluates every rate in the frozen grid `{0.5, 1, 2, 4, 8}`. For each workload and cache setting, reported capacity is the highest tested rate with a complete, error-free trial satisfying both latency targets. There is no bisection, extrapolation, or early stop at the first failed rate. An empty passing set is reported as null, not zero capacity. Passing the largest grid rate would mean only that capacity is at least that tested rate.

The code uses **p99 TTFT ≤2 s and p99 TPOT ≤100 ms**, whereas the question and abstract use strict `<`. No observed percentile equals either boundary, so strict inequalities give the same classifications for these 60 trials. This wording difference should still be reconciled in the final report.

TTFT is measured from sending the local HTTP request until its first nonempty streamed text. It includes serving queue and prefill delay, but excludes separately logged client dispatch lateness. TPOT is the **per-request average** decode time: response duration after the first token divided by output-token count minus one. It is not the p99 of individual inter-token gaps. Streamed output usage must match the recorded output length.

Each trial has 1,000 TTFT samples for chat, or 1,002 for agent. Chat has 973 TPOT samples because 27 single-token responses have undefined TPOT and are excluded; all 1,002 agent responses contribute TPOT. Quantiles interpolate at zero-based index `(n−1)×0.99` after sorting. Steps within each of the 200 agent sessions are dependent.

Each cache configuration starts a fresh server and runs 20 sequential warm-up requests with output capped at 16 tokens. Startup and warm-up are excluded. Cache-on must successfully reset its prefix cache after warm-up. Both configurations use the same frozen prompts, output lengths, initial arrival schedules, and KV budget. Repeats 0 and 2 execute off then on; repeat 1 executes on then off. Order effects have not been separately estimated.

### Duration and overload handling

Trials replay the entire finite workload, not a fixed-duration steady-state interval. The measurement includes the arrival ramp and waits for all responses and dependent agent steps to drain. High rates compress the arrival window; elapsed response drain does not turn this into a long sustained-load test.

| Workload | Rate | Last initial arrival (s) | Measured wall time off / on (s) |
|---|---:|---:|---:|
| chat | 0.5 | 2000 | 2025.4 / 2025.3 |
| chat | 1 | 1000 | 1026.8 / 1026.6 |
| chat | 2 | 500 | 530.4 / 530.0 |
| chat | 4 | 250 | 297.3 / 287.8 |
| chat | 8 | 125 | 250.3 / 222.3 |
| agent | 0.5 | 400 | 415.5 / 410.5 |
| agent | 1 | 200 | 252.7 / 214.9 |
| agent | 2 | 100 | 240.7 / 175.8 |
| agent | 4 | 50 | 237.2 / 192.8 |
| agent | 8 | 25 | 235.9 / 195.3 |

Chat submissions are open loop. Agent initial sessions follow the open-loop frozen schedule; each later step waits for the preceding response plus the recorded tool delay. There is no client-side concurrency cap, adaptive load reduction, request retry, or intentional dropping. The HTTP client uses a 600 s operation/inactivity timeout; this is not a hard total trial deadline. A failed agent request stops its dependent steps. Errors, missing requests, missing metrics, or inconsistent counters invalidate the trial for capacity. Overload with successful completions is retained and fails capacity when its latency exceeds the targets. Preemptions are reported but do not independently invalidate a trial.

These completed runs had zero request/metrics errors at every rate. Client dispatch lateness p99 was at most 15.2 ms across the 60 trials. Startup failures would leave partial output and a nonzero process exit; the queue proceeds to the next independent pair without retrying or overwriting the failed one. Every requested pair succeeded here.

### Observed grid capacity (same result in all three repeats)

| Workload | Cache off | Cache on | Interpretation |
|---|---|---|---|
| Chat | 2 requests/s | 2 requests/s | Both fail at 4; on is borderline there at 101.0 ms TPOT. Intermediate rates untested. |
| Agent | No passing tested rate | 0.5 sessions/s | Off already fails at 0.5; its actual capacity below 0.5 is unmeasured. On fails at 1 (105.6 ms TPOT). |

This establishes empirical **finite-trace grid capacity**, not a confidence-bounded maximum sustainable service rate. A subsequent full-workload cache-off trial at 0.25 sessions/s also failed TPOT (119.4 ms; TTFT 0.889 s); see [RESULTS.md](RESULTS.md). No agent capacity-ratio or cost-at-capacity saving can be computed while the cache-off passing rate is unmeasured. Costs use the team normalization $0.71/hour, not actual Singapore VM billing. Output throughput divides completed output tokens by the full measured wall time, including ramp and drain; this differs from the offered-rate cost normalization used in some other workstreams.

## Tail uncertainty

Repeats 0, 1 and 2 are now verified. [RESULTS.md](RESULTS.md) reports means and sample standard deviations across all three repeats; no confidence intervals have been estimated. The initial single-repeat report wrote standard deviation zero for a single observation; that placeholder was **not evidence of zero variability**.

Roughly 1,000 observations put only about ten observations in the top 1%; 200 observations put about two there. Chat TPOT has only 973 observations, and the 1,002 agent steps are clustered within 200 dependent sessions. Burst-correlated queueing further weakens an IID interpretation. Treat near-boundary results such as 101.0 ms and 105.6 ms as provisional; do not pool different rates or cache settings to manufacture a larger p99 sample.

The completed runs now report every repeat and its grid-selected capacity with alternating cache order. Further uncertainty analysis can quantify within-trace sensitivity with session-cluster resampling for agents and contiguous time/block resampling for chat. Such conditional intervals would still not capture other dates, recordings, or hardware states. Longer sustained high-rate arrival windows require more distinct requests/sessions; merely draining a short burst or tiling identical requests changes neither sample independence nor the cache-reuse limitation. No additional repeats or load tests were launched for this audit.

## The proposed 200-request Hugging Face baseline

At the time of the original audit, the inspected continuous-batching branch (`018414d`) had no Hugging Face implementation or baseline results. The subsequently merged branch (`c34bb5b`) now includes [a Transformers static-batching server](../contbatching/hf_server.py) and [reported baseline results](../contbatching/RESULTS.md). Neither the continuous-batching admission gate nor the PagedAttention static-concurrency emulation is itself a Hugging Face implementation.

The merged results describe a matched comparison on the same first 200 chat requests at 8 requests/s, with every request served and latency targets ignored. This is a full-load throughput/cost comparison, not a claim that the smaller sample establishes full-workload p99 capacity. The write-up reports one repeat, somewhat shorter prompts than the full chat set (mean 89 versus 107 tokens), and similar output lengths (mean 173 versus 168). This audit has not independently revalidated its raw timings; the prefix-caching tables remain based only on the locally verified prefix-caching trials.

Keep the matched-subset engine comparison separate from full-workload vLLM capacity results. Do not multiply throughput, scale latency, or assume the 200-request p99 equals the full-workload p99. A 200-request sample alone is weak evidence for a p99 SLO. Any future agent baseline should preserve complete sessions rather than independently sampling steps, report both session and request counts, and document prompt/output lengths, prefix reuse, and timing boundaries on exactly matched inputs.

## Evidence and reproducibility

- [Preparation and rerender validation](../traffic/prepare.py): `render`, `request_row`, `load_recorded`.
- [Replay semantics](../traffic/replay.py): `replay`, `completion`.
- [Benchmark and capacity implementation](benchmark.py): `summarize_trial`, `measure`, `run`, `report`.
- [Dataset provenance](../traffic/DATASETS.md) and [recording-model clarification](../traffic/README.md).
- Final raw audit: `results/final-three-repeats-20261122/validation.json`; per-trial metrics: `trial-summary.csv`; grid summary: `verified-report-three-repeats.json`.

From the repository root, with the locally cached pinned tokenizer and restored result archive:

```bash
PYTHONPATH=. traffic/.venv/bin/python \
  prefixcaching/results/final-three-repeats-20261122/validate_results.py
```
