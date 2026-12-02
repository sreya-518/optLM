# Continuous batching: results

**Question.** How much does continuous (iteration-level) batching reduce the cost
per output token compared with static (request-level) batching, on realistic chat
and agent traffic, under a fixed latency target?

**Answer.** On one L4 serving Llama 3.1 8B, continuous batching costs **$0.39 per
million output tokens on chat** and **$2.28 on agent traffic** at the latency
target. Static batching never meets the target, even at the lowest rates tested,
so it costs at least **23.8× more on chat** and **11.9× more on agent traffic**. With
latency ignored and every system fully busy, continuous vLLM is **12× cheaper than
a plain Hugging Face server**: about 2× comes from vLLM's engine and about 6× from
continuous batching itself. Under the team's grid-only capacity rule, used to
compare techniques across workstreams, the same runs give **$0.62 on chat** and
**$3.51 on agent traffic**, and static batching still never meets the target
([details](#under-the-teams-capacity-rule)).

## Setup

| | |
| --- | --- |
| Model | `meta-llama/Llama-3.1-8B-Instruct`, revision `0e9e39f2`, BF16, max context 8,192 |
| Hardware | 1× NVIDIA L4 (24 GB) on a GCP `g2-standard-8` VM (Flex-start), us-central1 |
| Server | vLLM 0.31.0, KV budget 3,422,552,064 bytes (26,112 tokens), prefix caching on, seed 0 |
| Traffic | Team bundle `0f0d868b26c7`: 1,000 LMSYS-Chat-1M requests; 200 agent sessions (1,002 steps); BurstGPT arrival times |
| Latency target | p99 time to first token (TTFT) ≤ 2 s and p99 time per output token (TPOT) ≤ 100 ms |
| Capacity | Highest arrival rate that meets the target (requests/s for chat, sessions/s for agent) |
| Cost | $0.71/hour ÷ output tokens per hour at capacity. $0.71 is the course's listed on-demand L4 price (`g2-standard-4`), used by the whole team so results compare; our VM's actual rate differs, and every cost scales linearly with the hourly price |

**Same traffic, different admission rule.** Every configuration replays the same
prompts, output lengths and arrival times. A small gate in front of vLLM either
forwards each request at once (continuous: vLLM batches at every decode step) or
holds requests back into batches of up to B, admitting nothing new until the whole
batch finishes (static). vLLM's settings are identical in both modes, so only the
admission rule changes. Waiting in the gate counts toward TTFT, because that wait
is what static batching costs users.

**Capacity protocol.** Rates rise through the bundle grid (0.5, 1, 2, 4, 8) until
the first failure, halve below the grid if 0.5 fails, then take two midpoint steps.
Grid rates replay the whole workload; rates below the grid replay the first 200
chat requests or 40 agent sessions. A trial stops early once its p99 TTFT is
certain to exceed 2 s (for 200 requests, the third request over 2 s), so the
verdict always equals a full run's. Continuous and static batch 16 ran 3 times
each (static batch 8 and 32 once); p99 values at capacity carry bootstrap 95%
confidence intervals. To complete the team's rate grid, the continuous runs were
extended on Dec 2 with the grid rates above capacity (chat 6 and 8, agent 2, 4, 6
and 8): 3 repeats each, whole workload, no early stop.

**Hugging Face baseline.** A plain Transformers server (`hf_server.py`): left-padded
static batches in which every row decodes until the longest request finishes, one
contiguous KV cache per batch, no PagedAttention, CUDA graphs or prefix cache. It
speaks the same streamed API, so the same benchmark drives it.

## 1. Cost at the latency target

![Cost per token at the latency target](figures/cost_at_slo.png)

| Workload | Configuration | Capacity (mean ± sd, 3 repeats) | $ per million output tokens | $ per 1,000 requests |
| --- | --- | ---: | ---: | ---: |
| Chat | Continuous | **3.33 ± 0.29 requests/s** | **0.39 ± 0.03** | 0.066 ± 0.005 |
| Chat | Static, batch 8 / 16 / 32 | below 0.125 requests/s | more than 9.40 | — |
| Agent | Continuous | **0.79 ± 0.07 sessions/s** | **2.28 ± 0.18** | 0.053 ± 0.004 |
| Agent | Static, batch 8 / 16 / 32 | below 0.0625 sessions/s | more than 27.34 | — |

- **Chat:** continuous serves more than 26× the traffic, and each token costs at
  least 23.8× less (at least 95% cheaper). Capacity per repeat: 3.5, 3.0, 3.5 requests/s; p99 TTFT
  at capacity 0.46 s (95% CI 0.43–0.49), 0.48 s (0.45–0.50), 0.46 s (0.43–0.49).
- **Agent:** continuous serves more than 12× the sessions, and each token costs at
  least 11.9× less (at least 91% cheaper). Capacity per repeat: 0.75, 0.875, 0.75 sessions/s
  (about 3.75–4.4 agent steps per second); p99 TTFT at capacity 0.49 s, 0.52 s,
  0.45 s.
- **Static batch size makes no difference** at these rates: batch 8, 16 and 32 gave
  the same results, because batches averaged only 1.2–3.7 requests, so the limit
  was never reached. Batch 16 was repeated 3 times; all repeats failed at every rate.
- Agent tokens cost more than chat tokens because an average agent step reads
  634 prompt tokens and writes only 23, while a chat request reads 107 and writes
  168. The prefix cache serves 72% of agent prompt tokens from earlier steps, yet
  each agent output token still needs 7.6 new prompt tokens of work, against 0.4
  for chat (33% cache hits). Per request, agent traffic is slightly cheaper
  ($0.053 vs. $0.066 per 1,000).

**Why static fails even at very low rates.** Decoding on an L4 takes about 60 ms per
token, so an average chat request occupies the GPU for about 10 s and the longest
for over a minute. Under static batching, a request that arrives while a batch is
running waits for that whole batch to finish. At 0.125 chat requests/s, 5 of the
first 9 requests waited more than 2 s in the gate before reaching the GPU (median
2.1 s, longest 9.2 s), while the p99 target allows only 1% of requests over 2 s.

### Under the team's capacity rule

To compare techniques across workstreams, the team reports capacity as the highest
grid rate (0.5, 1, 2, 4, 6, 8) that passes along with every lower grid rate, with no
in-between rates. Recomputed from the same trials, with no new runs:

| Workload | Configuration | Capacity per repeat | $ per million output tokens | $ per 1,000 requests |
| --- | --- | --- | ---: | ---: |
| Chat | Continuous | 2, 2, 2 requests/s | 0.62 | 0.105 |
| Chat | Static, batch 8 / 16 / 32 | none (fails at 0.5) | more than 9.40 | — |
| Agent | Continuous | 0.5, 0.5, 0.5 sessions/s | 3.51 | 0.081 |
| Agent | Static, batch 8 / 16 / 32 | none (fails at 0.5) | more than 27.34 | — |

- The next grid rate fails on TPOT in every repeat: chat at 4 requests/s (p99 TPOT
  104, 108, 105 ms) and agent at 1 session/s (108, 110, 109 ms). Every higher grid
  rate (chat 6 and 8, agent 2–8) fails too, in all 3 repeats (section 2). The
  in-between rates in the table above (3–3.5 requests/s, 0.75–0.875 sessions/s) are
  what raise capacity to 3.33 and 0.79.
- **Cross-check:** these match the prefix-caching workstream's cache-on results for
  the same full setup exactly: chat 2 requests/s at $0.623 and agent 0.5 sessions/s
  at $3.507 per million output tokens.
- Chat rate 4 sits at the edge of the target. The speculative-decoding
  workstream's spec-off runs passed it in two of three repeats (p99 TPOT 99–100 ms);
  that workstream's TPOT definition differs slightly, and the team has yet to fix one.
- Against static batching's lower bound, continuous batching is at least 15.0×
  cheaper on chat (at least 93%) and 7.7× on agent traffic (at least 87%). The static
  bounds come from rates below the grid (0.125 and 0.0625), which this rule does
  not test.

## 2. What limits continuous batching

![Latency as load rises](figures/latency_vs_load.png)

TTFT stays near 0.5 s at every rate tested, a quarter of the target. Time per
token rises with load and crosses 100 ms first, so **TPOT sets capacity** on both
workloads. Capacity sits right at that crossing, which is why repeats differ by one
bisection step (chat rate 3.5 passed at 97 ms twice and failed at 102 ms once).
No trial at or below capacity preempted a request, and KV cache usage peaked at
74–82% at chat capacity.

**Above capacity.** The grid rates past capacity, 3 repeats each (mean ± sd):

| Workload | Rate | p99 TTFT (s) | p99 TPOT (ms) | Output tokens/s | Preempted requests | Peak running |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Chat | 6 | 25.5 ± 0.8 | 226 ± 38 | 722 ± 2 | 359–368 | 123–126 |
| Chat | 8 | 64.6 ± 0.4 | 371 ± 22 | 734 ± 3 | 715–778 | 120–127 |
| Agent | 2 | 11.5 ± 0.2 | 403 ± 13 | 123.0 ± 0.8 | 2–5 | 59–60 |
| Agent | 4 | 21.5 ± 0.2 | 431 ± 7 | 114.4 ± 0.2 | 3–5 | 69–72 |
| Agent | 6 | 24.7 ± 0.1 | 463 ± 2 | 113.7 ± 0.2 | 5–6 | 83–84 |
| Agent | 8 | 26.6 ± 0.3 | 468 ± 7 | 112.4 ± 0.3 | 3–9 | 97–101 |

In every one of these trials the KV cache fills completely, so vLLM preempts
running requests and recomputes them later. Output levels off at about 730 tokens/s
on chat and 112–123 on agent traffic: the GPU's ceiling with this memory budget. At
that ceiling a chat token would cost $0.27 per million, but first tokens take
26–65 s. Just past chat capacity, at rate 4, the KV cache reached 93–95% without
preemption; there TPOT alone fails.

## 3. Cost at full load, against a plain Hugging Face server

![Cost at full load](figures/fullload_cost.png)

The same first 200 chat requests at 8 requests/s, every request served, latency
ignored:

| Configuration | Output tokens/s | $ per million output tokens | p99 TTFT |
| --- | ---: | ---: | ---: |
| Hugging Face, static batch 8 | 32.0 | 6.16 | 1,016 s |
| Hugging Face, static batch 16 | 35.9 | 5.50 | 900 s |
| vLLM, static batch 16 | 72.7 | 2.71 | 424 s |
| vLLM, continuous | 437.1 | **0.45** | 0.50 s |

- **Engine (Hugging Face → vLLM, both static batch 16): 2.0× cheaper.** This covers
  everything that differs between the two engines (PagedAttention, CUDA graphs,
  fused kernels, prefix caching), and vLLM frees a finished request's slot while
  the Hugging Face batch keeps decoding padded rows. The runs do not split this
  2.0× further.
- **Scheduling (vLLM static → continuous): 6.0× cheaper.**
- **Total: 12× cheaper.** At 8 requests/s continuous vLLM still had spare capacity,
  so its figure is a lower bound on the saving. On the whole workload at 8
  requests/s (section 2) it reaches 734 output tokens/s, $0.27 per million; that run
  uses different requests, so it is not part of this comparison.
- The first 200 requests have output lengths like the full set (mean 173 vs. 168
  tokens; p90 415 vs. 414) and somewhat shorter prompts (mean 89 vs. 107 tokens).

## 4. Why continuous batching wins

![How full the GPU stays](figures/occupancy_fullload.png)

On the same 200 requests, static batches drain as their shorter requests finish,
and no new request may join, so the GPU averages **4.6 running requests out of 16
slots**. Continuous batching fills each free slot at the next decode step,
averages **37 running requests** (peak 103), and finishes the same work in 79 s
instead of 476 s.

![Step time vs. requests running](figures/step_time_vs_batch.png)

Running more requests at once costs little: each decode step reads all 16 GB of
weights, so a step takes about 60 ms with a few requests and only about 80 ms with
fifty. Going from 5 to 49 running chat requests (rate 0.5 to rate 4) raised the
median time per token from 62 ms to 81 ms, while output tokens per second rose 7×
(83 to 583). Continuous batching keeps the batch large; static batching cannot.

## Compute and cost

| | |
| --- | --- |
| GPU time for the kept runs | 40 sweeps, about 8.5 hours of measurement on one L4, plus 1–2 minutes of model loading per sweep; setup, smoke tests and the pilot came on top |
| Longest runs | Chat continuous, about 78 minutes per repeat (1,000 requests at each grid rate); agent continuous, about 21 minutes per repeat |
| GPU memory (vLLM) | Model weights 15.0 GiB, KV cache fixed at 3.19 GiB (26,112 tokens), out of 21.8 GiB free on the L4 |
| GPU memory (Hugging Face) | Not recorded; model weights take the same 15.0 GiB |
| Credits spent | $12.29 of Sreya's $100 GCP education credits (November 1–22: VM, disk and network), $0 paid out of pocket; the Dec 2 runs (about 1.5 VM-hours) come on top |

**Estimated serving cost** with continuous batching at capacity: $0.39 per million
output tokens ($0.066 per 1,000 requests) for chat and $2.28 per million ($0.053
per 1,000 requests) for agent traffic. Assumptions: one L4 at $0.71/hour, steady
traffic at capacity, and the 2 s / 100 ms latency target; below capacity, the cost
per token rises as the GPU sits partly idle.

## Checks

- **The gate adds no measurable cost.** At chat rate 4, through the gate vs. direct
  to vLLM: 580.0 vs. 580.2 output tokens/s, p99 TPOT 109.0 vs. 108.5 ms, p99 TTFT
  0.52 vs. 0.49 s.
- **One server error in about 52,000 requests.** At chat rate 4, repeat 2, one request
  got a 502: the gate reused a connection just as vLLM's 5 s keep-alive timeout
  closed it. That trial fails on TPOT anyway, so no verdict changes. The gate now
  closes idle connections after 1 s and retries once before any response; the
  report flags any trial with a server error. The chat runs, agent static batch 8
  and the first agent static batch-16 repeat ran before the fix; every other agent
  run ran with it. No other request in any run failed on the server.
- **The Hugging Face server decodes correctly in batches.** Its self-test matched
  single-prompt decoding on the first 8 tokens of all 8 prompts (94.5% of 256 tokens
  overall; BF16 batching can flip near-ties late in a sequence).
- **Each static verdict is certain.** Static trials stopped after 2–81 finished
  requests because enough requests had already waited over 2 s for the p99 to fail;
  their own p99 values come from too few requests to report, so the figures compare
  static and continuous on cost and full-load runs instead.

## Limitations

- **The static vLLM mode isolates scheduling only.** It runs on vLLM's kernels and
  memory manager, without the padding and fixed memory reservation of a real static
  engine. The Hugging Face baseline measures those end to end.
- **Static costs are lower bounds.** Chat static sweeps stopped at 0.125 requests/s
  (agent at 0.0625 sessions/s), so the true static cost is higher than reported.
- **One GPU and one model.** The L4 is memory-bandwidth bound at these batch sizes,
  which favours large batches; a faster GPU or a larger model would likely change
  the size of the gap.
- **One latency target.** A looser TTFT target could let static batching pass at low
  rates; continuous capacity is set by the 100 ms TPOT target.
- **Prefix caching is on** in every vLLM run (vLLM's default), matching the "full
  setup" comparison; the Hugging Face baseline has none.
- Full-load runs used the first 200 chat requests, one repeat each.

## Reproduce

From the repository root on the GPU VM (`source ~/optlm-serve/bin/activate`); the
README has the full sweep commands.

```bash
python -m contbatching.report contbatching/results --markdown contbatching/results/summary.md
python -m contbatching.plots --results contbatching/results --fullload contbatching/results-fullload
```

Every trial file is in Git under `contbatching/results*/`: timings, token counts,
metric samples and LMSYS conversation IDs, with no prompt or output text. The
plots script adds the `results-rate*` folders automatically, and
`figures/trials.csv` holds one row of summary statistics per trial.
