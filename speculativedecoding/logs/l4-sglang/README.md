# L4 SGLang, CPKS 1111 (H4 engine comparison on the L4), Dec 4–5, 2026

SGLang 0.5.21 with everything on (radix prefix cache, continuous batching, NGRAM speculation with 4 drafts per step)
on one NVIDIA L4 24 GB (g2-standard-8, flex-start, us-central1-a), $0.71/h. The KV cache is fixed to vLLM's L4 1111
budget, 26,112 tokens (`--max-total-tokens`; `--mem-fraction-static 0.85`); every trial's server log confirms
`max_total_num_tokens=26112`. Same bundle (shared-v1), harness, passthrough gate, SLO (p99 TTFT ≤ 2 s, p99 TPOT ≤ 100 ms)
and rate grid as the four-factor ablation. Runner: `speculativedecoding/l4/run_l4_sglang.py`, a copy of
`a100/run_a100_sglang.py` that changes only the GPU check, hourly price, KV budget and memory fraction.

## Results (median of 3 repeats; vLLM = `ablations/logs/joshita/full/1111`)

| Workload | Rate | SGLang SLO pass | SGLang p99 TTFT (s) | SGLang p99 TPOT (s) | SGLang tok/s | vLLM SLO pass | vLLM p99 TTFT (s) | vLLM p99 TPOT (s) | vLLM tok/s |
|---|---|---|---|---|---|---|---|---|---|
| chat | 0.5 | 3/3 | 0.39 | 0.075 | 83.1 | 3/3 | 0.33 | 0.074 | 82.9 |
| chat | 1 | 3/3 | 0.42 | 0.083 | 164.2 | 3/3 | 0.35 | 0.078 | 163.7 |
| chat | 2 | 0/3 | 0.60 | 0.136 | 314.1 | 3/3 | 0.39 | 0.090 | 317.4 |
| chat | 4 | 0/3 | 63.95 | 0.265 | 474.6 | 0/3 | 0.44 | 0.143 | 576.7 |
| chat | 8 | invalid (OOM) | – | – | – | 0/3 | 69.11 | 0.450 | 712.8 |
| agent | 0.5 | 3/3 | 0.36 | 0.069 | 57.1 | 3/3 | 0.27 | 0.060 | 57.2 |
| agent | 1 | 0/3 | 0.58 | 0.109 | 110.6 | 3/3 | 0.40 | 0.075 | 111.2 |
| agent | 2 | 0/3 | 12.72 | 0.462 | 124.7 | 0/3 | 0.74 | 0.140 | 206.5 |
| agent | 4 | 0/3 | 22.14 | 0.476 | 117.9 | 0/3 | 16.93 | 0.424 | 135.5 |
| agent | 8 | 0/3 | 28.08 | 0.592 | 116.0 | 0/3 | 22.98 | 0.417 | 129.4 |

Capacity (highest rate passing in all repeats): SGLang chat 1, agent 0.5; vLLM chat 2, agent 1.
Cost at rate 0.5 is the same for both ($2.37 vs $2.38 per million output tokens on chat). Prefix-cache hit rate is
similar (agent 0.73 vs 0.72 at low load). SGLang's speculative acceptance rate is not comparable to vLLM's (SGLang
counts every verify step × 4 as drafts; see the runner's docstring).

## Chat rate 8: out of GPU memory

Chat at rate 8 never produced a valid trial: 8 attempts (6 on repeat 0, 1 each on repeats 1 and 2), each with 814–843 of
1,000 requests completed and the rest dropped ("Server disconnected without sending a response"). The server log shows
`CUDA OOM` about 30 s into the trial: with weights (15.0 GiB) plus the fixed 26,112-token KV pool (3.2 GiB), SGLang's
CUDA graphs and Triton kernels leave about 0.1 GiB free on the L4 under full load. vLLM ran the same KV budget with no
errors. These attempts are kept (`full/1111/chat/rate-8/`) but are not valid trials, so the harness never counts them.
It does not change capacity: chat already fails the SLO at rate 2.

## How it ran

- Part 1 (`gcp/plan_l4_sglang.sh`, log `plan_l4_sglang.log`): pilot (chat and agent at rate 1, KV check passed at
  memory fraction 0.85), then the full sweep in harness order. It stopped after chat rate 8 failed 5 times, because one
  `run_l4_sglang.py` call covers every cell and stops at the first invalid one.
- Part 2 (`gcp/plan_l4_sglang_part2.sh`, log `plan_l4_sglang_part2.log`): a fresh VM with the same image, packages and
  runner. It copied part 1's results first, confirmed the protocol id matched (completed cells were skipped), then ran each
  (repeat, workload, rate) on its own, so the chat rate-8 failure no longer stopped the rest.
- VM: `gcp/launch_l4_flex.sh` (flex-start L4 in the first zone with capacity, Cloud NAT) and `gcp/startup_l4_vm.sh`
  (venv pinned to the sd-r3 freeze, model from the project's GCS cache, then sources the plan), with SGLang in its own venv (`sglang-environment.txt` is its full freeze; `client-environment.txt` is the harness/vLLM venv).
- `export_l4_sglang_logs.sh` copied the results here and ran `scan_logs.py` (no prompt text, output text or secrets found).
