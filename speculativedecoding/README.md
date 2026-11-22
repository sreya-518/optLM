# Speculative decoding (Joshita)

Tests **H3**: speculative decoding lowers time per output token (TPOT) at low load, but stops paying off at a lower request rate on agent traffic, where a draft model competes with the KV cache for memory.

Setup matches the rest of the team so results are comparable: Llama 3.1 8B (BF16) on one L4, vLLM 0.31.0, 8192 context, KV cache fixed at **26,112 tokens** (`--kv-cache-memory-bytes 3422552064`), shared-v1 traffic (`traffic/data/shared-v1`) on its frozen BurstGPT arrivals, SLO p99 TTFT ≤ 2 s and p99 TPOT ≤ 100 ms, L4 at $0.71/hr.

GCP workflow follows Raghav's (`prefixcaching/scripts/gcp.sh`): an interactive VM with no external IP, SSH through IAP, experiments in tmux, results copied back to the laptop. No bucket. Project `coms4995-jg5150` ($100 budget, alerts at 50/75/90%).

`client.py`, `server.py` and `experiments.py` are **unchanged copies** of Mikul's harness from `origin/pagedattention` (commit `4c24bba`, `pagedattention/`). Edit them there, not here, and re-copy if Mikul updates them.

## Files

| File | Where it runs | What it does |
|---|---|---|
| `experiments_sd.py` | VM | `sweep` (rate grid per config: TTFT, TPOT, acceptance rate, capacity, $/M tokens), `greedy-match` (spec on vs. off outputs at temperature 0), `draft-fit` (does the 1B draft fit beside the 8B model, and how much KV is left) |
| `client.py`, `server.py`, `experiments.py` | VM | Copies of Mikul's load generator, vLLM launcher and trial logic |
| `gcp/check_setup.sh` | laptop | Read-only: billing, APIs, GPU quota, NAT, firewall rule, VMs |
| `gcp/gcp.sh` | laptop | Copy of Raghav's: `create`, `start`, `stop`, `ssh`, `zone`, plus `push`, `pull RUN`, `delete` |
| `gcp/teardown.sh` | laptop | Deletes the VM, the NAT, or the old bucket |
| `vm/vm_setup.sh` | VM, once | Installs build deps, tmux, vLLM 0.31.0; downloads the 8B and 1B models |
| `vm/plan_ngram.sh` | VM, in tmux | Run sd-r1: draft-fit, greedy-match, n-gram vs. none on chat and agent |

## Configs

- `none`: speculation off.
- `ngram`: prompt-lookup speculation, 4 tokens. No extra memory.
- `draft1b`: Llama 3.2 1B as the draft model.
- `eagle3`: EAGLE-3 head (fallback if the 1B draft doesn't fit).
- `--fp8`: FP8 weights (fallback). Use it for both arms being compared.

TPOT is computed from the server's generated-token count, not from streamed chunks, because with speculation one chunk can hold several tokens.

## Run order

On the laptop, from the repo root:

```bash
bash speculativedecoding/gcp/check_setup.sh      # read-only
bash speculativedecoding/gcp/gcp.sh create       # NAT + firewall rule + VM (billing starts)
bash speculativedecoding/gcp/gcp.sh push         # code + data -> ~/sd_bench on the VM
bash speculativedecoding/gcp/gcp.sh ssh
```

On the VM:

```bash
bash ~/sd_bench/vm_setup.sh                       # once, ~15 min
tmux new -s sd
bash ~/sd_bench/plan_ngram.sh 2>&1 | tee -a ~/sd_bench/results/plan_ngram.log
# Ctrl-b d to detach; tmux attach -t sd to come back
```

Back on the laptop:

```bash
bash speculativedecoding/gcp/gcp.sh pull sd-r1   # -> speculativedecoding/results/sd-r1/ (ignored by git)
bash speculativedecoding/gcp/gcp.sh stop         # or delete when finished; a stopped VM still bills its disk
```

The VM stops itself after 4 h of runtime (disk kept; `gcp.sh start` resumes).

Later runs: same sweep with `--repeats 3`, plus `draft1b` (or `eagle3` / `--fp8`) depending on what `draft-fit` shows.
