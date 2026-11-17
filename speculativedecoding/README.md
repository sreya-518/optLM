# Speculative decoding (Joshita)

Tests **H3**: speculative decoding lowers time per output token (TPOT) at low load, but stops paying off at a lower request rate on agent traffic, where a draft model competes with the KV cache for memory.

Setup matches the rest of the team so results are comparable: Llama 3.1 8B (BF16) on one L4, vLLM, 8192 context, KV cache fixed at **26,112 tokens** (`--kv-cache-memory-bytes 3422552064`), shared-v1 traffic (`traffic/data/shared-v1`) on its frozen BurstGPT arrivals, SLO p99 TTFT ≤ 2 s and p99 TPOT ≤ 100 ms, L4 at $0.71/hr.

It reuses Mikul's harness: `client.py`, `server.py` and `experiments.py` in this folder are **unchanged copies** from `origin/pagedattention` (commit `4c24bba`, `pagedattention/`). Edit them there, not here, and re-copy if Mikul updates them.

## Files

| File | What it does |
|---|---|
| `client.py`, `server.py`, `experiments.py` | Copies of Mikul's load generator, vLLM launcher and trial logic (see above) |
| `experiments_sd.py` | `sweep` (rate grid per config: TTFT, TPOT, acceptance rate, capacity, $/M tokens), `greedy-match` (spec on vs. off outputs at temperature 0), `draft-fit` (does the 1B draft fit beside the 8B model, and how much KV is left) |
| `gcp/check_setup.sh` | Read-only check: billing, APIs, GPU quota, NAT, bucket, running VMs |
| `gcp/setup.sh` | One-time: enables Compute + Storage APIs, creates `gs://coms4995-jg5150-runs`, one Cloud NAT in us-central1 |
| `gcp/create.sh` | Creates the L4 VM `sd-l4` (copy of Mikul's, pointed at project `coms4995-jg5150`, us-central1 only, auto-deleted after 3 h) |
| `gcp/startup.sh` | Runs on the VM: installs vLLM, downloads the models, waits for the bundle, runs its `plan.sh`, uploads results, powers off |
| `gcp/make_bundle.sh` | Packs code + shared-v1 data + a plan into `sd_bench.tar.gz` and uploads it for a run |
| `gcp/plan_ngram.sh` | Run sd-r1: draft-fit, greedy-match, then n-gram vs. none on chat and agent |

## Configs

- `none`: speculation off.
- `ngram`: prompt-lookup speculation, 4 tokens. No extra memory.
- `draft1b`: Llama 3.2 1B as the draft model.
- `eagle3`: EAGLE-3 head (fallback if the 1B draft doesn't fit).
- `--fp8`: FP8 weights (fallback). Use it for both arms being compared.

TPOT is computed from the server's generated-token count, not from streamed chunks, because with speculation one chunk can hold several tokens.

## Run order

```bash
bash speculativedecoding/gcp/check_setup.sh                 # read-only
bash speculativedecoding/gcp/setup.sh                       # once
bash speculativedecoding/gcp/create.sh sd-r1                # starts the VM (billing starts)
bash speculativedecoding/gcp/make_bundle.sh sd-r1 speculativedecoding/gcp/plan_ngram.sh

gsutil cat gs://coms4995-jg5150-runs/runs/sd-r1/STATUS
gsutil cat gs://coms4995-jg5150-runs/runs/sd-r1/run.log | tail -30
gsutil -m cp -r gs://coms4995-jg5150-runs/runs/sd-r1/results speculativedecoding/results/sd-r1
gcloud compute instances delete sd-l4 --zone=<zone> --project=coms4995-jg5150 -q   # when STATUS is DONE or FAILED
```

Later runs: same sweep with `--repeats 3`, plus `draft1b` (or `eagle3` / `--fp8`) depending on what `draft-fit` shows.
