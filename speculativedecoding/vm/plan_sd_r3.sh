#!/bin/bash
# Run sd-r3 ON the VM, inside tmux (started by: gcp.sh run plan_sd_r3.sh).
#
# N-gram (prompt lookup, 4 tokens, lookup 2-4) vs. spec off under the same team checklist rule as
# sd-r2: rates 0.5, 1, 2, 4, 6, 8, 3 repeats, stop at the first rate failing BOTH configs, prefix
# caching on (reset per trial), shared 26,112-token KV budget for both arms, text + top-2 logprobs at 0.5.
#   s3  n-gram (new)
#   s2  spec off: REUSED from sd-r2 (results/sd-r2/s2-none copied to results/sd-r3/s2-none before the
#       first run, by start_sd_r3.sh). It only runs a catch-up if n-gram passes at a rate spec off never
#       ran. Caveat for the write-up: the two arms are not back-to-back on one host (spec off ran on
#       sd-l4 / sd-l4b during sd-r2); same L4 type, image, vLLM 0.31.0 and KV budget.
# Per repeat: s3, then s2 (catch-up, usually "nothing left"), twice, as in sd-r2.
# Resumable across the VM's 4 h limit: gcp.sh start, then gcp.sh run plan_sd_r3.sh again.
# Results: ~/sd_bench/results/sd-r3/  (pull with: gcp.sh pull sd-r3)
set -u
cd "$(dirname "$0")"
. ~/sd-venv/bin/activate
export VLLM_SERVER_DEV_MODE=1 PYTHONUNBUFFERED=1
[[ -d results/sd-r3/s2-none ]] || { echo "results/sd-r3/s2-none missing: copy sd-r2's spec-off arm first" >&2; exit 1; }
COMMON="--run sd-r3 --gpu L4 --model unsloth/Llama-3.1-8B-Instruct --max-model-len 8192 --rates 0.5 1 2 4 6 8 --text-rates 0.5 --pass-rule point"

for REP in 1 2 3; do
  for PASS in 1 2; do
    echo "=== rep $REP pass $PASS, s3: n-gram $(date -u)"
    python experiments_sd.py session $COMMON --session s3 --config ngram --partner s2-none --reps $REP
    echo "=== rep $REP pass $PASS, s2: spec off catch-up $(date -u)"
    python experiments_sd.py session $COMMON --session s2 --config none --partner s3-ngram --reps $REP
  done
done

echo "=== done $(date -u). On the laptop: bash speculativedecoding/gcp/gcp.sh pull sd-r3"
