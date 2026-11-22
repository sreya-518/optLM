#!/bin/bash
# Run sd-r1 ON the VM, inside tmux so it survives SSH disconnects:
#   tmux new -s sd
#   bash ~/sd_bench/plan_ngram.sh 2>&1 | tee -a ~/sd_bench/results/plan_ngram.log
# (detach: Ctrl-b d; reattach: tmux attach -t sd)
#
# First speculative-decoding run: n-gram speculation vs. none, 1 repeat, ~2 h (VM stops itself at 4 h).
# Same setup as the team: Llama 3.1 8B, 8192 context, KV fixed at 26,112 tokens
# (--kv-cache-memory-bytes 3422552064), shared-v1 traffic on its frozen arrivals,
# SLO p99 TTFT <= 2 s and p99 TPOT <= 100 ms. Cheapest / most important steps first.
# Each step runs even if an earlier one fails; results go to ~/sd_bench/results/.
set -u
cd "$(dirname "$0")"
. ~/sd-venv/bin/activate
export VLLM_SERVER_DEV_MODE=1 PYTHONUNBUFFERED=1   # dev mode enables /reset_prefix_cache between trials
mkdir -p results
COMMON="--gpu L4 --model unsloth/Llama-3.1-8B-Instruct --max-model-len 8192 --arrivals data/arrivals.json --trial-seconds 120"

echo "=== 1. does the 1B draft fit next to the 8B model? (evidence for H3) $(date -u)"
python experiments_sd.py draft-fit $COMMON --configs draft1b

echo "=== 2. greedy-match: spec decoding must not change temperature-0 outputs $(date -u)"
python experiments_sd.py greedy-match $COMMON --configs ngram --n 50

echo "=== 3. chat: none vs ngram (Mikul's paged chat capacity was 4 req/s) $(date -u)"
python experiments_sd.py sweep $COMMON --workload chat --configs none ngram --n 60 --rates 0.5 1 2 4 6

echo "=== 4. agent: none vs ngram (Mikul's agent capacity was ~0.19 sessions/s, TPOT-limited) $(date -u)"
python experiments_sd.py sweep $COMMON --workload agent --configs none ngram --n 30 --rates 0.0625 0.125 0.25 0.5

echo "=== done $(date -u). On the laptop: bash speculativedecoding/gcp/gcp.sh pull sd-r1"
