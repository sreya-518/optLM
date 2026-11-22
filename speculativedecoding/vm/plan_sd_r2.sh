#!/bin/bash
# Run sd-r2 ON the VM, inside tmux (started by: gcp.sh run plan_sd_r2.sh).
#
# Two server sessions, both workloads, the abstract's 5 rates (0.5, 1, 2, 4, 8):
#   s1  spec on, 1B draft (all remaining memory, ~10,496 KV tokens; can't fit the shared budget)
#   s2  spec off (shared 26,112-token KV budget)
# Each session: rep 1 at all 5 rates (crossover); reps 2-3 only at rates that met the SLO in rep 1
# (error bars on cost). Spec-off rep 2 includes 0.5, so spec-off rep 1 vs rep 2 at 0.5 is the
# greedy-match noise floor; spec-on vs spec-off rep 1 at 0.5 is the match rate.
# Every request is logged (text, tokens, top-2 logprobs, timestamps); see experiments_sd.py.
# Trials: >= 2 min of arrivals, chat >= 60 requests (cap 480), agent >= 30 sessions (cap 60).
# 20 warm-up requests per workload per server, excluded (abstract protocol).
# Results: ~/sd_bench/results/sd-r2/  (pull with: gcp.sh pull sd-r2)
set -u
cd "$(dirname "$0")"
. ~/sd-venv/bin/activate
export VLLM_SERVER_DEV_MODE=1 PYTHONUNBUFFERED=1   # dev mode enables /reset_prefix_cache between trials
COMMON="--run sd-r2 --gpu L4 --model unsloth/Llama-3.1-8B-Instruct --max-model-len 8192 --rates 0.5 1 2 4 8 --reps 3"

echo "=== s1: spec on (1B draft) $(date -u)"
python experiments_sd.py session $COMMON --session s1 --config draft1b

echo "=== s2: spec off $(date -u)"
python experiments_sd.py session $COMMON --session s2 --config none

echo "=== done $(date -u). On the laptop: bash speculativedecoding/gcp/gcp.sh pull sd-r2"
