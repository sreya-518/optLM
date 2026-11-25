#!/bin/bash
# Run sd-r2 ON the VM, inside tmux (started by: gcp.sh run plan_sd_r2.sh).
#
# Spec on (1B draft) vs. spec off, chat and agent, prefix caching ON, following the team
# checklist (post-alignment; details in experiments_sd.py's docstring):
#   rates 0.5, 1, 2, 4, 6, 8 (req/s chat, sessions/s agent), 3 repeats each;
#   stop going up at the first rate that fails BOTH configs; whole workload per trial;
#   prefix cache reset before every trial; /metrics scraped before and after every trial;
#   output text + top-2 logprobs saved only at 0.5 (greedy-match), in outputs.jsonl (local only).
#   s1  spec on, 1B draft (all remaining memory, ~10,496 KV tokens; can't fit the shared budget)
#   s2  spec off (shared 26,112-token KV budget)
# Per repeat: s1, then s2 (reads s1's verdicts and keeps going until both fail), then s1 again as
# a catch-up (starts a server only if s2 went higher than s1), then s2 again (normally a no-op).
# Every rep runs 0.5 on both configs: spec-off rep 1 vs rep 2 at 0.5 is the greedy-match noise
# floor; spec-on vs spec-off at 0.5 is the match rate.
#
# Expected length ~9-10 h, longer than the VM's 4 h limit. The plan is resumable: when the VM
# stops, `gcp.sh start` then `gcp.sh run plan_sd_r2.sh` again; finished trials are skipped and an
# interrupted trial reruns.
# Results: ~/sd_bench/results/sd-r2/  (pull with: gcp.sh pull sd-r2; then export_logs.py before pushing)
set -u
cd "$(dirname "$0")"
. ~/sd-venv/bin/activate
export VLLM_SERVER_DEV_MODE=1 PYTHONUNBUFFERED=1   # dev mode enables /reset_prefix_cache between trials
COMMON="--run sd-r2 --gpu L4 --model unsloth/Llama-3.1-8B-Instruct --max-model-len 8192 --rates 0.5 1 2 4 6 8 --text-rates 0.5 --pass-rule point"

for REP in 1 2 3; do
  for PASS in 1 2; do
    echo "=== rep $REP pass $PASS, s1: spec on (1B draft) $(date -u)"
    python experiments_sd.py session $COMMON --session s1 --config draft1b --partner s2-none --reps $REP
    echo "=== rep $REP pass $PASS, s2: spec off $(date -u)"
    python experiments_sd.py session $COMMON --session s2 --config none --partner s1-draft1b --reps $REP
  done
done

echo "=== done $(date -u). On the laptop: bash speculativedecoding/gcp/gcp.sh pull sd-r2"
