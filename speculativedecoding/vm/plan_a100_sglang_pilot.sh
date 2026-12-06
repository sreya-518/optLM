#!/bin/bash
# A100 SGLang pilot (H4 engine comparison): CPKS 1111 served by SGLang, first 20 chat requests / 4 agent sessions at
# rate 1, ON the VM in tmux (started by: start_a100_sglang.sh pilot). Checks the shims (token-id prompts, cache flush,
# metric mapping), KV size and speculation counters before the full run.
# Code: ~/optlm (origin/main + run_a100_sglang.py). Harness in ~/sd-venv; SGLang server in ~/sgl-venv.
# Results: ~/sd_bench/results/a100-sglang/pilot/
set -eu
cd ~/optlm
. ~/sd-venv/bin/activate
export PYTHONUNBUFFERED=1
OUT=~/sd_bench/results/a100-sglang
# A changed runner is a new protocol: keep the earlier pilot beside the new one instead of mixing them.
[ -d "$OUT/pilot" ] && mv "$OUT/pilot" "$OUT/pilot-old-$(date -u +%Y%m%dT%H%M%S)"
echo "=== pilot start $(date -u), code $(cat COMMIT)"
python -m traffic.bundle verify traffic/data/shared-v1 >/dev/null && echo "bundle verified"
python run_a100_sglang.py --pilot --rates 1 --out "$OUT"
echo "=== done $(date -u)"
