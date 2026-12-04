#!/bin/bash
# A100 pilot (H4): CPKS 1111 on one A100 40 GB, first 20 chat requests / 4 agent sessions at rate 1, ON the VM in
# tmux (started by: start_a100.sh pilot). Checks KV size, speculation and prefix caching before the full run.
# Code: ~/optlm (git archive of origin/main + run_a100.py). Results: ~/sd_bench/results/a100/pilot/
set -eu
cd ~/optlm
. ~/sd-venv/bin/activate
export PYTHONUNBUFFERED=1
OUT=~/sd_bench/results/a100
echo "=== pilot start $(date -u), code $(cat COMMIT)"
python -m traffic.bundle verify traffic/data/shared-v1 >/dev/null && echo "bundle verified"
REV=$(python -c "import json; print(json.load(open('traffic/data/shared-v1/manifest.json'))['tokenizer_commit'])")
python -c "from huggingface_hub import snapshot_download as s; print(s('meta-llama/Llama-3.1-8B-Instruct', revision='$REV', allow_patterns=['*.json','*.safetensors','tokenizer*']))"
python run_a100.py --pilot --rates 1 --out "$OUT"
echo "=== done $(date -u). On the laptop: GCP_VM_NAME=sd-a100 bash speculativedecoding/gcp/gcp.sh pull a100"
