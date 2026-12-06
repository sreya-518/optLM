#!/bin/bash
# Ablation pilots ON the VM, inside tmux (started by: start_ablation.sh pilot).
# Team runner, unchanged (ablations/run.py): CPKS 1100 1101 1110 1111, first 20 chat requests /
# 4 agent sessions at rate 1, repeat 0. Inspect these before the full run (ablations/README.md step 3).
# Code: ~/optlm (git archive pushed by start_ablation.sh). Results: ~/sd_bench/results/ablation/pilot/
set -eu
cd ~/optlm
. ~/sd-venv/bin/activate
export PYTHONUNBUFFERED=1
OUT=~/sd_bench/results/ablation
echo "=== pilot start $(date -u), code $(cat COMMIT)"
python -m traffic.bundle verify traffic/data/shared-v1 >/dev/null && echo "bundle verified"
# The ablation pins the gated meta-llama model (not the unsloth copy); needs `hf auth login` on the VM.
REV=$(python -c "import json; print(json.load(open('traffic/data/shared-v1/manifest.json'))['tokenizer_commit'])")
python -c "from huggingface_hub import snapshot_download as s; print(s('meta-llama/Llama-3.1-8B-Instruct', revision='$REV', allow_patterns=['*.json','*.safetensors','tokenizer*']))"
python -m ablations.run --person joshita --pilot --rates 1 --out "$OUT"
echo "=== done $(date -u). On the laptop: GCP_VM_NAME=sd-abl bash speculativedecoding/gcp/gcp.sh pull ablation"
