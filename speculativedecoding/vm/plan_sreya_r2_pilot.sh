#!/bin/bash
# Pilot for the continuous-batching workstream's repeat 2 (CPKS 0000 0001 0010 0011), ON the VM in tmux
# (started by: start_sreya_r2.sh pilot). Team runner, unchanged, as in that workstream's instructions
# (step 3): first 20 chat requests / 4 agent sessions at rate 1. Checks the C-off / P-off switches here.
# Code: ~/optlm (git archive of origin/main). Results: ~/sd_bench/results/sreya-r2/pilot/
set -eu
cd ~/optlm
. ~/sd-venv/bin/activate
export PYTHONUNBUFFERED=1
OUT=~/sd_bench/results/sreya-r2
echo "=== pilot start $(date -u), code $(cat COMMIT)"
python -m traffic.bundle verify traffic/data/shared-v1 >/dev/null && echo "bundle verified"
# Gated meta-llama model pinned by the bundle; needs `hf auth login` on the VM.
REV=$(python -c "import json; print(json.load(open('traffic/data/shared-v1/manifest.json'))['tokenizer_commit'])")
python -c "from huggingface_hub import snapshot_download as s; print(s('meta-llama/Llama-3.1-8B-Instruct', revision='$REV', allow_patterns=['*.json','*.safetensors','tokenizer*']))"
python -m ablations.run --configs 0000 0001 0010 0011 --pilot --rates 1 --out "$OUT"
echo "=== done $(date -u). On the laptop: GCP_VM_NAME=sd-sr2 bash speculativedecoding/gcp/gcp.sh pull sreya-r2"
