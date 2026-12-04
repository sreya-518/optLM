#!/bin/bash
# A100 full run (H4): CPKS 1111 x chat/agent x rates 0.5-8 x repeats 0 1 2 = 30 trials on one A100 40 GB, ON the VM
# in tmux (started by: start_a100.sh full, restarted by watch_run.sh after 4 h stops / spot preemptions).
# Resumable: finished trials are skipped, a cut-off one is redone. Results: ~/sd_bench/results/a100/full/
# "=== done" (success or runner error) tells watch_run.sh to pull and stop the VM; a VM stop writes no marker.
set -u
cd ~/optlm
. ~/sd-venv/bin/activate
export PYTHONUNBUFFERED=1
echo "=== full start $(date -u), code $(cat COMMIT)"
REV=$(python -c "import json; print(json.load(open('traffic/data/shared-v1/manifest.json'))['tokenizer_commit'])")
python -c "from huggingface_hub import snapshot_download as s; s('meta-llama/Llama-3.1-8B-Instruct', revision='$REV', allow_patterns=['*.json','*.safetensors','tokenizer*'])"
python run_a100.py --repeats 0 1 2 --out ~/sd_bench/results/a100
rc=$?
if (( rc == 0 )); then
  echo "=== done $(date -u): all trials complete"
elif (( rc == 1 )); then
  echo "=== done (FAILED: runner stopped on an error, exit 1) $(date -u); see failure.json in the last attempt"
else
  echo "=== interrupted (exit $rc) $(date -u); rerun resumes"
fi
