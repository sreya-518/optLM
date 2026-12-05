#!/bin/bash
# Repeat 2 ONLY of the continuous-batching workstream's ablation share (CPKS 0000 0001 0010 0011 x
# chat/agent x rates 0.5 1 2 4 8 = 40 trials), ON the VM inside tmux (started by: start_sreya_r2.sh full,
# restarted by watch_run.sh). Repeats 0 and 1 run on that workstream's own VM; the report rejects duplicates.
# Team runner, unchanged. Resumable: finished trials are skipped, a cut-off one is redone.
# Results: ~/sd_bench/results/sreya-r2/full/
#
# "=== done" tells watch_run.sh to pull and stop the VM: written on success, and also when the runner
# stops on an error (exit 1) so watch_run doesn't keep rerunning it. A VM stop writes no marker.
set -u
cd ~/optlm
. ~/sd-venv/bin/activate
export PYTHONUNBUFFERED=1
echo "=== full start $(date -u), code $(cat COMMIT)"
REV=$(python -c "import json; print(json.load(open('traffic/data/shared-v1/manifest.json'))['tokenizer_commit'])")
python -c "from huggingface_hub import snapshot_download as s; s('meta-llama/Llama-3.1-8B-Instruct', revision='$REV', allow_patterns=['*.json','*.safetensors','tokenizer*'])"
python -m ablations.run --configs 0000 0001 0010 0011 --repeats 2 --out ~/sd_bench/results/sreya-r2
rc=$?
if (( rc == 0 )); then
  echo "=== done $(date -u): all trials complete"
elif (( rc == 1 )); then
  echo "=== done (FAILED: runner stopped on an error, exit 1) $(date -u); see failure.json in the last attempt"
else
  echo "=== interrupted (exit $rc) $(date -u); rerun resumes"
fi
