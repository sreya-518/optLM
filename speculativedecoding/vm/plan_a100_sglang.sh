#!/bin/bash
# A100 SGLang full run: CPKS 1111 served by SGLang, both workloads x rates 0.5-8 x repeats 0-2 (30 trials), ON the VM
# in tmux (started by: start_a100_sglang.sh full). Rerunning resumes: completed valid trials are skipped.
set -u
cd ~/optlm
. ~/sd-venv/bin/activate
export PYTHONUNBUFFERED=1
echo "=== full start $(date -u), code $(cat COMMIT)"
python run_a100_sglang.py --repeats 0 1 2 --out ~/sd_bench/results/a100-sglang
rc=$?
if (( rc == 0 )); then
  echo "=== done $(date -u): all trials complete"
elif (( rc == 1 )); then
  echo "=== done (FAILED: runner stopped on an error, exit 1) $(date -u); see failure.json in the last attempt"
else
  echo "=== interrupted (exit $rc) $(date -u); rerun resumes"
fi
