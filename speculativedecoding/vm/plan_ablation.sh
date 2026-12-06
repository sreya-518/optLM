#!/bin/bash
# Full ablation ON the VM, inside tmux (started by: start_ablation.sh full, restarted by watch_run.sh).
# Team runner, unchanged: CPKS 1100 1101 1110 1111 x chat/agent x rates 0.5 1 2 4 8 x repeats 0 1 2
# (120 trials). Resumable: rerunning skips completed valid trials, so the VM's 4 h stop only costs
# the trial in progress. Results: ~/sd_bench/results/ablation/full/
#
# "=== done" tells watch_run.sh to pull and stop the VM. It is written on success, and also when the
# runner itself stops on an error (exit 1): the README says to fix the cause before retrying, so
# watch_run must not keep rerunning it. A VM stop kills the runner by signal, which writes no marker.
set -u
cd ~/optlm
. ~/sd-venv/bin/activate
export PYTHONUNBUFFERED=1
echo "=== full start $(date -u), code $(cat COMMIT)"
python -m ablations.run --person joshita --out ~/sd_bench/results/ablation
rc=$?
if (( rc == 0 )); then
  echo "=== done $(date -u): all trials complete"
elif (( rc == 1 )); then
  echo "=== done (FAILED: runner stopped on an error, exit 1) $(date -u); see failure.json in the last attempt"
else
  echo "=== interrupted (exit $rc) $(date -u); rerun resumes"
fi
