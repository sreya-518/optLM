#!/usr/bin/env bash
# Babysit a run (RUN=sd-r2 default; plan vm/plan_<run>.sh) on sd-l4b until it finishes, then pull it. Checks every 10 min:
#   plan log has "=== done"      -> gcp.sh pull $RUN, stop the VM, exit 0
#   VM TERMINATED (4h cap/spot)  -> gcp.sh start (retried on stockout), then gcp.sh run $PLAN (resumes)
#   VM RUNNING but tmux gone     -> rerun the plan (it resumes; finished trials are skipped)
# At most MAX_RESTARTS restarts. Never deletes anything.
#   RUN=sd-r3 bash speculativedecoding/gcp/watch_run.sh
set -uo pipefail
export GCP_VM_NAME=${GCP_VM_NAME:-sd-l4b}
RUN=${RUN:-sd-r2}; PLAN=plan_${RUN//-/_}.sh
MAX_RESTARTS=${MAX_RESTARTS:-6}
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
GCP() { bash "$ROOT/speculativedecoding/gcp/gcp.sh" "$@"; }
P=(--project=${GCP_PROJECT_ID:-coms4995-jg5150})
ZONE=$(gcloud "${P[@]}" compute instances list --filter="name=$GCP_VM_NAME" --format='value(zone.basename())')
[[ -n "$ZONE" ]] || { echo "$GCP_VM_NAME not found" >&2; exit 1; }
SSH=(--zone="$ZONE" --tunnel-through-iap)
restarts=0
say() { echo "$(date '+%m-%d %H:%M') $*"; }

remote() { gcloud "${P[@]}" compute ssh "$GCP_VM_NAME" "${SSH[@]}" --command="$1" </dev/null 2>/dev/null; }

run_plan() {  # IAP can lag right after a start; retry
  for i in 1 2 3 4 5 6; do
    out=$(GCP run $PLAN 2>&1 </dev/null)
    if grep -q -E "started $PLAN|already running" <<< "$out"; then say "plan running"; return 0; fi
    sleep 30
  done
  say "could not start the plan: $(tail -n 2 <<< "$out")"; return 1
}

while true; do
  status=$(gcloud "${P[@]}" compute instances describe "$GCP_VM_NAME" --zone="$ZONE" --format='value(status)' 2>/dev/null)
  if [[ "$status" == RUNNING ]]; then
    st=$(remote "tmux has-session -t sd 2>/dev/null && echo RUNNING || echo ENDED; grep -q \"^=== done\" ~/sd_bench/results/${PLAN%.sh}.log && echo DONE; grep -E \"^===|rate\" ~/sd_bench/results/${PLAN%.sh}.log | tail -1")
    if [[ -z "$st" ]]; then say "RUNNING, ssh not answering yet"
    elif grep -q DONE <<< "$st"; then
      say "plan done; pulling"
      GCP pull $RUN </dev/null && GCP stop </dev/null
      say "pulled to speculativedecoding/results/$RUN/ and stopped $GCP_VM_NAME"; exit 0
    elif grep -q ENDED <<< "$st"; then
      say "tmux ended without done: $(tail -n 1 <<< "$st"); rerunning"; run_plan
    else say "$(tail -n 1 <<< "$st" | cut -c1-160)"
    fi
  elif [[ "$status" == TERMINATED ]]; then
    if (( restarts >= MAX_RESTARTS )); then say "stopped again after $restarts restarts; giving up" >&2; exit 1; fi
    say "VM stopped (4h cap or preemption); starting"
    GCP start </dev/null >/dev/null 2>&1   # exit code is unreliable (a start once succeeded but reported failure)
    now=$(gcloud "${P[@]}" compute instances describe "$GCP_VM_NAME" --zone="$ZONE" --format='value(status)' 2>/dev/null)
    if [[ "$now" == RUNNING || "$now" == STAGING || "$now" == PROVISIONING ]]; then
      restarts=$((restarts+1)); say "started (restart $restarts)"; sleep 90; run_plan
    else say "start failed (likely no GPU free in $ZONE); retry in 10 min"
    fi
  else say "VM status: ${status:-unknown}"
  fi
  sleep 600
done
