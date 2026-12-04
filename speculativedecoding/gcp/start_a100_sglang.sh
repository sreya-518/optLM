#!/usr/bin/env bash
# H4 engine comparison: SGLang with everything on (CPKS 1111) on the same spot A100 VM "sd-a100" in project
# coms4995-jg5150, after the vLLM run (start_a100.sh). Runner: speculativedecoding/a100/run_a100_sglang.py; SGLang is
# installed in ~/sgl-venv by gcp/sgl_install.sh. One step per call, so each GCP step is approved on its own:
#
#   GCP_PROJECT_ID=coms4995-jg5150 bash speculativedecoding/gcp/start_a100_sglang.sh start   # start the stopped VM
#   GCP_PROJECT_ID=coms4995-jg5150 bash speculativedecoding/gcp/start_a100_sglang.sh env     # push; dry run (30 trials)
#   GCP_PROJECT_ID=coms4995-jg5150 bash speculativedecoding/gcp/start_a100_sglang.sh pilot   # 2 pilots, wait, pull
#   GCP_PROJECT_ID=coms4995-jg5150 bash speculativedecoding/gcp/start_a100_sglang.sh full    # 30 trials; watcher pulls + stops VM
#   GCP_PROJECT_ID=coms4995-jg5150 GCP_VM_NAME=sd-a100 bash speculativedecoding/gcp/teardown.sh vm ; ... teardown.sh nat
# Results: speculativedecoding/results/a100-sglang/{pilot,full}
set -euo pipefail
export GCP_VM_NAME=${GCP_VM_NAME:-sd-a100}
export GCP_PROJECT_ID=${GCP_PROJECT_ID:?set GCP_PROJECT_ID (coms4995-jg5150 for sd-a100)}
REF=${REF:-origin/main}
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
GCP() { bash "$ROOT/speculativedecoding/gcp/gcp.sh" "$@"; }
P=(--project="$GCP_PROJECT_ID")
zone() { gcloud "${P[@]}" compute instances list --filter="name=$GCP_VM_NAME" --format='value(zone.basename())'; }
ssh_vm() { gcloud "${P[@]}" compute ssh "$GCP_VM_NAME" --zone="$(zone)" --tunnel-through-iap --command="$1" </dev/null; }

push_repo() {  # team code from $REF (unchanged) + this branch's A100 runners at the code root
  # Replacing ~/optlm under a running plan (the vLLM run reads traffic/ every trial) would break it.
  if ssh_vm 'tmux has-session -t sd 2>/dev/null' 2>/dev/null; then
    echo "a plan is still running in tmux 'sd' on $GCP_VM_NAME; wait for it to finish" >&2; exit 1
  fi
  local dirs=(ablations contbatching prefixcaching traffic) B=$ROOT/speculativedecoding/build
  mkdir -p "$B"
  git -C "$ROOT" archive --format=tar --prefix=optlm/ -o "$B/optlm-a100-sglang.tar" "$REF" "${dirs[@]}"
  tar rf "$B/optlm-a100-sglang.tar" -C "$ROOT/speculativedecoding/a100" -s ',^,optlm/,' run_a100.py run_a100_sglang.py
  gzip -f "$B/optlm-a100-sglang.tar"
  local commit; commit=$(git -C "$ROOT" rev-parse "$REF")
  gcloud "${P[@]}" compute scp "$B/optlm-a100-sglang.tar.gz" "$GCP_VM_NAME":~/optlm.tar.gz --zone="$(zone)" --tunnel-through-iap
  ssh_vm "rm -rf ~/optlm && tar xzf ~/optlm.tar.gz -C ~ && echo $commit > ~/optlm/COMMIT && echo 'pushed $REF = $commit + A100 runners'"
}

case "${1:-}" in
  start) GCP start ;;
  env)
    push_repo; GCP push
    ssh_vm 'cd ~/optlm && . ~/sd-venv/bin/activate && ~/sgl-venv/bin/python -c "import sglang; print(\"sglang\", sglang.__version__)" &&
      python run_a100_sglang.py --repeats 0 1 2 --dry-run --out /tmp/sgl-dry | tee /tmp/sgl-dry.txt | grep -c "^CPKS=" | sed "s/^/dry-run trials: /" && sed -n 2p /tmp/sgl-dry.txt'
    ;;
  pilot)
    push_repo; GCP push
    GCP run plan_a100_sglang_pilot.sh
    # gcp.sh wait matches "=== done" in ANY plan log (the vLLM logs already have it), so wait on this plan's log only.
    until ssh_vm 'grep -q "^=== done" ~/sd_bench/results/plan_a100_sglang_pilot.log || ! tmux has-session -t sd 2>/dev/null' 2>/dev/null; do sleep 60; done
    GCP pull a100-sglang
    echo "Pilot results: speculativedecoding/results/a100-sglang/pilot/ (VM still running; inspect, then 'full' or stop)"
    ;;
  full)
    push_repo; GCP push
    GCP run plan_a100_sglang.sh
    RUN=a100-sglang MAX_RESTARTS=${MAX_RESTARTS:-20} exec bash "$ROOT/speculativedecoding/gcp/watch_run.sh"
    ;;
  *) echo "Usage: $0 {start|env|pilot|full}" >&2; exit 2 ;;
esac
