#!/usr/bin/env bash
# H4: vLLM with everything on (CPKS 1111) on one A100 40 GB (a2-highgpu-1g), spot, VM "sd-a100" in project
# coms4995-jg5150-new. Runner: speculativedecoding/a100/run_a100.py (wraps the team runner; A100 KV = its own
# memory, price $3.67/h). One step per call, so each GCP step is approved on its own:
#
#   bash speculativedecoding/gcp/start_a100.sh create   # spot A100 VM (billing starts) + push + vm_setup
#   (in a separate Terminal) GCP_PROJECT_ID=coms4995-jg5150-new GCP_VM_NAME=sd-a100 bash speculativedecoding/gcp/gcp.sh ssh
#        then: ~/sd-venv/bin/hf auth login ; exit
#   bash speculativedecoding/gcp/start_a100.sh env      # push code; print recorded environment + dry run (30 trials)
#   bash speculativedecoding/gcp/start_a100.sh pilot    # 2 pilots in tmux, wait, pull -> results/a100/pilot
#   bash speculativedecoding/gcp/start_a100.sh full     # 30 trials; watcher restarts after stops; pulls + stops VM
#   GCP_PROJECT_ID=coms4995-jg5150-new GCP_VM_NAME=sd-a100 bash speculativedecoding/gcp/teardown.sh vm
set -euo pipefail
export GCP_VM_NAME=${GCP_VM_NAME:-sd-a100}
export GCP_PROJECT_ID=${GCP_PROJECT_ID:-coms4995-jg5150-new}
export GCP_MACHINE_TYPE=a2-highgpu-1g
# Zones that offer a2-highgpu-1g (A100 40 GB). Each region's zones next to each other (gcp.sh drops unused NATs).
export GCP_ZONES=${GCP_ZONES:-"us-central1-a us-central1-b us-central1-c us-central1-f us-east1-b us-west1-b us-west3-b us-west4-b europe-west4-a europe-west4-b asia-southeast1-b asia-southeast1-c asia-northeast3-a asia-northeast3-b"}
REF=${REF:-origin/main}
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
GCP() { bash "$ROOT/speculativedecoding/gcp/gcp.sh" "$@"; }
P=(--project="$GCP_PROJECT_ID")
zone() { gcloud "${P[@]}" compute instances list --filter="name=$GCP_VM_NAME" --format='value(zone.basename())'; }

push_repo() {  # team code from $REF (unchanged) + this branch's run_a100.py at the code root
  local dirs=(ablations contbatching prefixcaching traffic) B=$ROOT/speculativedecoding/build
  mkdir -p "$B"
  git -C "$ROOT" archive --format=tar --prefix=optlm/ -o "$B/optlm-a100.tar" "$REF" "${dirs[@]}"
  tar rf "$B/optlm-a100.tar" -C "$ROOT/speculativedecoding/a100" -s ',^,optlm/,' run_a100.py
  gzip -f "$B/optlm-a100.tar"
  local commit; commit=$(git -C "$ROOT" rev-parse "$REF")
  local Z; Z=$(zone)
  gcloud "${P[@]}" compute scp "$B/optlm-a100.tar.gz" "$GCP_VM_NAME":~/optlm.tar.gz --zone="$Z" --tunnel-through-iap
  gcloud "${P[@]}" compute ssh "$GCP_VM_NAME" --zone="$Z" --tunnel-through-iap --command="rm -rf ~/optlm && \
    tar xzf ~/optlm.tar.gz -C ~ && echo $commit > ~/optlm/COMMIT && echo 'pushed $REF = $commit + run_a100.py'" </dev/null
}

case "${1:-}" in
  create)
    GCP_PROVISIONING=${GCP_PROVISIONING:-SPOT} GCP create   # e.g. GCP_PROVISIONING="SPOT STANDARD"
    for i in 1 2 3 4 5 6; do GCP push && break; echo "push retry $i (IAP can lag after a create)"; sleep 30; done
    GCP setup
    echo "Next: in a separate Terminal, GCP_PROJECT_ID=$GCP_PROJECT_ID GCP_VM_NAME=$GCP_VM_NAME bash speculativedecoding/gcp/gcp.sh ssh  then: ~/sd-venv/bin/hf auth login"
    ;;
  env)
    GCP push; push_repo
    gcloud "${P[@]}" compute ssh "$GCP_VM_NAME" --zone="$(zone)" --tunnel-through-iap --command='cd ~/optlm && \
      . ~/sd-venv/bin/activate && pip install -q -r prefixcaching/requirements.txt && \
      python -m traffic.bundle verify traffic/data/shared-v1 >/dev/null && echo "bundle verified" && \
      python -c "import json; from contbatching import benchmark as cb; print(json.dumps(cb.environment(), indent=1))" && \
      python run_a100.py --repeats 0 1 2 --dry-run --out /tmp/a100-dry | grep -c "^CPKS=" | sed "s/^/dry-run trials: /"' </dev/null
    ;;
  pilot)
    GCP push; push_repo
    GCP run plan_a100_pilot.sh
    GCP wait
    GCP pull a100
    echo "Pilot results: speculativedecoding/results/a100/pilot/ (VM still running; inspect, then 'full' or stop)"
    ;;
  full)
    GCP push; push_repo
    GCP run plan_a100.sh
    RUN=a100 MAX_RESTARTS=${MAX_RESTARTS:-20} exec bash "$ROOT/speculativedecoding/gcp/watch_run.sh"
    ;;
  *) echo "Usage: $0 {create|env|pilot|full}" >&2; exit 2 ;;
esac
