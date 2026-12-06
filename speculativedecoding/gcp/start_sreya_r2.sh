#!/usr/bin/env bash
# Help the continuous-batching workstream: run repeat 2 of its ablation share (CPKS 0000 0001 0010 0011,
# 40 trials) on a SPOT L4 VM "sd-sr2" in project coms4995-jg5150-new. One step per call, so each GCP step is
# approved on its own:
#
#   bash speculativedecoding/gcp/start_sreya_r2.sh create   # VM (spot by default, billing starts) + push + vm_setup
#   (in a separate Terminal) GCP_VM_NAME=sd-sr2 bash speculativedecoding/gcp/gcp.sh ssh ; ~/sd-venv/bin/hf auth login ; exit
#   bash speculativedecoding/gcp/start_sreya_r2.sh env      # push code; print the runner's recorded environment
#   bash speculativedecoding/gcp/start_sreya_r2.sh pilot    # 4 pilots in tmux, wait, pull -> results/sreya-r2/pilot
#   bash speculativedecoding/gcp/start_sreya_r2.sh full     # 40 trials; babysits 4 h stops; pulls and stops VM when done
#   GCP_VM_NAME=sd-sr2 bash speculativedecoding/gcp/teardown.sh vm ; bash speculativedecoding/gcp/teardown.sh nat
#
# Code: origin/main (run `git fetch origin` first), the team runner unchanged. The report needs ONE protocol_id
# across all repeats, and that hashes the runner code AND the environment (vllm, httpx, transformers, torch,
# python, GPU name/driver), so compare `env` with a protocol.json from that workstream's repeat 0 before `full`.
set -euo pipefail
export GCP_VM_NAME=${GCP_VM_NAME:-sd-sr2}
# Moved 2026-12-03 to the project with credit, on spot (the first project ran out after 1 trial).
export GCP_PROJECT_ID=${GCP_PROJECT_ID:-coms4995-jg5150-new}
REF=${REF:-origin/main}
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
GCP() { bash "$ROOT/speculativedecoding/gcp/gcp.sh" "$@"; }
P=(--project=${GCP_PROJECT_ID:-coms4995-jg5150})
zone() { gcloud "${P[@]}" compute instances list --filter="name=$GCP_VM_NAME" --format='value(zone.basename())'; }

push_repo() {
  local dirs=(ablations contbatching prefixcaching traffic) B=$ROOT/speculativedecoding/build
  mkdir -p "$B"
  git -C "$ROOT" archive --format=tar.gz --prefix=optlm/ -o "$B/optlm-sreya-r2.tar.gz" "$REF" "${dirs[@]}"
  local commit; commit=$(git -C "$ROOT" rev-parse "$REF")
  local Z; Z=$(zone)
  gcloud "${P[@]}" compute scp "$B/optlm-sreya-r2.tar.gz" "$GCP_VM_NAME":~/optlm.tar.gz --zone="$Z" --tunnel-through-iap
  gcloud "${P[@]}" compute ssh "$GCP_VM_NAME" --zone="$Z" --tunnel-through-iap --command="rm -rf ~/optlm && \
    tar xzf ~/optlm.tar.gz -C ~ && echo $commit > ~/optlm/COMMIT && echo 'pushed $REF = $commit'" </dev/null
}

# Trials that already finished (pulled to the laptop) go back onto the new VM so the runner skips them.
# Only attempts with a trial.json; a cut-off attempt is left behind and gets redone.
upload_done() {
  local L=$ROOT/speculativedecoding/results/sreya-r2 B=$ROOT/speculativedecoding/build/sreya-r2-done.tar.gz
  local dirs; dirs=$(cd "$L" && find full -name trial.json -exec dirname {} \; | sort)
  [[ -n "$dirs" ]] || { echo "no finished trials to upload"; return 0; }
  echo "uploading finished trials:"; sed 's/^/  /' <<< "$dirs"
  (cd "$L" && tar czf "$B" $dirs)
  gcloud "${P[@]}" compute scp "$B" "$GCP_VM_NAME":~/sreya-r2-done.tar.gz --zone="$(zone)" --tunnel-through-iap
  gcloud "${P[@]}" compute ssh "$GCP_VM_NAME" --zone="$(zone)" --tunnel-through-iap --command='mkdir -p ~/sd_bench/results/sreya-r2 && \
    tar xzf ~/sreya-r2-done.tar.gz -C ~/sd_bench/results/sreya-r2 && find ~/sd_bench/results/sreya-r2/full -name trial.json | wc -l | sed "s/^/trial.json on VM: /"' </dev/null
}

case "${1:-}" in
  create)
    GCP_PROVISIONING=${GCP_PROVISIONING:-SPOT} GCP create   # e.g. GCP_PROVISIONING="SPOT STANDARD"
    for i in 1 2 3 4 5 6; do GCP push && break; echo "push retry $i (IAP can lag after a create)"; sleep 30; done
    GCP setup
    upload_done
    echo "Next: in a separate Terminal, GCP_PROJECT_ID=$GCP_PROJECT_ID GCP_VM_NAME=$GCP_VM_NAME bash speculativedecoding/gcp/gcp.sh ssh  then: ~/sd-venv/bin/hf auth login"
    ;;
  env)
    GCP push; push_repo
    # Sreya's step 1 (pip install -r prefixcaching/requirements.txt), then pin httpx to the version her
    # repeats 0/1 recorded (0.28.1) so all three repeats share one protocol_id; then the recorded environment.
    gcloud "${P[@]}" compute ssh "$GCP_VM_NAME" --zone="$(zone)" --tunnel-through-iap --command="cd ~/optlm && \
      . ~/sd-venv/bin/activate && pip install -q -r prefixcaching/requirements.txt && \
      pip install -q 'httpx==${HTTPX_PIN:-0.28.1}' && \
      "'
      python -m traffic.bundle verify traffic/data/shared-v1 >/dev/null && echo "bundle verified" && \
      python -c "import json; from contbatching import benchmark as cb; print(json.dumps(cb.environment(), indent=1))" && \
      python -m ablations.run --configs 0000 0001 0010 0011 --repeats 2 --dry-run | grep -c "^CPKS=" | sed "s/^/dry-run trials: /"' </dev/null
    ;;
  pilot)
    GCP push; push_repo
    GCP run plan_sreya_r2_pilot.sh
    GCP wait
    GCP pull sreya-r2
    echo "Pilot results: speculativedecoding/results/sreya-r2/pilot/ (VM still running; inspect, then 'full' or stop)"
    ;;
  full)
    GCP push; push_repo
    GCP run plan_sreya_r2.sh
    # ~27 GPU-hours -> ~7 stops at the 4 h cap; watch_run restarts, then pulls and stops the VM.
    RUN=sreya-r2 MAX_RESTARTS=${MAX_RESTARTS:-15} exec bash "$ROOT/speculativedecoding/gcp/watch_run.sh"
    ;;
  *) echo "Usage: $0 {create|env|pilot|full}" >&2; exit 2 ;;
esac
