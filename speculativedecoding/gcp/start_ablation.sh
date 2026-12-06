#!/usr/bin/env bash
# Joshita's share of the four-factor ablation (ablations/README.md): CPKS 1100 1101 1110 1111 on a
# new STANDARD L4 VM "sd-abl". One step per call, so each GCP step is approved on its own:
#
#   bash speculativedecoding/gcp/start_ablation.sh create   # VM (standard only, billing starts) + push + vm_setup
#   bash speculativedecoding/gcp/gcp.sh ssh                 # (GCP_VM_NAME=sd-abl) YOU run: hf auth login; exit
#   bash speculativedecoding/gcp/start_ablation.sh push     # repo code + shared-v1 -> ~/optlm on the VM
#   bash speculativedecoding/gcp/start_ablation.sh pilot    # 4 pilots in tmux, wait, pull -> results/ablation/pilot
#   bash speculativedecoding/gcp/start_ablation.sh full     # 120 trials; babysits 4 h stops; pulls and stops VM when done
#   GCP_VM_NAME=sd-abl bash speculativedecoding/gcp/teardown.sh vm ; ... teardown.sh nat
#
# Laptop results: speculativedecoding/results/ablation/{pilot,full}/ (git-ignored; the only copy after teardown).
# Report: python -m ablations.report speculativedecoding/results/ablation/full --out ablations/reports/joshita
set -euo pipefail
export GCP_VM_NAME=${GCP_VM_NAME:-sd-abl}
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
GCP() { bash "$ROOT/speculativedecoding/gcp/gcp.sh" "$@"; }
P=(--project=coms4995-jg5150)
zone() { gcloud "${P[@]}" compute instances list --filter="name=$GCP_VM_NAME" --format='value(zone.basename())'; }

push_repo() {
  # Exactly the committed code (the runner hashes its files into the protocol id), plus the commit id.
  local dirs=(ablations contbatching prefixcaching traffic) B=$ROOT/speculativedecoding/build
  git -C "$ROOT" diff --quiet HEAD -- "${dirs[@]}" || { echo "uncommitted changes in ${dirs[*]}; commit or stash first" >&2; exit 1; }
  mkdir -p "$B"
  git -C "$ROOT" archive --format=tar.gz --prefix=optlm/ -o "$B/optlm.tar.gz" HEAD "${dirs[@]}"
  local commit; commit=$(git -C "$ROOT" rev-parse HEAD)
  local Z; Z=$(zone)
  gcloud "${P[@]}" compute scp "$B/optlm.tar.gz" "$GCP_VM_NAME":~/ --zone="$Z" --tunnel-through-iap
  gcloud "${P[@]}" compute ssh "$GCP_VM_NAME" --zone="$Z" --tunnel-through-iap --command="rm -rf ~/optlm && \
    tar xzf ~/optlm.tar.gz -C ~ && echo $commit > ~/optlm/COMMIT && echo 'pushed commit $commit' && ls ~/optlm" </dev/null
}

case "${1:-}" in
  create)
    GCP_PROVISIONING=STANDARD GCP create
    for i in 1 2 3 4 5 6; do GCP push && break; echo "push retry $i (IAP can lag after a create)"; sleep 30; done
    GCP setup
    echo "Next: GCP_VM_NAME=$GCP_VM_NAME bash speculativedecoding/gcp/gcp.sh ssh   then run: hf auth login"
    ;;
  push)
    GCP push        # plans (vm/*.sh) -> ~/sd_bench
    push_repo
    ;;
  pilot)
    GCP push; push_repo
    GCP run plan_ablation_pilot.sh
    GCP wait
    GCP pull ablation
    echo "Pilot results: speculativedecoding/results/ablation/pilot/ (VM still running; inspect, then 'full' or stop)"
    ;;
  full)
    GCP push; push_repo
    GCP run plan_ablation.sh
    # 120 trials ~ 25-35 h, so ~8-9 stops at the 4 h cap; watch_run restarts, then pulls and stops the VM.
    RUN=ablation MAX_RESTARTS=${MAX_RESTARTS:-15} exec bash "$ROOT/speculativedecoding/gcp/watch_run.sh"
    ;;
  *) echo "Usage: $0 {create|push|pilot|full}" >&2; exit 2 ;;
esac
