#!/usr/bin/env bash
# Start sd-r3 (n-gram vs. reused spec off, see vm/plan_sd_r3.sh) on the existing, already set-up sd-l4b.
#   bash speculativedecoding/gcp/start_sd_r3.sh
# start sd-l4b (billing starts) -> push (code + plan; results/ on the VM kept) -> copy
# results/sd-r2/s2-none to results/sd-r3/s2-none on the VM (once) -> run plan_sd_r3.sh in tmux.
# Then: RUN=sd-r3 bash speculativedecoding/gcp/watch_run.sh
set -euo pipefail
export GCP_VM_NAME=${GCP_VM_NAME:-sd-l4b}
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
GCP() { bash "$ROOT/speculativedecoding/gcp/gcp.sh" "$@"; }
P=(--project=coms4995-jg5150)
ZONE=$(gcloud "${P[@]}" compute instances list --filter="name=$GCP_VM_NAME" --format='value(zone.basename())')
[[ -n "$ZONE" ]] || { echo "$GCP_VM_NAME not found" >&2; exit 1; }

GCP start || true   # exit code is unreliable; check the real status
st=$(gcloud "${P[@]}" compute instances describe "$GCP_VM_NAME" --zone="$ZONE" --format='value(status)')
[[ "$st" == RUNNING ]] || { echo "$GCP_VM_NAME is $st (no L4 free in $ZONE?)" >&2; exit 1; }

for i in 1 2 3 4 5 6; do GCP push && break; echo "push retry $i (IAP can lag after a start)"; sleep 30; done
gcloud "${P[@]}" compute ssh "$GCP_VM_NAME" --zone="$ZONE" --tunnel-through-iap --command='set -e
  cd ~/sd_bench/results
  if [ ! -d sd-r3/s2-none ]; then mkdir -p sd-r3 && cp -a sd-r2/s2-none sd-r3/ && echo "copied sd-r2/s2-none -> sd-r3/s2-none"; fi
  for f in sd-r3/*/rep*/trials.jsonl; do echo "$f: $(wc -l <"$f") trials"; done' </dev/null
GCP run plan_sd_r3.sh
