#!/usr/bin/env bash
# Resume sd-r2 on a NEW L4 VM in any zone (sd-l4's zone is out of L4s). No snapshot is used.
#   bash speculativedecoding/gcp/resume_sd_r2.sh
# 1. gcp.sh create sd-l4b (tries every zone in gcp.sh's list; billing starts)  2. push + setup
# 3. upload the partial trials pulled by pull_disk.sh (speculativedecoding/results/sd-r2/{s1-draft1b,s2-none})
#    to ~/sd_bench/results/sd-r2/ ; experiments_sd.py skips finished trials and reruns the interrupted one
# 4. start plan_sd_r2.sh in tmux.  Then: GCP_VM_NAME=sd-l4b gcp.sh wait / pull sd-r2.
# The sd-l4 host's plan log and provenance are renamed *.sd-l4.* locally first, so a later pull of the
# new VM's files doesn't overwrite them (the run spans two L4 hosts; both are recorded).
set -euo pipefail
export GCP_VM_NAME=${GCP_VM_NAME:-sd-l4b}
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
R=$ROOT/speculativedecoding/results/sd-r2
GCP() { bash "$ROOT/speculativedecoding/gcp/gcp.sh" "$@"; }
[[ -d "$R/s1-draft1b" && -d "$R/s2-none" ]] || { echo "no partial sd-r2 in $R; run pull_disk.sh first" >&2; exit 1; }

for f in plan_sd_r2.log gpu.txt server-environment.txt; do
  if [[ -f "$R/$f" ]]; then mv "$R/$f" "$R/${f%.*}.sd-l4.${f##*.}"; fi
done

GCP create
ZONE=$(gcloud --project=coms4995-jg5150 compute instances list --filter="name=$GCP_VM_NAME" --format='value(zone.basename())')
[[ -n "$ZONE" ]] || { echo "$GCP_VM_NAME was not created" >&2; exit 1; }
echo "=== $GCP_VM_NAME is in $ZONE"
GCP push
GCP setup

TGZ=$(mktemp -t sd-r2-partial).tgz; trap 'rm -f "$TGZ"' EXIT
tar -C "$ROOT/speculativedecoding/results" -czf "$TGZ" sd-r2/s1-draft1b sd-r2/s2-none
SSH=(--project=coms4995-jg5150 --zone="$ZONE" --tunnel-through-iap)
gcloud compute scp "$TGZ" "$GCP_VM_NAME":~/sd-r2-partial.tgz "${SSH[@]}"
gcloud compute ssh "$GCP_VM_NAME" "${SSH[@]}" --command='set -e; mkdir -p ~/sd_bench/results &&
  tar xzf ~/sd-r2-partial.tgz -C ~/sd_bench/results && rm ~/sd-r2-partial.tgz &&
  for f in ~/sd_bench/results/sd-r2/*/rep*/trials.jsonl; do echo "$f: $(wc -l <"$f") trials"; done'

GCP run plan_sd_r2.sh
echo "=== started. Watch: GCP_VM_NAME=$GCP_VM_NAME bash speculativedecoding/gcp/gcp.sh wait"
