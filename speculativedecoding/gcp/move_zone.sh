#!/usr/bin/env bash
# Move the stopped sd-l4 VM to a zone that has an L4 free (its own zone is out of L4s, so it can't restart).
#   bash speculativedecoding/gcp/move_zone.sh            # snapshot sd-l4's disk, then create sd-l4b from it
# GCP can't report L4 capacity ahead of time; trying to create the VM is the check. Zones are tried in
# gcp.sh's order (standard first, then spot), skipping the old VM's zone. The new boot disk is a full copy:
# vLLM, the models and results/ are already on it, so no push/setup is needed; then run with
#   GCP_VM_NAME=sd-l4b bash speculativedecoding/gcp/gcp.sh pull sd-r2 / run plan_sd_r2.sh
# Retry with the same snapshot: SNAPSHOT=<name>; spot only: PROVISIONING=SPOT.
# The old VM, its disk and the snapshot are kept; delete them once sd-l4b works and results are pulled:
#   gcloud compute instances delete sd-l4 --zone=<old zone>;  gcloud compute snapshots delete <snapshot>
set -euo pipefail
P=coms4995-jg5150
OLD=${OLD_VM:-sd-l4}
NEW=${NEW_VM:-sd-l4b}
G=(gcloud --project=$P)
ZONES=${GCP_ZONES:-"us-east4-a us-east4-c us-west4-a us-west4-c us-central1-a us-central1-b us-central1-c us-east1-b us-east1-c us-east1-d us-west1-a us-west1-b europe-west4-a europe-west4-b europe-west4-c europe-west1-b europe-west1-c"}

OLD_ZONE=$("${G[@]}" compute instances list --filter="name=$OLD" --format='value(zone.basename())')
[[ -n "$OLD_ZONE" ]] || { echo "$OLD not found" >&2; exit 1; }
[[ -z $("${G[@]}" compute instances list --filter="name=$NEW" --format='value(name)') ]] || { echo "$NEW already exists" >&2; exit 1; }
STATUS=$("${G[@]}" compute instances describe $OLD --zone=$OLD_ZONE --format='value(status)')
[[ "$STATUS" == TERMINATED ]] || { echo "$OLD is $STATUS; stop it first so the snapshot is consistent" >&2; exit 1; }
DISK=$("${G[@]}" compute instances describe $OLD --zone=$OLD_ZONE --format='value(disks[0].source.basename())')

SNAP=${SNAPSHOT:-$OLD-move-$(date -u +%Y%m%d-%H%M)}
if [[ -z $("${G[@]}" compute snapshots list --filter="name=$SNAP" --format='value(name)') ]]; then
  echo "snapshotting $DISK ($OLD_ZONE) -> $SNAP"
  "${G[@]}" compute disks snapshot $DISK --zone=$OLD_ZONE --snapshot-names=$SNAP
fi
[[ $("${G[@]}" compute snapshots describe $SNAP --format='value(status)') == READY ]] || { echo "snapshot $SNAP not READY" >&2; exit 1; }
echo "snapshot $SNAP READY"

prepare_region() {  # same as gcp.sh: NAT + Private Google Access, once per region
  local region=$1
  if [[ -z $("${G[@]}" compute routers list --regions="$region" --filter='name=nat-r' --format='value(name)') ]]; then
    "${G[@]}" compute routers create nat-r --network=default --region="$region"
  fi
  if ! "${G[@]}" compute routers nats list --router=nat-r --region="$region" --format='value(name)' | grep -Fxq nat-c; then
    "${G[@]}" compute routers nats create nat-c --router=nat-r --region="$region" \
      --auto-allocate-nat-external-ips --nat-all-subnet-ip-ranges
  fi
  "${G[@]}" compute networks subnets update default --region="$region" --enable-private-ip-google-access
}

err=$(mktemp); trap 'rm -f "$err"' EXIT
prepared=" "
for provisioning in ${PROVISIONING:-STANDARD SPOT}; do
  for zone in $ZONES; do
    [[ "$zone" == "$OLD_ZONE" ]] && continue
    region=${zone%-*}
    if [[ "$prepared" != *" $region "* ]]; then prepare_region "$region" >/dev/null 2>&1 || prepare_region "$region"; prepared+="$region "; fi
    echo "Trying $provisioning L4 in $zone..."
    if "${G[@]}" compute instances create $NEW --zone=$zone --machine-type=g2-standard-8 --network=default --no-address \
        --create-disk=boot=yes,source-snapshot=$SNAP,size=150GB,auto-delete=yes,name=$NEW \
        --provisioning-model=$provisioning --maintenance-policy=TERMINATE \
        --max-run-duration=4h --instance-termination-action=STOP \
        --tags=optlm-recording --metadata=install-nvidia-driver=True 2>"$err"; then
      echo "Created $provisioning $NEW in $zone from $SNAP (billing has started)."; exit 0
    fi
    if grep -Eq 'ConnectionError|Connection reset|Connection aborted' "$err"; then
      echo "  network error in $zone (laptop connection); checking it didn't half-create, then moving on"
      [[ -n $("${G[@]}" compute instances list --filter="name=$NEW" --format='value(name)' 2>/dev/null) ]] && { echo "$NEW exists after all"; exit 0; }
      continue
    fi
    if grep -Eq 'GPUS_ALL_REGIONS|GPUS-ALL-REGIONS-per-project' "$err"; then cat "$err" >&2; echo "global GPU quota blocks every zone" >&2; exit 1; fi
    if ! grep -Eqi 'RESOURCE_POOL_EXHAUSTED|resource_availability|STOCKOUT|QUOTA_EXCEEDED|Quota.*exceeded' "$err"; then cat "$err" >&2; exit 1; fi
    echo "  no L4 in $zone"
  done
done
echo "No L4 free in any listed zone; snapshot $SNAP kept (delete it if not retrying)." >&2; exit 1
