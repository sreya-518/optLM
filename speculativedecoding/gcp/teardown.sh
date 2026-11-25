#!/bin/bash
# Delete cloud resources that cost money. Each step is separate; gcloud asks to confirm each delete.
#   bash speculativedecoding/gcp/teardown.sh vm      # stop VM sd-l4, snapshot its boot disk, then delete VM + disk
#                                                    # (deletion is skipped if the snapshot fails; a stopped VM still
#                                                    # bills ~$0.50/day for the disk)
#   bash speculativedecoding/gcp/teardown.sh snapshots              # list snapshots (they bill ~$0.05/GB-month)
#   bash speculativedecoding/gcp/teardown.sh snapshot-delete NAME   # delete one snapshot
#   bash speculativedecoding/gcp/teardown.sh nat     # router nat-r + NAT nat-c in EVERY region where gcp.sh made one
#   bash speculativedecoding/gcp/teardown.sh nat-unused  # NATs in regions with no VM; keeps the running VM's NAT
#   bash speculativedecoding/gcp/teardown.sh bucket  # gs://coms4995-jg5150-runs, left over from the bucket-based plan;
#                                                    # refuses if the bucket isn't empty
set -eu
PROJECT=coms4995-jg5150
REGION=us-central1
case "${1:-}" in
  vm)
    VM=sd-l4
    ZONE=$(gcloud compute instances list --project=$PROJECT --filter="name=$VM" --format="value(zone.basename())")
    [ -n "$ZONE" ] || { echo "$VM not found in $PROJECT" >&2; exit 1; }
    DISK=$(gcloud compute instances describe $VM --zone=$ZONE --project=$PROJECT \
           --format="value(disks[0].source.basename())")
    SNAP="$VM-$(date -u +%Y%m%d-%H%M)"
    echo "stopping $VM (consistent snapshot), then snapshotting disk $DISK -> $SNAP"
    gcloud compute instances stop $VM --zone=$ZONE --project=$PROJECT
    gcloud compute disks snapshot $DISK --zone=$ZONE --project=$PROJECT --snapshot-names=$SNAP
    gcloud compute snapshots describe $SNAP --project=$PROJECT --format="value(name,status,storageBytes)"
    [ "$(gcloud compute snapshots describe $SNAP --project=$PROJECT --format='value(status)')" = READY ] \
      || { echo "snapshot $SNAP not READY; VM NOT deleted" >&2; exit 1; }
    bash "$(dirname "$0")/gcp.sh" delete ;;
  snapshots)
    gcloud compute snapshots list --project=$PROJECT --format="table(name,status,diskSizeGb,storageBytes,creationTimestamp)" ;;
  snapshot-delete)
    gcloud compute snapshots delete "${2:?usage: teardown.sh snapshot-delete NAME}" --project=$PROJECT ;;
  nat)    for R in $(gcloud compute routers list --project=$PROJECT --filter="name=nat-r" --format="value(region.basename())"); do
            gcloud compute routers delete nat-r --region=$R --project=$PROJECT
          done ;;
  # NATs in regions with no VM (left over from zones gcp.sh create tried); keeps the one the VM uses.
  nat-unused)
    USED=$(gcloud compute instances list --project=$PROJECT --format="value(zone.basename())" | sed 's/-[a-z]$//' | sort -u)
    echo "regions with a VM (NAT kept): ${USED:-none}"
    for R in $(gcloud compute routers list --project=$PROJECT --filter="name=nat-r" --format="value(region.basename())"); do
      if echo "$USED" | grep -qx "$R"; then continue; fi
      echo "deleting nat-r in $R"
      gcloud compute routers delete nat-r --region=$R --project=$PROJECT -q
    done ;;
  bucket) gcloud storage buckets delete gs://coms4995-jg5150-runs --project=$PROJECT ;;
  *) echo "Usage: $0 {vm|snapshots|snapshot-delete NAME|nat|nat-unused|bucket}" >&2; exit 2 ;;
esac
