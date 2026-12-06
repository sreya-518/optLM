#!/bin/bash
# Delete cloud resources that cost money. Each step is separate; gcloud asks to confirm each delete.
#   bash speculativedecoding/gcp/teardown.sh vm      # VM sd-l4 + its boot disk (a stopped VM still bills ~$0.50/day for the disk)
#   bash speculativedecoding/gcp/teardown.sh nat     # router nat-r + NAT nat-c in EVERY region where gcp.sh made one
#   bash speculativedecoding/gcp/teardown.sh nat-unused  # NATs in regions with no VM; keeps the running VM's NAT
#   bash speculativedecoding/gcp/teardown.sh bucket  # gs://coms4995-jg5150-runs, left over from the bucket-based plan;
#                                                    # refuses if the bucket isn't empty
set -eu
PROJECT=${GCP_PROJECT_ID:-coms4995-jg5150}
REGION=us-central1
case "${1:-}" in
  vm)     bash "$(dirname "$0")/gcp.sh" delete ;;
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
  # every disk snapshot in the project (move_zone.sh made one; none should be kept)
  snapshot)
    for S in $(gcloud compute snapshots list --project=$PROJECT --format="value(name)"); do
      gcloud compute snapshots delete "$S" --project=$PROJECT
    done ;;
  *) echo "Usage: $0 {vm|nat|nat-unused|bucket|snapshot}  (vm uses GCP_VM_NAME, default sd-l4)" >&2; exit 2 ;;
esac
