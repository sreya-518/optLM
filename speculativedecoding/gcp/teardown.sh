#!/bin/bash
# Delete cloud resources that cost money. Each step is separate; gcloud asks to confirm each delete.
#   bash speculativedecoding/gcp/teardown.sh vm      # VM sd-l4 + its boot disk (a stopped VM still bills ~$0.50/day for the disk)
#   bash speculativedecoding/gcp/teardown.sh nat     # router nat-r + NAT nat-c in us-central1 (bills only while a VM uses it)
#   bash speculativedecoding/gcp/teardown.sh bucket  # gs://coms4995-jg5150-runs, left over from the bucket-based plan;
#                                                    # refuses if the bucket isn't empty
set -eu
PROJECT=coms4995-jg5150
REGION=us-central1
case "${1:-}" in
  vm)     bash "$(dirname "$0")/gcp.sh" delete ;;
  nat)    gcloud compute routers delete nat-r --region=$REGION --project=$PROJECT ;;
  bucket) gcloud storage buckets delete gs://coms4995-jg5150-runs --project=$PROJECT ;;
  *) echo "Usage: $0 {vm|nat|bucket}" >&2; exit 2 ;;
esac
