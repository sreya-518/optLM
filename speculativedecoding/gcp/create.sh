#!/bin/bash
# Create the L4 VM for one speculative-decoding run in Joshita's project.
# Copy of Mikul's pagedattention/gcp/create.sh (origin/pagedattention) with these changes:
#   - project coms4995-jg5150 and bucket coms4995-jg5150-runs (not Mikul's)
#   - VM name sd-l4 (Mikul's is pa-l4)
#   - us-central1 zones only (where the L4 quota is), so no NATs get created in other regions
#   - startup.sh is read from this folder, not from a bucket
#   - NAT is made once by setup.sh, not here
#   - also passes the 1B draft model name to the VM
# Kept from Mikul: g2-standard-8 + 1 L4, Deep Learning VM image, no external IP,
# standard first then spot, and Google deletes the VM after MAX_HOURS (default 3) no matter what.
#   bash speculativedecoding/gcp/create.sh sd-r1
set -u
PROJECT=coms4995-jg5150
BUCKET=coms4995-jg5150-runs
VM=sd-l4
RUN=${1:?usage: create.sh RUN_ID   (e.g. sd-r1)}
MAX_HOURS=${MAX_HOURS:-3}
HERE=$(cd "$(dirname "$0")" && pwd)
ERR=$(mktemp)

if gcloud compute instances list --project=$PROJECT --filter=name=$VM --format="value(name)" | grep -q $VM; then
  echo "$VM already exists"; gcloud compute instances list --project=$PROJECT; exit 0; fi

ZONES="us-central1-a us-central1-b us-central1-c"
for PROV in STANDARD SPOT; do
  for Z in $ZONES; do
    echo ">>> trying $PROV in $Z"
    if gcloud compute instances create $VM --project=$PROJECT --zone=$Z --machine-type=g2-standard-8 --no-address \
      --image-project=deeplearning-platform-release --image-family=common-cu129-ubuntu-2204-nvidia-580 \
      --boot-disk-size=150GB --provisioning-model=$PROV --instance-termination-action=DELETE --max-run-duration=${MAX_HOURS}h \
      --maintenance-policy=TERMINATE --scopes=storage-rw \
      --metadata=bucket=$BUCKET,run_id=$RUN,model=unsloth/Llama-3.1-8B-Instruct,draft=unsloth/Llama-3.2-1B-Instruct \
      --metadata-from-file=startup-script=$HERE/startup.sh 2>"$ERR"; then
      echo "CREATED $PROV in $Z"; gcloud compute instances list --project=$PROJECT; exit 0
    else
      grep -oE "reason: [a-zA-Z_]+|Quota '[A-Z_0-9]+' exceeded[^.]*|message: [^\n]{0,120}" "$ERR" | head -2
    fi
  done
done
echo "NO CAPACITY (or no quota) in us-central1"
