#!/bin/bash
# Create the L4 VM for one pa_bench run. Tries standard then spot, us-central1 first, then other L4 regions.
# No external IP (Columbia org policy); egress via a per-region Cloud NAT. Hard cap: VM auto-deleted after HOURS (default 3).
# Usage: create.sh RUN [VM_NAME] [HOURS]
RUN=${1:-r1}
NAME=${2:-pa-l4}
HOURS=${3:-3}
gsutil -q cp gs://coms4995-optlm-runs/startup.sh /tmp/startup.sh
if gcloud compute instances list --filter=name=$NAME --format="value(name)" | grep -qx $NAME; then
  echo "$NAME already exists"; gcloud compute instances list; exit 0; fi
ZONES="us-central1-a us-central1-b us-central1-c us-east4-a us-east4-c us-east1-b us-east1-c us-east1-d us-west1-a us-west1-b us-west4-a us-west4-c europe-west4-a europe-west4-b europe-west4-c europe-west1-b europe-west1-c"
for PROV in STANDARD SPOT; do
  for Z in $ZONES; do
    R=${Z%-*}
    if ! gcloud compute routers describe nat-r --region=$R >/dev/null 2>&1; then
      gcloud compute routers create nat-r --network=default --region=$R -q >/dev/null &&
      gcloud compute routers nats create nat-c --router=nat-r --region=$R --auto-allocate-nat-external-ips --nat-all-subnet-ip-ranges -q >/dev/null
      gcloud compute networks subnets update default --region=$R --enable-private-ip-google-access -q >/dev/null
    fi
    echo ">>> trying $PROV in $Z"
    if gcloud compute instances create $NAME --zone=$Z --machine-type=g2-standard-8 --no-address \
      --image-project=deeplearning-platform-release --image-family=common-cu129-ubuntu-2204-nvidia-580 \
      --boot-disk-size=150GB --provisioning-model=$PROV --instance-termination-action=DELETE --max-run-duration=${HOURS}h \
      --maintenance-policy=TERMINATE --scopes=storage-rw \
      --metadata=bucket=coms4995-optlm-runs,run_id=$RUN,model=unsloth/Llama-3.1-8B-Instruct \
      --metadata-from-file=startup-script=/tmp/startup.sh 2>/tmp/err.txt; then
      echo "CREATED $PROV in $Z"; gcloud compute instances list; exit 0
    else
      grep -oE "reason: [a-zA-Z_]+|Quota '[A-Z_0-9]+' exceeded[^.]*|message: [^\n]{0,120}" /tmp/err.txt | head -2
    fi
  done
done
echo "NO CAPACITY ANYWHERE"
