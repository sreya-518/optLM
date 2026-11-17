#!/bin/bash
# One-time setup of Joshita's GCP project. Safe to re-run (skips what exists).
#   1. enables the Compute Engine and Cloud Storage APIs
#   2. creates the results bucket gs://coms4995-jg5150-runs (us-central1)
#   3. creates ONE Cloud Router + Cloud NAT in us-central1 (the VM has no external IP,
#      Columbia org policy), and turns on Private Google Access for the default subnet
# Costs: APIs and an empty bucket are free. The NAT bills only while a VM uses it
# (about $0.0014/hr per VM, plus ~$0.045/GB processed, i.e. ~$0.75 for the ~16 GB model download per run).
# Does NOT request GPU quota: do that in Console > IAM & Admin > Quotas.
#   bash speculativedecoding/gcp/setup.sh
set -eu
PROJECT=coms4995-jg5150
REGION=us-central1
BUCKET=coms4995-jg5150-runs

gcloud services enable compute.googleapis.com storage.googleapis.com --project=$PROJECT

if gcloud storage buckets describe gs://$BUCKET --project=$PROJECT >/dev/null 2>&1; then
  echo "bucket gs://$BUCKET exists"
else
  gcloud storage buckets create gs://$BUCKET --project=$PROJECT --location=$REGION --uniform-bucket-level-access
fi

if gcloud compute routers describe nat-r --region=$REGION --project=$PROJECT >/dev/null 2>&1; then
  echo "router nat-r exists in $REGION"
else
  gcloud compute routers create nat-r --network=default --region=$REGION --project=$PROJECT -q
  gcloud compute routers nats create nat-c --router=nat-r --region=$REGION --project=$PROJECT \
    --auto-allocate-nat-external-ips --nat-all-subnet-ip-ranges -q
fi
gcloud compute networks subnets update default --region=$REGION --project=$PROJECT --enable-private-ip-google-access -q
echo "setup done"
