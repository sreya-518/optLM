#!/bin/bash
# READ-ONLY check of Joshita's GCP project before any run. Changes nothing.
# Reports: billing, enabled APIs, GPU quota, network/NAT/IAP firewall rule, running VMs.
#   bash speculativedecoding/gcp/check_setup.sh            (GCP_PROJECT_ID=... for another project)
set -u
PROJECT=${GCP_PROJECT_ID:-coms4995-jg5150}
REGION=us-central1

echo "== gcloud default project: $(gcloud config get-value project 2>/dev/null) (scripts use $PROJECT)"
echo "== billing enabled: $(gcloud billing projects describe $PROJECT --format='value(billingEnabled)' 2>&1)"

echo "== APIs (compute and iap are needed; gcp.sh create turns them on)"
ENABLED=$(gcloud services list --enabled --project=$PROJECT --format="value(config.name)" 2>&1 </dev/null)
for api in compute.googleapis.com iap.googleapis.com billingbudgets.googleapis.com; do
  echo "$ENABLED" | grep -qx "$api" && echo "  on   $api" || echo "  OFF  $api"
done

if echo "$ENABLED" | grep -qx compute.googleapis.com; then
  echo "== GPU quota (need GPUS_ALL_REGIONS >= 1 and NVIDIA_L4_GPUS >= 1 in $REGION)"
  gcloud compute project-info describe --project=$PROJECT --format=json </dev/null |
    python3 -c "import json,sys;[print('  ',q['metric'],'limit',q['limit'],'used',q['usage']) for q in json.load(sys.stdin).get('quotas',[]) if q['metric']=='GPUS_ALL_REGIONS']"
  # Regions where teammates' L4 VMs have landed, plus our default.
  for R in us-central1 us-east4 us-west4 us-east1 us-west1 europe-west4 europe-west1 asia-southeast1 asia-northeast3; do
    gcloud compute regions describe $R --project=$PROJECT --format=json </dev/null |
      python3 -c "import json,sys;q={x['metric']:x for x in json.load(sys.stdin).get('quotas',[])};s=q.get('NVIDIA_L4_GPUS',{});p=q.get('PREEMPTIBLE_NVIDIA_L4_GPUS',{});a=q.get('NVIDIA_A100_GPUS',{});b=q.get('PREEMPTIBLE_NVIDIA_A100_GPUS',{});print('   $R'.ljust(18),'L4',s.get('limit'),'| spot L4',p.get('limit'),'| A100',a.get('limit'),'| spot A100',b.get('limit'))"
  done
  echo "== networks";  gcloud compute networks list --project=$PROJECT --format="value(name)" </dev/null
  echo "== NAT routers in $REGION (none until gcp.sh create)"
  gcloud compute routers list --project=$PROJECT --filter="name=nat-r" --format="value(name,region.basename())" </dev/null
  echo "== IAP SSH firewall rule (none until gcp.sh create)"
  gcloud compute firewall-rules list --project=$PROJECT --filter="name=optlm-iap-ssh" --format="value(name)" </dev/null
  echo "== VMs (a RUNNING one bills the GPU; a TERMINATED/stopped one still bills its disk)"
  gcloud compute instances list --project=$PROJECT </dev/null
else
  echo "== compute API is off, so quota/network/VM checks are skipped (gcp.sh create turns it on)"
fi
