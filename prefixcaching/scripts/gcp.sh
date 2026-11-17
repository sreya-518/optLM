#!/usr/bin/env bash
# Manage the private L4 recording VM using the existing gcloud login.
set -euo pipefail

PREFIXCACHING_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
if [[ -f "$PREFIXCACHING_DIR/.env" ]]; then
  source "$PREFIXCACHING_DIR/.env"
fi

case "${1:-}" in
  create|start|stop|ssh|tunnel|zone) ;;
  *) echo "Usage: $0 {create|start|stop|ssh|tunnel|zone}" >&2; exit 2 ;;
esac
: "${GCP_PROJECT_ID:?Set GCP_PROJECT_ID in prefixcaching/.env or export it in your shell}"
GCP_ZONE=${GCP_ZONE:-us-west4-a}
VM=${GCP_VM_NAME:-optlm}
GCLOUD=(gcloud --project="$GCP_PROJECT_ID")

if [[ "$1" == create ]]; then
  "${GCLOUD[@]}" services enable compute.googleapis.com iap.googleapis.com
fi

# Discover the actual zone, so later commands follow a successful fallback.
existing=$("${GCLOUD[@]}" compute instances list --filter="name=$VM" --format='value(zone.basename())')
if [[ "$existing" == *$'\n'* ]]; then
  echo "Multiple $VM VMs exist; resolve the duplicate names before continuing." >&2
  exit 1
fi
if [[ -n "$existing" ]]; then
  GCP_ZONE=$existing
  if [[ "$1" == create ]]; then
    echo "$VM already exists in $GCP_ZONE; use ssh or start."
    exit 0
  fi
elif [[ "$1" != create ]]; then
  echo "$VM does not exist in project $GCP_PROJECT_ID; run create first." >&2
  exit 1
fi

case "$1" in
  create)
    existing=$("${GCLOUD[@]}" compute firewall-rules list --filter='name=optlm-iap-ssh' --format='value(name)')
    if [[ -z "$existing" ]]; then
      "${GCLOUD[@]}" compute firewall-rules create optlm-iap-ssh --network=default \
        --direction=INGRESS --action=ALLOW --rules=tcp:22 \
        --source-ranges=35.235.240.0/20 --target-tags=optlm-recording
    fi
    zones=("$GCP_ZONE" us-west4-a us-west4-c us-central1-a us-central1-b us-central1-c
           us-east4-a us-east4-c us-east1-b us-east1-c us-east1-d us-west1-a us-west1-b)
    prepared_regions=" "
    create_error=$(mktemp)
    trap 'rm -f "$create_error"' EXIT
    for provisioning in SPOT STANDARD; do
      attempted=" "
      for zone in "${zones[@]}"; do
        if [[ "$attempted" == *" $zone "* ]]; then continue; fi
        attempted+="$zone "
        region=${zone%-*}
        if [[ "$prepared_regions" != *" $region "* ]]; then
          # List failures abort; permission errors must not look like missing resources.
          existing=$("${GCLOUD[@]}" compute routers list --regions="$region" --filter='name=nat-r' --format='value(name)')
          if [[ -z "$existing" ]]; then
            "${GCLOUD[@]}" compute routers create nat-r --network=default --region="$region"
          fi
          existing=$("${GCLOUD[@]}" compute routers nats list --router=nat-r --region="$region" --format='value(name)')
          if ! grep -Fxq nat-c <<< "$existing"; then
            "${GCLOUD[@]}" compute routers nats create nat-c --router=nat-r --region="$region" \
              --auto-allocate-nat-external-ips --nat-all-subnet-ip-ranges
          fi
          "${GCLOUD[@]}" compute networks subnets update default --region="$region" \
            --enable-private-ip-google-access
          prepared_regions+="$region "
        fi
        echo "Trying $provisioning L4 in $zone..."
        if "${GCLOUD[@]}" compute instances create "$VM" --zone="$zone" \
          --machine-type=g2-standard-8 --network=default --no-address \
          --image-project=deeplearning-platform-release \
          --image-family=common-cu129-ubuntu-2204-nvidia-580 --boot-disk-size=150GB \
          --provisioning-model="$provisioning" --maintenance-policy=TERMINATE \
          --max-run-duration=4h --instance-termination-action=STOP \
          --tags=optlm-recording --metadata=install-nvidia-driver=True 2>"$create_error"; then
          cat "$create_error" >&2
          echo "Created $provisioning $VM in $zone. SSH/start/stop/tunnel will discover this zone automatically."
          exit 0
        else
          status=$?
          cat "$create_error" >&2
          if grep -Eq 'GPUS_ALL_REGIONS|GPUS-ALL-REGIONS-per-project' "$create_error"; then
            echo "Global GPU quota blocks every zone; request an increase before retrying." >&2
            exit "$status"
          fi
          if ! grep -Eqi 'RESOURCE_POOL_EXHAUSTED|resource_availability|QUOTA_EXCEEDED|Quota.*exceeded' "$create_error"; then
            exit "$status"
          fi
        fi
      done
    done
    echo "No L4 VM could be created in any candidate zone; see capacity/quota errors above." >&2
    exit 1
    ;;
  start|stop)
    "${GCLOUD[@]}" compute instances "$1" "$VM" --zone="$GCP_ZONE"
    ;;
  ssh)
    "${GCLOUD[@]}" compute ssh "$VM" --zone="$GCP_ZONE" --tunnel-through-iap
    ;;
  tunnel)
    "${GCLOUD[@]}" compute ssh "$VM" --zone="$GCP_ZONE" --tunnel-through-iap -- \
      -N -L 127.0.0.1:8000:127.0.0.1:8000 -o ExitOnForwardFailure=yes
    ;;
  zone)
    echo "$GCP_ZONE"
    ;;
esac
