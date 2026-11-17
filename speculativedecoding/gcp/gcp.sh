#!/usr/bin/env bash
# Manage Joshita's L4 VM for speculative decoding, the same way Raghav manages his:
# an interactive VM with no external IP, SSH through IAP, results copied back to the laptop, no bucket.
# Copy of Raghav's prefixcaching/scripts/gcp.sh (origin/prefixcaching) with these changes:
#   - project coms4995-jg5150 and VM name sd-l4 (override with GCP_PROJECT_ID / GCP_VM_NAME)
#   - us-central1 zones only (where the L4 quota is), so the NAT is only ever made in us-central1
#   - standard first, then spot (spot can be preempted in the middle of a sweep)
#   - extra commands: push (code + shared-v1 data to the VM), pull (results back), delete
# Kept from Raghav: g2-standard-8 + 1 L4, Deep Learning VM image, 150 GB disk, IAP SSH firewall rule,
# VM stops itself after 4 h of runtime (disk kept, so `start` resumes; `delete` when done).
#
#   bash speculativedecoding/gcp/gcp.sh create        # NAT + firewall rule (if missing) + VM   -> billing starts
#   bash speculativedecoding/gcp/gcp.sh push          # copy code + data to ~/sd_bench on the VM
#   bash speculativedecoding/gcp/gcp.sh ssh           # log in (then see README "On the VM")
#   bash speculativedecoding/gcp/gcp.sh pull sd-r1    # results -> speculativedecoding/results/sd-r1/
#   bash speculativedecoding/gcp/gcp.sh stop|start    # stopped VM bills only its disk (~$0.50/day)
#   bash speculativedecoding/gcp/gcp.sh delete        # delete VM + disk
#   bash speculativedecoding/gcp/gcp.sh zone          # print the zone it landed in
set -euo pipefail

case "${1:-}" in
  create|start|stop|ssh|zone|push|pull|delete) ;;
  *) echo "Usage: $0 {create|start|stop|ssh|zone|push|pull RUN|delete}" >&2; exit 2 ;;
esac
GCP_PROJECT_ID=${GCP_PROJECT_ID:-coms4995-jg5150}
VM=${GCP_VM_NAME:-sd-l4}
REGION=us-central1
GCP_ZONE=${GCP_ZONE:-us-central1-a}
GCLOUD=(gcloud --project="$GCP_PROJECT_ID")
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
SD=$ROOT/speculativedecoding

if [[ "$1" == create ]]; then
  "${GCLOUD[@]}" services enable compute.googleapis.com iap.googleapis.com
fi

# Discover the actual zone, so later commands follow a successful fallback.
existing=$("${GCLOUD[@]}" compute instances list --filter="name=$VM" --format='value(zone.basename())')
if [[ -n "$existing" ]]; then
  GCP_ZONE=$existing
  if [[ "$1" == create ]]; then echo "$VM already exists in $GCP_ZONE; use ssh or start."; exit 0; fi
elif [[ "$1" != create ]]; then
  echo "$VM does not exist in project $GCP_PROJECT_ID; run create first." >&2; exit 1
fi
SSH_ARGS=(--zone="$GCP_ZONE" --tunnel-through-iap)

case "$1" in
  create)
    if [[ -z $("${GCLOUD[@]}" compute firewall-rules list --filter='name=optlm-iap-ssh' --format='value(name)') ]]; then
      "${GCLOUD[@]}" compute firewall-rules create optlm-iap-ssh --network=default \
        --direction=INGRESS --action=ALLOW --rules=tcp:22 \
        --source-ranges=35.235.240.0/20 --target-tags=optlm-recording
    fi
    if [[ -z $("${GCLOUD[@]}" compute routers list --regions="$REGION" --filter='name=nat-r' --format='value(name)') ]]; then
      "${GCLOUD[@]}" compute routers create nat-r --network=default --region="$REGION"
    fi
    if ! "${GCLOUD[@]}" compute routers nats list --router=nat-r --region="$REGION" --format='value(name)' | grep -Fxq nat-c; then
      "${GCLOUD[@]}" compute routers nats create nat-c --router=nat-r --region="$REGION" \
        --auto-allocate-nat-external-ips --nat-all-subnet-ip-ranges
    fi
    "${GCLOUD[@]}" compute networks subnets update default --region="$REGION" --enable-private-ip-google-access
    create_error=$(mktemp); trap 'rm -f "$create_error"' EXIT
    for provisioning in STANDARD SPOT; do
      for zone in us-central1-a us-central1-b us-central1-c; do
        echo "Trying $provisioning L4 in $zone..."
        if "${GCLOUD[@]}" compute instances create "$VM" --zone="$zone" \
          --machine-type=g2-standard-8 --network=default --no-address \
          --image-project=deeplearning-platform-release \
          --image-family=common-cu129-ubuntu-2204-nvidia-580 --boot-disk-size=150GB \
          --provisioning-model="$provisioning" --maintenance-policy=TERMINATE \
          --max-run-duration=4h --instance-termination-action=STOP \
          --tags=optlm-recording --metadata=install-nvidia-driver=True 2>"$create_error"; then
          echo "Created $provisioning $VM in $zone (billing has started)."; exit 0
        else
          status=$?; cat "$create_error" >&2
          if grep -Eq 'GPUS_ALL_REGIONS|GPUS-ALL-REGIONS-per-project' "$create_error"; then
            echo "Global GPU quota blocks every zone." >&2; exit "$status"; fi
          if ! grep -Eqi 'RESOURCE_POOL_EXHAUSTED|resource_availability|QUOTA_EXCEEDED|Quota.*exceeded' "$create_error"; then
            exit "$status"; fi
        fi
      done
    done
    echo "No L4 available in us-central1 right now; retry later." >&2; exit 1
    ;;
  start|stop)
    "${GCLOUD[@]}" compute instances "$1" "$VM" --zone="$GCP_ZONE"
    ;;
  delete)
    "${GCLOUD[@]}" compute instances delete "$VM" --zone="$GCP_ZONE"
    ;;
  ssh)
    "${GCLOUD[@]}" compute ssh "$VM" "${SSH_ARGS[@]}"
    ;;
  push)
    B=$SD/build; rm -rf "$B/sd_bench"; mkdir -p "$B/sd_bench/data"
    cp "$SD"/{experiments_sd.py,client.py,server.py,experiments.py} "$SD"/vm/*.sh "$B/sd_bench/"
    cp "$ROOT"/traffic/data/shared-v1/{chat.jsonl,agent.jsonl,arrivals.json} "$B/sd_bench/data/"
    tar czf "$B/sd_bench.tar.gz" -C "$B" sd_bench
    "${GCLOUD[@]}" compute scp "$B/sd_bench.tar.gz" "$VM":~/ "${SSH_ARGS[@]}"
    # Unpacks over ~/sd_bench; results/ on the VM is kept.
    "${GCLOUD[@]}" compute ssh "$VM" "${SSH_ARGS[@]}" --command='tar xzf ~/sd_bench.tar.gz -C ~ && ls ~/sd_bench'
    ;;
  pull)
    RUN=${2:?usage: gcp.sh pull RUN_NAME}
    mkdir -p "$SD/results/$RUN"
    "${GCLOUD[@]}" compute scp --recurse "$VM":~/sd_bench/results "$SD/results/$RUN/" "${SSH_ARGS[@]}"
    echo "results in speculativedecoding/results/$RUN/ (ignored by git)"
    ;;
  zone)
    echo "$GCP_ZONE"
    ;;
esac
