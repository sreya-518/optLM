#!/usr/bin/env bash
# Read-only: list every billable leftover in the project (VMs, disks, snapshots, images, NAT routers, IPs).
#   bash speculativedecoding/gcp/status.sh
# Nothing is created, started, stopped or deleted.
set -uo pipefail
G=(gcloud --project=${GCP_PROJECT_ID:-coms4995-jg5150})

echo "== VMs";        "${G[@]}" compute instances list --format='table(name,zone.basename(),status,scheduling.provisioningModel,lastStartTimestamp,lastStopTimestamp)'
echo "== Disks";      "${G[@]}" compute disks list --format='table(name,zone.basename(),sizeGb,status,users.basename())'
echo "== Snapshots";  "${G[@]}" compute snapshots list --format='table(name,diskSizeGb,storageBytes,status,creationTimestamp)'
echo "== Images";     "${G[@]}" compute images list --no-standard-images --format='table(name,diskSizeGb,status)'
echo "== Routers";    "${G[@]}" compute routers list --format='table(name,region.basename())'
echo "== Static IPs"; "${G[@]}" compute addresses list --format='table(name,region.basename(),status)'
