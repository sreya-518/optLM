#!/bin/bash
# Stop the Sreya repeat-2 run early (credits), keep what finished, leave nothing billing.
#   1. kill the laptop watcher (so it can't restart the VM)
#   2. pull ~/sd_bench/results/sreya-r2 -> speculativedecoding/results/sreya-r2/ (in-progress trial comes too; it is incomplete)
#   3. delete VM sd-sr2 + boot disk, then NAT router nat-r
#   4. status.sh to confirm nothing is left
set -u
cd "$(dirname "$0")/../.."
export GCP_VM_NAME=sd-sr2
pkill -f 'gcp/watch_run.sh' && echo "watcher stopped" || echo "no watcher running"
pkill -f 'start_sreya_r2.sh full' || true
bash speculativedecoding/gcp/gcp.sh pull sreya-r2 || { echo "PULL FAILED: not deleting anything" >&2; exit 1; }
echo "pulled; trial.json files now on laptop:"; find speculativedecoding/results/sreya-r2/full -name trial.json | sed 's/^/  /'
yes | bash speculativedecoding/gcp/teardown.sh vm
yes | bash speculativedecoding/gcp/teardown.sh nat
bash speculativedecoding/gcp/status.sh
