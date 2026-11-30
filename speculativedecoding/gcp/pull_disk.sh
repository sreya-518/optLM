#!/usr/bin/env bash
# Pull a run's results off the stopped sd-l4 disk without a GPU (its zone is out of L4s).
#   bash speculativedecoding/gcp/pull_disk.sh            # RUN=sd-r2 by default
# Steps: detach sd-l4's boot disk (sd-l4 must be TERMINATED) -> create a small CPU VM in the same zone with
# that disk attached READ-ONLY -> copy results/<RUN>/ (+ plan logs, provenance) to
# speculativedecoding/results/<RUN>/ -> delete the CPU VM -> reattach the disk to sd-l4 as its boot disk
# (auto-delete on, as before). The cleanup runs on any exit, so sd-l4 is left as it was found.
# Same local layout as `gcp.sh pull`. Costs cents (e2-small, ~10 min). The snapshot is not used.
set -euo pipefail
P=coms4995-jg5150
RUN=${RUN:-sd-r2}
VM=${GCP_VM_NAME:-sd-l4}
HELPER=${HELPER_VM:-sd-pull}
G=(gcloud --project=$P)
SD=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)

[[ ! -e "$SD/results/$RUN" ]] || { echo "$SD/results/$RUN already exists; move it first" >&2; exit 1; }
ZONE=$("${G[@]}" compute instances list --filter="name=$VM" --format='value(zone.basename())')
[[ -n "$ZONE" ]] || { echo "$VM not found" >&2; exit 1; }
STATUS=$("${G[@]}" compute instances describe $VM --zone=$ZONE --format='value(status)')
[[ "$STATUS" == TERMINATED ]] || { echo "$VM is $STATUS; it must be stopped" >&2; exit 1; }
DISK=$("${G[@]}" compute instances describe $VM --zone=$ZONE --format='value(disks[0].source.basename())')
DEVNAME=$("${G[@]}" compute instances describe $VM --zone=$ZONE --format='value(disks[0].deviceName)')
[[ -z $("${G[@]}" compute instances list --filter="name=$HELPER" --format='value(name)') ]] || { echo "$HELPER already exists" >&2; exit 1; }

cleanup() {
  set +e
  echo "--- cleanup: deleting $HELPER, reattaching $DISK to $VM"
  if [[ -n $("${G[@]}" compute instances list --filter="name=$HELPER" --format='value(name)') ]]; then
    "${G[@]}" compute instances delete $HELPER --zone=$ZONE --quiet
  fi
  if [[ -z $("${G[@]}" compute instances describe $VM --zone=$ZONE --format='value(disks[0].source)') ]]; then
    "${G[@]}" compute instances attach-disk $VM --zone=$ZONE --disk=$DISK --boot --device-name=$DEVNAME &&
    "${G[@]}" compute instances set-disk-auto-delete $VM --zone=$ZONE --disk=$DISK --auto-delete
  fi
  "${G[@]}" compute instances describe $VM --zone=$ZONE --format='value(status,disks[0].source.basename(),disks[0].boot,disks[0].autoDelete)' |
    sed 's/^/--- '"$VM"' now: /'
  rm -f "${TGZ:-}"
}
trap cleanup EXIT

echo "detaching $DISK from $VM ($ZONE)"
"${G[@]}" compute instances detach-disk $VM --zone=$ZONE --disk=$DISK

echo "creating $HELPER (e2-small, CPU only) with $DISK read-only"
"${G[@]}" compute instances create $HELPER --zone=$ZONE --machine-type=e2-small --network=default --no-address \
  --image-family=debian-12 --image-project=debian-cloud --boot-disk-size=10GB \
  --disk=name=$DISK,mode=ro,auto-delete=no,device-name=sdsrc \
  --tags=optlm-recording --max-run-duration=1h --instance-termination-action=DELETE

SSH=(--zone=$ZONE --tunnel-through-iap)
for i in $(seq 1 12); do
  "${G[@]}" compute ssh $HELPER "${SSH[@]}" --command=true </dev/null >/dev/null 2>&1 && break
  echo "waiting for ssh ($i/12)"; sleep 10
done

"${G[@]}" compute ssh $HELPER "${SSH[@]}" --command="set -e
  part=\$(lsblk -lnpo NAME,FSTYPE /dev/disk/by-id/google-sdsrc | awk '\$2==\"ext4\"{print \$1}' | head -1)
  sudo mkdir -p /mnt/sd && sudo mount -o ro,noload \$part /mnt/sd
  R=\$(ls -d /mnt/sd/home/*/sd_bench/results | head -1); echo \"results dir: \$R\"
  sudo test -d \$R/$RUN || { echo 'no $RUN on disk'; sudo ls -la \$R; exit 1; }
  rm -rf /tmp/out && mkdir -p /tmp/out/$RUN
  sudo cp -r \$R/$RUN/. /tmp/out/$RUN/
  sudo cp \$R/*.log \$R/server-environment.txt \$R/gpu.txt /tmp/out/$RUN/ 2>/dev/null || true
  sudo tar -C /tmp/out -czf /tmp/$RUN.tgz $RUN && sudo chmod a+r /tmp/$RUN.tgz
  echo '--- last plan log lines:'; sudo tail -n 5 \$R/plan_*.log 2>/dev/null || true"

TGZ=$(mktemp -t "$RUN").tgz
"${G[@]}" compute scp $HELPER:/tmp/$RUN.tgz "$TGZ" "${SSH[@]}"
mkdir -p "$SD/results" && tar -C "$SD/results" -xzf "$TGZ"
echo "results in speculativedecoding/results/$RUN/ (ignored by git)"
