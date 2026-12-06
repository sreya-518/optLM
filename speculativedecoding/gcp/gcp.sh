#!/usr/bin/env bash
# Manage Joshita's L4 VM for speculative decoding, the same way Raghav manages his:
# an interactive VM with no external IP, SSH through IAP, results copied back to the laptop, no bucket.
# Copy of Raghav's prefixcaching/scripts/gcp.sh (origin/prefixcaching) with these changes:
#   - project coms4995-jg5150 and VM name sd-l4 (override with GCP_PROJECT_ID / GCP_VM_NAME)
#   - zone order starts with regions where teammates got L4s; a NAT is made only in regions actually tried
#   - standard first, then spot (spot can be preempted in the middle of a sweep)
#   - extra commands: push (code + shared-v1 data to the VM), pull (results back), delete
# Kept from Raghav: g2-standard-8 + 1 L4, Deep Learning VM image, 150 GB disk, IAP SSH firewall rule,
# VM stops itself after 4 h of runtime (disk kept, so `start` resumes; `delete` when done).
#
#   bash speculativedecoding/gcp/gcp.sh create        # NAT + firewall rule (if missing) + VM   -> billing starts
#   bash speculativedecoding/gcp/gcp.sh push          # copy code + data to ~/sd_bench on the VM
#   bash speculativedecoding/gcp/gcp.sh setup         # run vm_setup.sh on the VM (once, ~15 min)
#   bash speculativedecoding/gcp/gcp.sh run plan_ngram.sh   # start a plan in detached tmux "sd"
#   bash speculativedecoding/gcp/gcp.sh log           # tail the plan log
#   bash speculativedecoding/gcp/gcp.sh ssh           # log in yourself (tmux attach -t sd to watch)
#   bash speculativedecoding/gcp/gcp.sh pull sd-r1    # results -> speculativedecoding/results/sd-r1/
#   bash speculativedecoding/gcp/gcp.sh stop|start    # stopped VM bills only its disk (~$0.50/day)
#   bash speculativedecoding/gcp/gcp.sh delete        # delete VM + disk
#   bash speculativedecoding/gcp/gcp.sh zone          # print the zone it landed in
set -euo pipefail

case "${1:-}" in
  create|start|stop|ssh|zone|push|setup|run|log|wait|kill|reset|pull|delete) ;;
  *) echo "Usage: $0 {create|start|stop|ssh|zone|push|setup|run PLAN.sh|log|wait|kill|reset|pull RUN|delete}" >&2; exit 2 ;;
esac
GCP_PROJECT_ID=${GCP_PROJECT_ID:-coms4995-jg5150}
VM=${GCP_VM_NAME:-sd-l4}
GCP_ZONE=${GCP_ZONE:-us-central1-a}
MACHINE=${GCP_MACHINE_TYPE:-g2-standard-8}   # g2-standard-8 = 1 L4; a2-highgpu-1g = 1 A100 40 GB (GPU comes with the type)
# Zones tried by create, in order. L4 quota is 1 in each of these regions (check_setup.sh);
# us-east4 / us-west4 / europe-west4 are where teammates' L4 VMs have landed. Override with GCP_ZONES.
ZONES=${GCP_ZONES:-"us-east4-a us-east4-c us-west4-a us-west4-c us-central1-a us-central1-b us-central1-c us-east1-b us-east1-c us-east1-d us-west1-a us-west1-b europe-west4-a europe-west4-b europe-west4-c europe-west1-b europe-west1-c"}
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
    prepare_region() {  # NAT + Private Google Access, once per region, only when that region is tried
      local region=$1
      if [[ -z $("${GCLOUD[@]}" compute routers list --regions="$region" --filter='name=nat-r' --format='value(name)') ]]; then
        "${GCLOUD[@]}" compute routers create nat-r --network=default --region="$region"
      fi
      if ! "${GCLOUD[@]}" compute routers nats list --router=nat-r --region="$region" --format='value(name)' | grep -Fxq nat-c; then
        "${GCLOUD[@]}" compute routers nats create nat-c --router=nat-r --region="$region" \
          --auto-allocate-nat-external-ips --nat-all-subnet-ip-ranges
      fi
      "${GCLOUD[@]}" compute networks subnets update default --region="$region" --enable-private-ip-google-access
    }
    prepared=" "
    create_error=$(mktemp); trap 'rm -f "$create_error"' EXIT
    # When every zone of a region fails, the NAT router this create made there is deleted before
    # moving on (the project allows only 10 routers). Routers that existed before are left alone.
    # ZONES must list each region's zones next to each other.
    drop_nat() {
      [[ -z "$1" || "$preexisting" == *" $1 "* || "$prepared" != *" $1 "* ]] && return 0
      echo "No $MACHINE in $1; deleting its NAT router"
      if "${GCLOUD[@]}" compute routers delete nat-r --region="$1" -q; then prepared=${prepared/ $1 / }
      else echo "Warning: could not delete nat-r in $1; delete it by hand after this create." >&2; fi
    }
    preexisting=" $("${GCLOUD[@]}" compute routers list --filter='name=nat-r' --format='value(region.basename())' | tr '\n' ' ')"
    passes=(${GCP_PROVISIONING:-STANDARD SPOT})
    for provisioning in "${passes[@]}"; do   # GCP_PROVISIONING=STANDARD: never fall back to spot
      prev_region=""
      for zone in $ZONES; do
        region=${zone%-*}
        [[ "$region" != "$prev_region" ]] && drop_nat "$prev_region"
        prev_region=$region
        if [[ "$prepared" != *" $region "* ]]; then prepare_region "$region"; prepared+="$region "; fi
        echo "Trying $provisioning $MACHINE in $zone..."
        if "${GCLOUD[@]}" compute instances create "$VM" --zone="$zone" \
          --machine-type="$MACHINE" --network=default --no-address \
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
      drop_nat "$prev_region"
    done
    echo "No $MACHINE available in any listed zone right now; retry later." >&2; exit 1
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
  setup)
    # Step 4 without an interactive login: run vm_setup.sh on the VM and stream its output.
    "${GCLOUD[@]}" compute ssh "$VM" "${SSH_ARGS[@]}" --command='bash ~/sd_bench/vm_setup.sh'
    ;;
  run)
    # Steps 5-6: start a plan in a detached tmux session "sd"; it keeps running after this returns.
    PLAN=${2:?usage: gcp.sh run PLAN.sh}
    "${GCLOUD[@]}" compute ssh "$VM" "${SSH_ARGS[@]}" --command="mkdir -p ~/sd_bench/results && \
      tmux has-session -t sd 2>/dev/null && echo 'tmux session sd already running' && exit 1; \
      tmux new -d -s sd 'bash ~/sd_bench/$PLAN 2>&1 | tee -a ~/sd_bench/results/${PLAN%.sh}.log' && echo 'started $PLAN in tmux session sd'"
    ;;
  kill)
    # Stop our work on the VM (setup, model download, plan in tmux). The VM itself keeps running/billing.
    # Patterns are bracketed ([v]m_setup) so pkill/grep don't match this command's own text and kill the SSH shell.
    "${GCLOUD[@]}" compute ssh "$VM" "${SSH_ARGS[@]}" --command='tmux kill-session -t sd 2>/dev/null && echo "killed tmux sd"; \
      for p in "[v]m_setup.sh" "[s]napshot_download" "[p]ip install" "[e]xperiments_sd.py" "[v]llm serve"; do pkill -f "$p"; done; \
      sleep 2; ps -eo pid,cmd | grep -E "[v]m_setup|[s]napshot_download|[p]ip install|[e]xperiments_sd|[v]llm serve" || echo "nothing of ours running"'
    ;;
  reset)
    # Put the VM back to just-created: delete everything push/setup/run put in the home folder.
    # System apt packages (python3-dev, python3-venv, build-essential, tmux) are left in place;
    # recreate the VM (delete + create) for a fully clean image. Run `kill` first if anything is running.
    "${GCLOUD[@]}" compute ssh "$VM" "${SSH_ARGS[@]}" --command='rm -rf ~/sd_bench ~/sd_bench.tar.gz ~/sd-venv ~/.cache/huggingface ~/.cache/pip && \
      echo "removed. home now:" && ls -la ~ && df -h / | tail -1'
    ;;
  wait)
    # Read-only: check every 10 min until the plan finishes (log says "=== done" or tmux "sd" is gone).
    while true; do
      st=$("${GCLOUD[@]}" compute ssh "$VM" "${SSH_ARGS[@]}" --command='tmux has-session -t sd 2>/dev/null && echo RUNNING || echo ENDED; grep -c "^=== done" ~/sd_bench/results/*.log 2>/dev/null | grep -v ":0" | head -1; grep "^===" ~/sd_bench/results/plan_*.log | tail -1' 2>/dev/null </dev/null)
      echo "$(date -u +%H:%M) $(echo "$st" | tr '\n' ' ')"
      if ! grep -q RUNNING <<< "$st"; then echo "plan finished (tmux ended)"; break; fi
      sleep 600
    done
    ;;
  log)
    # Progress: last lines of the plan log(s), and whether tmux is still running.
    "${GCLOUD[@]}" compute ssh "$VM" "${SSH_ARGS[@]}" --command='tmux ls 2>/dev/null || echo "no tmux session (plan finished or not started)"; tail -n 30 ~/sd_bench/results/*.log'
    ;;
  pull)
    RUN=${2:?usage: gcp.sh pull RUN_NAME}
    if "${GCLOUD[@]}" compute ssh "$VM" "${SSH_ARGS[@]}" --command="test -d ~/sd_bench/results/$RUN"; then
      # session layout (sd-r2 on): results/<run>/ -> speculativedecoding/results/<run>/ ; plus the plan log
      mkdir -p "$SD/results"
      "${GCLOUD[@]}" compute scp --recurse "$VM":~/sd_bench/results/"$RUN" "$SD/results/" "${SSH_ARGS[@]}"
      "${GCLOUD[@]}" compute scp "$VM":~/sd_bench/results/*.log "$SD/results/$RUN/" "${SSH_ARGS[@]}" || true
      # provenance from vm_setup.sh (pip freeze incl. vllm==0.31.0, nvidia-smi)
      "${GCLOUD[@]}" compute scp "$VM":~/sd_bench/results/{server-environment,gpu}.txt "$SD/results/$RUN/" "${SSH_ARGS[@]}" || true
    else
      # sd-r1 flat layout
      mkdir -p "$SD/results/$RUN"
      "${GCLOUD[@]}" compute scp --recurse "$VM":~/sd_bench/results "$SD/results/$RUN/" "${SSH_ARGS[@]}"
    fi
    echo "results in speculativedecoding/results/$RUN/ (ignored by git)"
    ;;
  zone)
    echo "$GCP_ZONE"
    ;;
esac
