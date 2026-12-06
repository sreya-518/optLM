#!/usr/bin/env bash
# Read-only health check of a running benchmark VM: processes, GPU, memory, vLLM health, and the tails of the
# newest attempt's logs. Changes nothing on the VM.
#   GCP_VM_NAME=sd-sr2 bash speculativedecoding/gcp/check_vm.sh cb-r2
set -euo pipefail
VM=${GCP_VM_NAME:?set GCP_VM_NAME}
RUN=${1:?usage: check_vm.sh RUN}
P=(--project=${GCP_PROJECT_ID:-coms4995-jg5150})
Z=$(gcloud "${P[@]}" compute instances list --filter="name=$VM" --format='value(zone.basename())')
gcloud "${P[@]}" compute ssh "$VM" --zone="$Z" --tunnel-through-iap --command="
echo '== time'; date -u; uptime
echo '== processes'; ps -eo pid,etime,stat,pcpu,pmem,args --sort=-pcpu | grep -E 'ablations.run|vllm|gate|python' | grep -v grep | cut -c1-180 | head -12
echo '== gpu'; nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader
echo '== memory'; free -m | head -2
echo '== vllm health'; curl -s -m 5 -o /dev/null -w '%{http_code}\n' http://127.0.0.1:8012/health || echo 'no answer'
A=\$(ls -td ~/sd_bench/results/$RUN/full/*/*/*/*/attempt-* 2>/dev/null | head -1); echo \"== newest attempt: \$A\"; ls -la \"\$A\"
echo '== progress.log tail'; tail -5 \"\$A/progress.log\" | cut -c1-200
echo '== server.log tail'; tail -25 \"\$A/server.log\" | cut -c1-220
echo '== plan log tail'; ls -t ~/sd_bench/*.log 2>/dev/null | head -2; tail -3 \$(ls -t ~/sd_bench/*.log | head -1) | cut -c1-200
" </dev/null 2>&1 | grep -v -e NumPy -e increasing_the -e '^WARNING: $' -e 'private SSH key'
