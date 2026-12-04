#!/usr/bin/env bash
# Install SGLang into its own venv (~/sgl-venv) on sd-a100, at low CPU priority, while the vLLM run uses the GPU.
# vLLM's ~/sd-venv is not touched. Then print the SGLang version, its n-gram speculation flags and metric names,
# which the SGLang runner (speculativedecoding/a100/run_a100_sglang.py) must match.
#   GCP_PROJECT_ID=coms4995-jg5150 bash speculativedecoding/gcp/sgl_install.sh            # install + inspect
#   GCP_PROJECT_ID=coms4995-jg5150 bash speculativedecoding/gcp/sgl_install.sh inspect    # inspect only
#   GCP_PROJECT_ID=coms4995-jg5150 bash speculativedecoding/gcp/sgl_install.sh fetch      # copy srt/*.py to build/sgl-src
set -euo pipefail
VM=${GCP_VM_NAME:-sd-a100}
P=(--project=${GCP_PROJECT_ID:?set GCP_PROJECT_ID})
Z=$(gcloud "${P[@]}" compute instances list --filter="name=$VM" --format='value(zone.basename())')
INSTALL='python3 -m venv ~/sgl-venv && . ~/sgl-venv/bin/activate && nice -n 19 pip install -q --upgrade pip uv &&
  nice -n 19 uv pip install -q "sglang[all]" httpx && echo installed;'
[[ "${1:-}" == inspect ]] && INSTALL=''
[[ "${1:-}" == fetch ]] || gcloud "${P[@]}" compute ssh "$VM" --zone="$Z" --tunnel-through-iap --command="set -e; $INSTALL
. ~/sgl-venv/bin/activate
python -c 'import sglang, torch; print(\"sglang\", sglang.__version__, \"torch\", torch.__version__)'
S=\$(python -c 'import sglang,os; print(os.path.dirname(sglang.__file__))')
echo '== launch_server --help (speculative, metrics, memory, radix, seed, context, running)'
python -m sglang.launch_server --help 2>/dev/null | grep -A3 -E -- '--(speculative|enable-metrics|mem-fraction-static|max-running-requests|context-length|random-seed|disable-radix-cache|page-size|enable-cache-report)' | cut -c1-200 | head -120
echo '== metric names (sglang:...)'
grep -rhoE '\\"sglang:[a-z_]+\\"|name=\\"[a-z_]+\\"' \$S/srt/ --include=*.py | sort -u | head -80
echo '== metric files'; grep -rlE 'prometheus_client' \$S/srt/ --include=*.py | head
echo '== KV size log line'
grep -rhoE '\\"[^\\"]*(max_total_num_tokens|KV Cache is allocated)[^\\"]*\\"' \$S/srt/ --include=*.py | head -5
df -h ~ | tail -1
" </dev/null 2>&1 | grep -v -e NumPy -e increasing_the -e '^WARNING: $' -e 'private SSH key'
# fetch: copy SGLang's python source (srt/*.py) to speculativedecoding/build/sgl-src/ to read flags and metric names locally
if [[ "${1:-}" == fetch ]]; then
  gcloud "${P[@]}" compute ssh "$VM" --zone="$Z" --tunnel-through-iap --command='cd $(~/sgl-venv/bin/python -c "import sglang,os; print(os.path.dirname(os.path.dirname(sglang.__file__)))") && tar czf ~/sgl-src.tgz --exclude=__pycache__ $(find sglang -name "*.py" -path "sglang/srt/*")' </dev/null
  B=$(dirname "$0")/../build; mkdir -p "$B/sgl-src"
  gcloud "${P[@]}" compute scp "$VM":~/sgl-src.tgz "$B/" --zone="$Z" --tunnel-through-iap && tar xzf "$B/sgl-src.tgz" -C "$B/sgl-src" && echo "fetched to $B/sgl-src"
fi
