#!/bin/bash
# Runs once on the L4 VM: install vLLM, download models, wait for this run's sd_bench bundle,
# run its plan.sh, upload results to GCS, then power off.
# Copy of Mikul's pagedattention/gcp/startup.sh (origin/pagedattention) with these changes:
#   - names: sd_bench / sd_bench.log instead of pa_bench
#   - also pre-downloads the 1B draft model
#   - the bundle MUST carry a plan.sh; there is no default experiment sequence
#     (Mikul's default reruns the PagedAttention experiments)
# Google's max-run-duration deletes the VM regardless after the cap set in create.sh.
set -uE
md() { curl -s -H "Metadata-Flavor: Google" "http://metadata.google.internal/computeMetadata/v1/instance/attributes/$1"; }
BUCKET=$(md bucket); RUN=$(md run_id); MODEL=$(md model); DRAFT=$(md draft)
OUT="gs://$BUCKET/runs/$RUN"
LOG=/var/log/sd_bench.log
[ -f /var/sd_bench_done ] && exit 0
exec > >(tee -a "$LOG") 2>&1

push_log() { gsutil -q cp "$LOG" "$OUT/run.log" || true; }
finish() {
  echo "=== finishing: $1 $(date -u)"
  nvidia-smi || true
  cd /opt/sd_bench 2>/dev/null && gsutil -q -m cp -r results "$OUT/" || true
  echo "$1" | gsutil -q cp - "$OUT/STATUS"
  push_log
  touch /var/sd_bench_done
  shutdown -h now
}
trap 'finish FAILED' ERR

echo "=== start $(date -u) model=$MODEL draft=$DRAFT"
echo RUNNING | gsutil -q cp - "$OUT/STATUS"
( while true; do sleep 60; push_log; done ) &

# wait for the GPU driver (Deep Learning VM installs it on first boot)
for i in $(seq 1 60); do nvidia-smi >/dev/null 2>&1 && break; sleep 10; done
nvidia-smi

# Triton JIT-compiles a C helper at vLLM startup and needs Python.h (python3-dev)
apt-get update -q
apt-get -o DPkg::Lock::Timeout=600 install -y -q python3-dev python3-venv build-essential
python3 -m venv /opt/venv
. /opt/venv/bin/activate
pip install -q --upgrade pip
pip install -q vllm httpx aiohttp
python -c "import vllm; print('vllm', vllm.__version__)"
for M in "$MODEL" "$DRAFT"; do
  python -c "from huggingface_hub import snapshot_download as s; s('$M', allow_patterns=['*.json','*.safetensors','tokenizer*'])" || true
done
push_log

# Wait up to 45 min for this run's bundle (code + shared-v1 data + plan.sh), made by make_bundle.sh.
BUNDLE="$OUT/sd_bench.tar.gz"
for i in $(seq 1 90); do gsutil -q stat "$BUNDLE" && break; echo "waiting for $BUNDLE"; sleep 30; done
mkdir -p /opt && cd /opt
gsutil -q cp "$BUNDLE" . && tar xzf sd_bench.tar.gz
cd /opt/sd_bench
ls -la . data

export VLLM_SERVER_DEV_MODE=1 HF_HUB_ENABLE_HF_TRANSFER=0 PYTHONUNBUFFERED=1
push_results() { gsutil -q -m cp -r results "$OUT/" || true; push_log; }
if [ ! -f plan.sh ]; then echo "no plan.sh in bundle"; finish FAILED; fi
echo "=== running plan.sh"; cat plan.sh
. ./plan.sh
finish DONE
