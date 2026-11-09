#!/bin/bash
# Runs once on the L4 VM: fetch pa_bench, run the first PagedAttention test,
# upload results to GCS, then power off. A Google-side max-run-duration
# deletes the VM regardless after 2 hours.
set -uE
BUCKET=$(curl -s -H "Metadata-Flavor: Google" http://metadata.google.internal/computeMetadata/v1/instance/attributes/bucket)
RUN=$(curl -s -H "Metadata-Flavor: Google" http://metadata.google.internal/computeMetadata/v1/instance/attributes/run_id)
MODEL=$(curl -s -H "Metadata-Flavor: Google" http://metadata.google.internal/computeMetadata/v1/instance/attributes/model)
OUT="gs://$BUCKET/runs/$RUN"
LOG=/var/log/pa_bench.log
[ -f /var/pa_bench_done ] && exit 0
exec > >(tee -a "$LOG") 2>&1

push_log() { gsutil -q cp "$LOG" "$OUT/run.log" || true; }
finish() {
  echo "=== finishing: $1 $(date -u)"
  nvidia-smi || true
  cd /opt/pa_bench 2>/dev/null && gsutil -q -m cp -r results "$OUT/" || true
  echo "$1" | gsutil -q cp - "$OUT/STATUS"
  push_log
  touch /var/pa_bench_done
  shutdown -h now
}
trap 'finish FAILED' ERR

echo "=== start $(date -u) model=$MODEL"
echo RUNNING | gsutil -q cp - "$OUT/STATUS"
# background log uploader so progress is visible from outside
( while true; do sleep 60; push_log; done ) &

# wait for the GPU driver (Deep Learning VM installs it on first boot)
for i in $(seq 1 60); do nvidia-smi >/dev/null 2>&1 && break; sleep 10; done
nvidia-smi

mkdir -p /opt && cd /opt
gsutil -q cp "gs://$BUCKET/pa_bench.tar.gz" . && tar xzf pa_bench.tar.gz
cd /opt/pa_bench
# Triton JIT-compiles a C helper at vLLM startup and needs Python.h (python3-dev)
apt-get update -q
apt-get -o DPkg::Lock::Timeout=600 install -y -q python3-dev python3-venv build-essential
python3 -m venv /opt/venv
. /opt/venv/bin/activate
pip install -q --upgrade pip
pip install -q vllm httpx aiohttp
python -c "import vllm; print('vllm', vllm.__version__)"
push_log

export VLLM_SERVER_DEV_MODE=1 HF_HUB_ENABLE_HF_TRANSFER=0
python make_synthetic.py --chat 300 --sessions 60

COMMON="--gpu L4 --model $MODEL --max-model-len 8192"
python experiments.py kv-budget $COMMON
push_log
python experiments.py paged-vs-static $COMMON --workload chat --n 50
finish DONE
