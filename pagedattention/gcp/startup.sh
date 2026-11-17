#!/bin/bash
# Runs once on the L4 VM: fetch pa_bench, run the first PagedAttention test,
# upload results to GCS, then power off. A Google-side max-run-duration
# deletes the VM regardless after 3 hours.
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

# Install first, so the VM can be launched before the code+data bundle is uploaded.
# Triton JIT-compiles a C helper at vLLM startup and needs Python.h (python3-dev)
apt-get update -q
apt-get -o DPkg::Lock::Timeout=600 install -y -q python3-dev python3-venv build-essential
python3 -m venv /opt/venv
. /opt/venv/bin/activate
pip install -q --upgrade pip
pip install -q vllm httpx aiohttp
python -c "import vllm; print('vllm', vllm.__version__)"
# Pre-download the model weights while waiting for the bundle.
python -c "from huggingface_hub import snapshot_download as s; s('$MODEL', allow_patterns=['*.json','*.safetensors','tokenizer*'])" || true
push_log

# Wait up to 45 min for this run's bundle (code + Raghav's shared-v1 data).
BUNDLE="gs://$BUCKET/runs/$RUN/pa_bench.tar.gz"
for i in $(seq 1 90); do gsutil -q stat "$BUNDLE" && break; echo "waiting for $BUNDLE"; sleep 30; done
mkdir -p /opt && cd /opt
gsutil -q cp "$BUNDLE" . && tar xzf pa_bench.tar.gz
cd /opt/pa_bench

export VLLM_SERVER_DEV_MODE=1 HF_HUB_ENABLE_HF_TRANSFER=0
push_results() { gsutil -q -m cp -r results "$OUT/" || true; push_log; }
# data/ (chat.jsonl, agent.jsonl, arrivals.json) is Raghav's shared-v1 bundle, shipped in the tarball.
ls -la data
export PYTHONUNBUFFERED=1
# A bundle can carry its own plan.sh (follow-up runs); otherwise run the default sequence below.
if [ -f plan.sh ]; then echo "=== running plan.sh"; cat plan.sh; . ./plan.sh; finish DONE; fi

COMMON="--gpu L4 --model $MODEL --max-model-len 8192"
python experiments.py kv-budget $COMMON
push_results
# Measure the KV budget once and give every config the same number, so the
# static baseline doesn't drift with vLLM's per-launch memory profiling.
KV=$(python -c "import json; print(json.loads(open('results/kv-budget.jsonl').readlines()[-1])['kv_tokens_measured'])")
echo "=== using KV budget $KV tokens"
# Replay the bundle's frozen bursty arrivals; each trial covers ~2 minutes of traffic (at least 60 units).
TRIAL="--kv-tokens $KV --arrivals data/arrivals.json --n 60 --trial-seconds 120"
python experiments.py paged-vs-static $COMMON $TRIAL --workload chat
push_results
python experiments.py paged-vs-static $COMMON $TRIAL --workload agent
push_results
python experiments.py agent-concurrency $COMMON --n 40
push_results
python experiments.py block-size $COMMON $TRIAL --workload agent
finish DONE
