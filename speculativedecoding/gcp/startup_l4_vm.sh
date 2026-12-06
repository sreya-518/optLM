#!/bin/bash
# OptLM four-factor ablation VM (team protocol: vLLM 0.31.0, pinned env from sd-r3 freeze,
# meta-llama/Llama-3.1-8B-Instruct @ bundle revision). Results sync to GCS every 2 min.
set -uE
md() { curl -s -H "Metadata-Flavor: Google" "http://metadata.google.internal/computeMetadata/v1/instance/attributes/$1"; }
BUCKET=$(md bucket); RUN=$(md run_id)
OUT="gs://$BUCKET/runs/$RUN"; LOG=/var/log/abl.log
MODEL=meta-llama/Llama-3.1-8B-Instruct; REV=0e9e39f249a16976918f6564b8830bc894c89659
CACHE="gs://$BUCKET/hf-cache/llama31-8b-instruct-$REV"
[ -f /var/abl_done ] && exit 0
exec > >(tee -a "$LOG") 2>&1
st() { echo "$1" | gsutil -q cp - "$OUT/STATUS"; echo "=== STATUS $1 $(date -u)"; }
push() { gsutil -q cp "$LOG" "$OUT/run.log" || true
         [ -d /opt/optlm/ablations/results ] && gsutil -q -m rsync -r /opt/optlm/ablations/results "$OUT/results" || true; }
finish() { st "$1"; push; rm -f /opt/hf/token; touch /var/abl_done; shutdown -h now; }
trap 'finish FAILED' ERR
st BOOTING
( while true; do sleep 120; push; done ) &

for i in $(seq 1 60); do nvidia-smi >/dev/null 2>&1 && break; sleep 10; done
nvidia-smi
apt-get update -q
apt-get -o DPkg::Lock::Timeout=600 install -y -q python3-dev python3-venv build-essential tmux

# code + data bundle (repo @ ee97780: ablations, contbatching, prefixcaching, traffic, sd-r3 freeze)
for i in $(seq 1 120); do gsutil -q stat "$OUT/abl.tar.gz" && break; sleep 30; done
mkdir -p /opt/optlm && cd /opt/optlm && gsutil -q cp "$OUT/abl.tar.gz" /tmp/ && tar xzf /tmp/abl.tar.gz
grep -vE '^(-e |#)| @ ' speculativedecoding/logs/sd-r3/server-environment.txt > /opt/constraints.txt

python3 -m venv /opt/venv && . /opt/venv/bin/activate
pip install -q --upgrade pip
pip install -q -c /opt/constraints.txt huggingface_hub
export HF_HOME=/opt/hf; mkdir -p $HF_HOME
st INSTALLING
pip install -q -c /opt/constraints.txt 'vllm==0.31.0' uvicorn httpx -r prefixcaching/requirements.txt
python -m pip freeze > /opt/server-environment.txt; nvidia-smi > /opt/gpu.txt
gsutil -q cp /opt/server-environment.txt /opt/gpu.txt "$OUT/"
diff <(sort /opt/constraints.txt) <(sort /opt/server-environment.txt) > /opt/env-diff.txt || true
gsutil -q cp /opt/env-diff.txt "$OUT/"

# model: from the project's GCS cache if a previous VM filled it, else download with a login done by hand
if gsutil -q stat "$CACHE/DONE"; then
  mkdir -p $HF_HOME/hub && gsutil -q -m rsync -r "$CACHE/hub" $HF_HOME/hub
else
  st NEEDS_HF_LOGIN
  until [ -s $HF_HOME/token ]; do sleep 15; done
  st DOWNLOADING_MODEL
  python -c "from huggingface_hub import snapshot_download as s; print(s('$MODEL', revision='$REV', allow_patterns=['*.json','*.safetensors','tokenizer*']))"
  gsutil -q -m rsync -r $HF_HOME/hub "$CACHE/hub" && echo ok | gsutil -q cp - "$CACHE/DONE"
fi
rm -f $HF_HOME/token
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
st RUNNING
cd /opt/optlm
. ./plan.sh
finish DONE
