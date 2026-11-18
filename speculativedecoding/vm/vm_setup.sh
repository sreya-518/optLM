#!/bin/bash
# Run ON the VM, once, after `gcp.sh push`:   bash ~/sd_bench/vm_setup.sh
# Same steps as Raghav's docs/GCP_SETUP.md section 4: Python build deps + tmux, a venv,
# vLLM pinned to the team's 0.31.0. Also pre-downloads the 8B target and 1B draft models.
# The unsloth re-uploads are ungated copies of Meta's weights, so no Hugging Face login is needed.
set -eu
for i in $(seq 1 60); do nvidia-smi >/dev/null 2>&1 && break; echo "waiting for the GPU driver..."; sleep 10; done
nvidia-smi
sudo apt-get update -q
sudo apt-get install -y -q python3-dev python3-venv build-essential tmux
python3 -m venv ~/sd-venv
. ~/sd-venv/bin/activate
pip install -q --upgrade pip
pip install -q 'vllm==0.31.0' httpx aiohttp
python -c "import vllm; print('vllm', vllm.__version__)"
for M in unsloth/Llama-3.1-8B-Instruct unsloth/Llama-3.2-1B-Instruct; do
  python -c "from huggingface_hub import snapshot_download as s; s('$M', allow_patterns=['*.json','*.safetensors','tokenizer*'])"
done
# Provenance, saved with the results so `gcp.sh pull` brings it back.
mkdir -p ~/sd_bench/results
pip freeze > ~/sd_bench/results/server-environment.txt
nvidia-smi > ~/sd_bench/results/gpu.txt
echo "setup done"
