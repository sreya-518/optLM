# Llama recording server on GCP

This follows the L4, private-network, and CUDA-image choices in
`pagedattention/gcp/`, without changing or running those scripts. This guide uses
`prefixcaching/scripts/gcp.sh` to manage the separate `optlm` recording VM.
It automatically stops after four hours of runtime and retains its boot disk.

Run the cloud commands from a laptop terminal with the Google Cloud CLI installed.
Your existing GCP authentication is reused. Cloud Shell can do provisioning, but
the SSH tunnel must run on the same laptop as traffic preparation.

## 1. Configure your project

From the repository root:

```bash
cp prefixcaching/.env.example prefixcaching/.env
# Edit prefixcaching/.env and set GCP_PROJECT_ID to your actual project ID.
```

`GCP_VM_NAME` defaults to `optlm`; set it to the replacement name after a snapshot
migration. SSH/start/stop/tunnel then manage that VM while the original stays intact.

`GCP_ZONE` defaults to `us-west4-a`, where the existing results report a successful
L4 run. It is the preferred first attempt; creation automatically tries the
other candidate L4 zones on capacity or regional quota errors. The scripts pass the project explicitly
and do not change the global gcloud configuration. The `.env` file is ignored
by Git; exported variables also work when no `.env` file exists.

Your account needs GPU VM/network creation permissions, SSH access, and IAP TCP
forwarding (`roles/iap.tunnelResourceAccessor`). If OS Login is enforced, you
need appropriate OS Login access, including sudo for setup. The project needs
regional L4 GPU quota; credits do not guarantee quota or capacity. See
[Google's G2 guide](https://docs.cloud.google.com/compute/docs/gpus/create-gpu-vm-g-series)
and [IAP requirements](https://docs.cloud.google.com/iap/docs/using-tcp-forwarding).

## 2. Create networking and the VM

```bash
bash prefixcaching/scripts/gcp.sh create
```

This creates missing regional `nat-r` / `nat-c` resources on the `default` VPC,
enables private Google access on the default regional subnet, and creates the
`optlm-iap-ssh` rule if absent. It preserves existing NATs and VMs and stops on
cloud permission errors. It tries Spot across all candidate zones, then Standard,
and prepares
NAT once per attempted region. Inspect existing resources if their configuration differs
from the project's original setup.

The VM has no external IP. NAT permits pip/HF downloads; IAP permits SSH from
Google's documented `35.235.240.0/20` source range. Inference will bind to loopback
and travel through SSH; port 8000 is not opened in the VPC firewall. See
[Google's IAP documentation](https://docs.cloud.google.com/iap/docs/using-tcp-forwarding).

## 3. VM settings and provenance

The script uses `g2-standard-8` (one 24 GB L4, 32 GB host RAM), a 150 GB boot disk,
and the same `common-cu129-ubuntu-2204-nvidia-580` image family as the existing
scripts. This family is listed in the
[Deep Learning VM catalog](https://docs.cloud.google.com/deep-learning-vm/docs/images).
Spot is preferred; Standard is the fallback after all Spot zones fail. Spot VMs
can be preempted during recording or benchmarking, and jobs do not automatically
resume. The four-hour runtime limit includes setup/download time and uses `STOP`, preserving the disk.
It is not an inactivity timer. See
[VM runtime limits](https://docs.cloud.google.com/compute/docs/instances/limit-vm-runtime).

Creation tries your preferred zone first, then the other PagedAttention candidate
zones across five regions. It retries capacity and regional quota failures but
stops on global GPU quota or permission/configuration errors. Control commands
discover the winning zone automatically; `gcp.sh zone` prints it for manual calls.
The helper does not reconfigure an existing VM or its stop policy. NAT resources
created in unsuccessful regions remain and can incur charges.

Save the resolved image and VM configuration locally:

```bash
set -a
source prefixcaching/.env
set +a
GCP_ZONE=$(bash prefixcaching/scripts/gcp.sh zone)
mkdir -p traffic/data
gcloud --project="$GCP_PROJECT_ID" compute instances describe "${GCP_VM_NAME:-optlm}" \
  --zone="$GCP_ZONE" --format=json > traffic/data/llama-vm.json
gcloud --project="$GCP_PROJECT_ID" compute disks describe "${GCP_VM_NAME:-optlm}" \
  --zone="$GCP_ZONE" --format=json > traffic/data/llama-boot-disk.json
```

## 4. SSH in, install vLLM, and authenticate HF on the VM

From your laptop:

```bash
bash prefixcaching/scripts/gcp.sh ssh
```

Inside the VM:

```bash
nvidia-smi
sudo apt-get update
sudo apt-get install -y python3-dev python3-venv build-essential tmux
python3 -m venv ~/optlm-serve
source ~/optlm-serve/bin/activate
python -m pip install --upgrade pip
python -m pip install 'vllm==0.31.0'
hf auth login
```

The version pin matches `pagedattention/RESULTS.md`; it does not imply this Llama
configuration has already been tested. Use the isolated environment recommended
by [vLLM's installation guide](https://docs.vllm.ai/en/latest/getting_started/installation/gpu/).
If `nvidia-smi` fails while the image is initializing, wait for driver setup and
retry before installing/running vLLM.

**Laptop HF authentication is separate from VM authentication.** Authenticate on
both. Your account must have approved access to
[Llama 3.1 8B Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct);
the laptop also needs [LMSYS access](https://huggingface.co/datasets/lmsys/lmsys-chat-1m).
Enter the token at the interactive prompt, not in VM metadata or command history.

Resolve and save the model commit once:

```bash
python -c 'from huggingface_hub import HfApi; print(HfApi().model_info("meta-llama/Llama-3.1-8B-Instruct").sha)' \
  > ~/optlm-model-revision.txt
python -m pip freeze > ~/optlm-server-environment.txt
nvidia-smi > ~/optlm-gpu.txt
cat ~/optlm-model-revision.txt
```

## 5. Start the server in tmux

Inside the VM:

```bash
tmux new -s llama
```

Inside that tmux session:

```bash
source ~/optlm-serve/bin/activate
OPTLM_MODEL_REVISION=$(cat ~/optlm-model-revision.txt)
vllm serve meta-llama/Llama-3.1-8B-Instruct \
  --revision "$OPTLM_MODEL_REVISION" --tokenizer-revision "$OPTLM_MODEL_REVISION" \
  --host 127.0.0.1 --port 8000 \
  --dtype bfloat16 --max-model-len 8192 \
  --gpu-memory-utilization 0.90 --max-num-seqs 4 \
  --enforce-eager --enable-prefix-caching \
  2>&1 | tee ~/optlm.log
```

Wait for the server to report that application startup is complete. Cold model
downloads and initialization can take several minutes. Detach with **Ctrl-B,
then D**; the server continues running. Reattach with `tmux attach -t llama`.

The command below binds only to loopback. BF16 and an 8,192-token context match
the data pipeline. Four active sequences and eager execution reduce recording
startup/memory overhead. These are **recording settings**, not the configuration
for measuring serving-optimization performance. Do not run other GPU jobs on
this VM during recording.

## 6. Open the laptop tunnel and check the server

In a new laptop terminal, keep this running:

```bash
bash prefixcaching/scripts/gcp.sh tunnel
```

In another laptop terminal:

```bash
curl --fail http://127.0.0.1:8000/health
curl --fail http://127.0.0.1:8000/v1/models
curl --fail http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"meta-llama/Llama-3.1-8B-Instruct","prompt":"The capital of France is","max_tokens":16,"temperature":0}'
```

The health endpoint can return an empty successful response. The models endpoint
must list the exact model ID used above. Your preparation URL is now
**`http://127.0.0.1:8000`**, not the VM's private IP. See Google's
[SSH port-forwarding examples](https://docs.cloud.google.com/sdk/gcloud/reference/compute/ssh).

## 7. Record a small pilot, then the full workloads

From the local repository root, retrieve the server revision and environment:

```bash
set -a
source prefixcaching/.env
set +a
GCP_ZONE=$(bash prefixcaching/scripts/gcp.sh zone)
mkdir -p traffic/data
gcloud --project="$GCP_PROJECT_ID" compute scp --zone="$GCP_ZONE" --tunnel-through-iap \
  "${GCP_VM_NAME:-optlm}:optlm-model-revision.txt" traffic/data/llama-model-revision.txt
gcloud --project="$GCP_PROJECT_ID" compute scp --zone="$GCP_ZONE" --tunnel-through-iap \
  "${GCP_VM_NAME:-optlm}:optlm-server-environment.txt" traffic/data/llama-server-environment.txt
gcloud --project="$GCP_PROJECT_ID" compute scp --zone="$GCP_ZONE" --tunnel-through-iap \
  "${GCP_VM_NAME:-optlm}:optlm-gpu.txt" traffic/data/llama-gpu.txt

source traffic/.venv/bin/activate
hf auth login
OPTLM_MODEL_REVISION=$(cat traffic/data/llama-model-revision.txt)
```

First record two real sessions into a separate directory. Replace the contact
with your own email or project contact URL:

```bash
python traffic/prepare.py agent --count 2 --out traffic/data/server-pilot \
  --base-url http://127.0.0.1:8000 \
  --revision "$OPTLM_MODEL_REVISION" --recording-revision "$OPTLM_MODEL_REVISION" \
  --user-agent 'OptLM/1.0 (YOUR_CONTACT_URL_OR_EMAIL)'
```

When that succeeds, generate the final inputs locally:

```bash
python traffic/prepare.py chat --count 1000 --revision "$OPTLM_MODEL_REVISION"
python traffic/prepare.py agent --count 200 \
  --base-url http://127.0.0.1:8000 \
  --revision "$OPTLM_MODEL_REVISION" --recording-revision "$OPTLM_MODEL_REVISION" \
  --user-agent 'OptLM/1.0 (YOUR_CONTACT_URL_OR_EMAIL)'
```

Chat preparation does not call the GPU. Agent recording calls it sequentially;
the inference server produces real responses, and Wikipedia searches run on
your laptop. The frozen burst schedules are used later during benchmarking,
not while collecting agent histories. The tool delays include the laptop's
Wikipedia request time, not the laptop-to-GCP inference round trip.

Existing output files are never overwritten. If recording fails, keep its partial
raw trace and repeat the command with `--resume` and the same output directory.
If generation hits the output limit, also increase `--max-output` (for example,
to 1024); prior sessions retain their original recorded settings. The current
recorder stops on an invalid/truncated model response, search failure, context
overflow, or a session exceeding the step limit; resuming requires `--resume`.

## 8. Stop the GPU and freeze the bundle

After recording, stop the VM from your laptop:

```bash
bash prefixcaching/scripts/gcp.sh stop
```

The local prepared data survives because recording wrote it on your laptop.
The stopped VM retains the model cache and authentication on its boot disk.
Disk storage and shared NAT resources can still incur charges while the VM is
stopped; delete the VM/disk after saving needed provenance when finished with it.

Freeze the shared workload using the downloaded BurstGPT CSV:

```bash
python -m traffic.bundle build --data-dir traffic/data \
  --trace traffic/data/BurstGPT_1.csv --seed 0 --out traffic/data/shared-v1
python -m traffic.bundle verify traffic/data/shared-v1
```

See [traffic/README.md](../traffic/README.md#freeze-the-shared-bursty-workload) for the trace download
and team replay contract. Keep the VM, package, GPU, and model-revision files
alongside the private bundle when handing it to teammates.

## If setup fails

| Symptom | First check |
| --- | --- |
| VM creation: insufficient quota | Regional NVIDIA L4 and global GPU quotas |
| VM creation: unavailable resources | Automatic zone fallback runs; if all candidates fail, retry later |
| SSH/IAP permission denied | IAP tunnel role, SSH/OS Login access, firewall tag/rule |
| pip/HF downloads time out | Cloud NAT in the VM's region and default subnet coverage |
| HF 401/403 or gated repository | VM login token belongs to an approved Llama account |
| CUDA initialization fails | `nvidia-smi` works and reports the L4 before starting vLLM |
| Server cannot fit the context | Ensure no competing GPU process; keep eager mode and four sequences; retain 8,192 context unless changing preparation too |
| Laptop cannot reach port 8000 | Server running, tunnel still open, no local port conflict |

These commands were checked against the repository and current vendor
documentation, but have not been executed against your GCP account.
