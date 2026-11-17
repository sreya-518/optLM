# Prefix caching

GCP helper scripts live in `scripts/`. They use your existing `gcloud` login and
pass the project explicitly on every cloud command; no login or global project
switch is performed.

From the repository root:

```bash
cp prefixcaching/.env.example prefixcaching/.env
# Set GCP_PROJECT_ID in prefixcaching/.env to your actual project ID.
bash prefixcaching/scripts/gcp.sh create
bash prefixcaching/scripts/gcp.sh ssh
```

You can also export `GCP_PROJECT_ID` without creating an `.env` file. If present,
the `.env` file is sourced as shell configuration and its values take precedence.
`GCP_ZONE` defaults to `us-west4-a` and is the preferred first creation attempt.
`GCP_VM_NAME` defaults to `optlm`; set it to a replacement VM's name after a
snapshot migration so the original can remain intact.
On capacity or regional quota errors, creation tries the other PagedAttention
candidate zones across `us-west4`, `us-central1`, `us-east4`, `us-east1`, and
`us-west1`. It tries Spot across all candidate zones first, then Standard across
the same zones if every Spot attempt fails. Duplicate zones are skipped per pass.
Global GPU quota and permission/configuration errors stop immediately.
The private `.env` file is ignored by Git. Don't put HF tokens in it; use the
interactive HF login on each machine that needs access.

`create` provisions the `optlm` L4 VM, reuses the regional NAT and IAP rule
when present, and prepares NAT once per attempted region. It assumes the same `default`
VPC/subnet used by the PagedAttention setup. GPU quota and IAP permissions are
still required. It creates infrastructure only; follow
[GCP_SETUP.md](../docs/GCP_SETUP.md#4-ssh-in-install-vllm-and-authenticate-hf-on-the-vm)
to install and start the Llama inference server.

SSH, start, stop, and tunnel commands discover the VM's actual zone, even if
fallback creation succeeded outside the preferred zone. For manual gcloud calls:

```bash
GCP_ZONE=$(bash prefixcaching/scripts/gcp.sh zone)
```

The helper refuses ambiguous duplicate VM names and returns a failure if every
candidate zone is exhausted. Networking resources created in unsuccessful
regions remain; retained NAT resources can incur charges. No cleanup or VM
deletion is performed automatically.

Spot VMs can be preempted before the four-hour limit. The disk is retained with
the `STOP` termination action, but running recording/benchmark processes stop;
they do not automatically resume. Existing VMs keep their provisioning model.

After starting the server on the VM, keep this running in another laptop terminal:

```bash
bash prefixcaching/scripts/gcp.sh tunnel
```

The local inference URL is `http://127.0.0.1:8000`.

```bash
bash prefixcaching/scripts/gcp.sh stop
bash prefixcaching/scripts/gcp.sh start
```

New VMs created by this helper automatically **stop after four hours of runtime**,
including setup time, and retain their 150 GB disks. The current `optlm-standard`
VM was separately configured for six hours per start. This is not inactivity detection. Stopping preserves
files but ends the server process; after a VM restart, start vLLM again using the
same saved model revision. Disk and retained networking charges can continue.
The helper has no delete action and never runs any PagedAttention scripts.

Local command checks (no real GCP requests):

```bash
python3 -m unittest discover -s prefixcaching/scripts -p 'test_*.py' -v
```

## Prefix-caching benchmark

The benchmark compares vLLM prefix caching **off vs on**, using the exact same
frozen chat or agent workload and BurstGPT schedules. Run it **on the GPU VM**,
from the repository root. It manages its own model server on port 8012 and changes
only the prefix-cache flag between configurations. Stop the recording vLLM
process first (Ctrl-C inside its tmux session); keep the VM running. Do not run
other inference jobs on that GPU during a trial.

Prerequisites:

- Copy or clone this repository, including the checked-in private
  `traffic/data/shared-v1` bundle, onto the VM. Local credentials, other traffic
  downloads and raw result directories are ignored by Git.
- Authenticate HF on the VM for the bundle's Llama model.
- Install into the VM's isolated vLLM environment:

```bash
source ~/optlm-serve/bin/activate
pip install -r prefixcaching/requirements.txt
python -m traffic.bundle verify traffic/data/shared-v1
```

`prefixcaching/requirements.txt` is for the NVIDIA VM; don't install vLLM into
the laptop's traffic-preparation environment.

Run one paired trial at one rate and repeat index:

```bash
# Set this to the consistent hourly GPU/VM cost used in your team's analysis.
export OPTLM_HOURLY_PRICE=YOUR_HOURLY_COST_IN_USD

python -m prefixcaching.benchmark run \
  --bundle traffic/data/shared-v1 --workload chat --rate 1 --repeat 0 \
  --kv-cache-bytes 3422552064 --hourly-price "$OPTLM_HOURLY_PRICE" \
  --out prefixcaching/results/sweep-kv26112/chat-r1-repeat0
```

The shared KV budget is **3,422,552,064 bytes (3.1875 GiB)**, equivalent to
**26,112 tokens** for Llama 3.1 8B with BF16 KV storage at 128 KiB/token. This is
also the CLI default. It follows the team's L4 allocation and still requires a
startup check and fresh pilots on this server. Keep that exact value for both
cache configurations, both workloads, every rate, and all repeats. Startup fails
if the budget/context cannot fit; the runner never silently changes context,
precision, or KV allocation. A fixed byte budget prevents differences in
automatically inferred cache sizes from confounding the on/off comparison.
Model weights and tokenizer are pinned to the bundle's commit. Graph execution,
continuous batching, and PagedAttention remain enabled at their vLLM defaults.
Speculative decoding is not enabled; this is the isolated prefix-cache ablation,
not a claim to measure a full four-optimization setup.

The terminal shows the current cache phase, server startup/readiness, warm-up
counts, and measured replay progress every 15 seconds. Replay progress reports
finished requests (including errors), sent requests, active requests, errors and
elapsed time; warm-up is excluded. The same timestamped messages, result paths
and any failure traceback are saved in the output directory's `progress.log`.
Use `tail -f OUTPUT_DIRECTORY/progress.log` from another terminal to follow a run.
Startup messages point to the full vLLM server logs. The last scheduled arrival
is reported at replay start; remaining responses and dependent agent steps may
finish later.

Each invocation runs both configurations, alternating their order by repeat
index (off/on for even indices, on/off for odd). Each configuration gets a fresh
server and 20 sequential warm-up requests, excluded from measurement. Warm-up
uses existing prompt text with output capped at 16 tokens. For cache-on, the
runner requires a successful cache reset after warm-up; it never falls back to
contaminated measurements. The measured replay uses every original prompt and
output length. There are no retries, random samples, or altered arrival times.
Agents start sessions at the frozen times and wait for each preceding response
and recorded tool delay before the next step.

Sweep both `chat` and `agent`, rates **0.5, 1, 2, 4, 8**, and repeat indices
**0, 1, 2**, choosing a unique output directory for every invocation. Repeat the
example command with those values, or run a shell loop while monitoring the VM's
runtime. The full sweep can exceed one VM run, so split it into batches. A chat
pair at 0.5 requests/s has about 67 minutes of scheduled traffic alone, before
warm-up, server starts, and response drain. The runner never edits the VM's
configured stop policy. It refuses to overwrite existing output directories;
partial results and logs survive a failure, and the failed pair must be rerun in
a fresh directory. Collect partial trials separately from the final report tree
to avoid accidentally mixing or duplicating them.

Per-pair outputs:

- `protocol.json`: bundle ID, model revision, vLLM/httpx versions, GPU type,
  driver, context, fixed KV budget, cost assumption, and code hashes.
- `server-off.log`, `server-on.log`: model startup and runtime logs.
- `trial-off.json`, `trial-on.json`: every request's timings/errors, summary,
  engine command, cache-counter snapshots, and measured cache-hit rate,
  preemptions, sampled peak KV fraction, and running-request peak.

TTFT p99 must be at most **2 s**, and per-request average TPOT p99 at most
**100 ms**. TPOT is `(response latency - TTFT) / (output tokens - 1)`;
single-token outputs have no TPOT. Streamed token usage is required. Failed or
unsent requests, metrics failures, and inconsistent counters prevent a trial
from passing the SLO. Raw request data is retained when metrics sampling fails.
The client records dispatch lateness; inspect it to ensure client overload is
not delaying offered traffic. KV/running peaks are sampled every 0.5 s and may
miss shorter peaks. Hit rates use counter deltas, excluding warm-up.

Throughput uses completed output tokens divided by replay wall time, including
arrival ramp-up and response drain. Startup and warm-up are excluded. Cost is
`hourly_price / (output_tokens_per_second * 3600) * 1,000,000`; dollars per 1,000
requests is also reported. Record whether your price includes the entire VM or
only the GPU, and keep that convention consistent across workstreams.

After collecting the complete grid:

```bash
python -m prefixcaching.benchmark report prefixcaching/results/sweep-kv26112 --repeats 3 \
  > prefixcaching/results/sweep-kv26112/report.json
```

The report chooses the highest tested SLO-passing rate for each repeat and
configuration, then reports mean and sample standard deviation for throughput
and costs at those capacities. Capacity is over the **frozen rate grid**; there
is no bisection or invented schedule. A passing maximum rate is marked
`at_grid_ceiling`, because the true capacity may be higher. Missing rates/repeats
produce incomplete summaries, not claimed capacity savings. If no tested rate
passes, capacity is null. Mixed protocols and duplicate trials are rejected.
Cost saving is `1 - mean(cache_on_cost) / mean(cache_off_cost)` and is emitted
only when both complete sweeps have valid capacity results.

Keep pilots and interrupted attempts outside `sweep-kv26112` so the report contains
one trial per workload, cache setting, rate and repeat. Update [RESULTS.md](RESULTS.md)
as new measurements are reviewed; the current file summarizes both L4 pilots.
Those initial pilots used 2 GiB. Rerun the pilots with the shared 26,112-token
budget before the sweep, and keep each KV budget's results in its own directory.

This pipeline has no dependency on `pagedattention/` and never changes its files.
It does not provision a GPU or start a paid GCP job when you run local checks:

```bash
traffic/.venv/bin/python -m unittest discover -s prefixcaching -p 'test_benchmark.py' -v
```
