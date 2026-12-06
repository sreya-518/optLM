# Four-factor ablations

Raghav's completed share is committed at [logs/raghav](logs/raghav/README.md):
120 valid full-workload trials, all three repeats, with every original attempt
and all eight pilots preserved. The [repository results index](../docs/RESULTS_INDEX.md)
also links the other ablation shares and the A100/L4 engine comparisons.

Run from the repository root on the team's single-L4 GPU VM. This runner starts
and stops its own vLLM and admission gate; stop other inference jobs first.
No cloud resources are provisioned by these scripts.

## Assignments

IDs are **CPKS**, in this order: continuous batching, PagedAttention reservation
proxy, prefix caching, speculative decoding. `0` is off; `1` is on.

| Person | Four configurations |
| --- | --- |
| Sreya | `0000`, `0001`, `0010`, `0011` |
| Mikul | `0100`, `0101`, `0110`, `0111` |
| Raghav | `1000`, `1001`, `1010`, `1011` |
| Joshita | `1100`, `1101`, `1110`, `1111` |

All configurations use the same proxy hop. C-off admits static batches of up to
16 and waits for the entire batch to finish; C-on passes requests through. P-off
caps vLLM at 3 active sequences (26,112 KV tokens / 8,192 context, rounded down);
P-on explicitly allows 256. These are admission/reservation proxies: underlying
vLLM kernels remain active. K explicitly controls prefix caching. S-on always
uses four-token n-gram speculation, prompt lookup min 2 / max 4, with no extra
draft weights. Draft-model memory competition requires separate experiments.

Protocol: model and tokenizer revision from the bundle, BF16, context 8,192,
KV 3,422,552,064 bytes, seed 0, vLLM 0.31.0, one NVIDIA L4, price $0.71/hour.
The full grid is both workloads × rates 0.5, 1, 2, 4, 8 × repeats 0, 1, 2:
120 trials per person, 480 total. Chat rates are requests/s; agent rates are
session starts/s. Every full trial replays the entire frozen workload, with
no early stop, retries of measured requests, or resampled traffic. The reused
gate can retry one upstream transport failure before a response; its retry
counter is preserved in each trial's gate stats and should be inspected.

## Workflow for every person

1. Use the same agreed repository commit and VM environment. Activate the VM's
   vLLM environment and install `prefixcaching/requirements.txt`. The gate also
   needs `uvicorn`, normally installed with vLLM. Authenticate access to the
   bundle's model using your established VM setup. Do not install the GPU
   dependencies into the laptop's traffic-preparation environment.
2. Verify the bundle and preview the assignment. Replace `sreya` with your name
   in every command below (`sreya`, `mikul`, `raghav`, `joshita`).

   ```bash
   python -m traffic.bundle verify traffic/data/shared-v1
   python -m ablations.run --person sreya --dry-run
   ```

3. Run all four pilots inside tmux. Pilots use the first 20 chat requests / 4
   agent sessions at rate 1, repeat 0. They retain frozen arrival times and
   original output lengths. Inspect startup commands, metrics, request errors,
   gate stats and the speculation acceptance counters before full execution.
   Pilot latency is not a full-workload SLO estimate.

   ```bash
   python -m ablations.run --person sreya --pilot --rates 1
   ```

4. Run the full assignment, one repeat per VM session if needed. Configuration
   order rotates by repeat index. Run only one process per GPU.

   ```bash
   python -m ablations.run --person sreya --repeats 0
   python -m ablations.run --person sreya --repeats 1
   python -m ablations.run --person sreya --repeats 2
   ```

   Omit `--repeats` to run all three. Restrict work to a trial or batch using
   `--configs 0000 --workloads chat --rates 1 --repeats 0` instead of `--person`.
   This is useful around the VM's configured automatic stop. Full low-rate
   trials and overloaded response drain can take a long time; no trial timeout
   silently truncates measurements. Pilot counts do not predict full runtime.

5. Rerun the same command after an interruption. Completed valid trials are
   skipped; incomplete or failed trials get a new attempt directory. Earlier
   logs and results remain. A protocol change requires a new `--out` directory.
   A completed trial that fails the latency SLO is still valid and is skipped.
   Errors or missing required counters stop the run after preserving evidence.
   Correct their cause before retrying. Never edit result JSON to mark success.
6. Produce a local report. Missing other people's configurations are expected.
   Choose a new output directory for each report invocation.

   ```bash
   python -m ablations.report ablations/results/full --out ablations/reports/sreya
   ```

7. Copy the complete `full/` results tree and logs back using the team's existing
   transfer workflow, then stop the VM. Preserve attempt directories. Combine
   each person's tree under a distinct directory and run:

   ```bash
   python -m ablations.report collected/sreya/full collected/mikul/full \
     collected/raghav/full collected/joshita/full --out ablations/reports/team
   ```

## Artifacts and interpretation

Each trial lives under
`ablations/results/{full,pilot}/CPKS/WORKLOAD/rate-R/repeat-N/attempt-NNN/`.
It contains protocol metadata and the exact server command, progress/server/gate
logs, and `trial.json` with every request, dispatch lateness, sampled KV usage,
preemptions, gate stats, and before/after metrics. Failed attempts also retain
`failure.json`. Results are ignored by Git. Progress is logged every 15 seconds
during replay/warm-up; server startup has its own progress messages.

Every trial gets a fresh server and 20 sequential warm-up requests capped at 16
output tokens. Warm-up is excluded; enabled prefix caches and gate stats are
reset afterward. Counter differences exclude warm-up. TPOT uses generated-token
usage, not streamed chunk count. KV peaks are sampled every 0.5 seconds and can
miss shorter peaks. Startup and warm-up are excluded from throughput and cost;
arrival ramp-up, gate waiting, and response drain are included.

Reports produce `summary.json`, `summary.md`, `trials.csv`, and
`comparisons.csv`. Each comparison changes one switch while holding the other
three fixed, matched by workload, rate, and repeat. Values are **on minus off**;
negative latency/cost and positive throughput differences favor on. Comparing a
factor's effects across contexts reveals interactions. Inspect both SLO flags
and dispatch lateness before interpreting these differences.

SLO: p99 TTFT ≤2 seconds and p99 per-request average TPOT ≤100 milliseconds,
with all planned requests successful and required metrics valid. Capacity is
the highest passing tested rate, reported separately per repeat and workload.
Three-repeat means and sample standard deviations require complete grids and
a passing capacity in every repeat. No tested passing rate yields null capacity;
a passing rate 8 is a grid ceiling, not a measured upper bound. No off-grid
capacity search is performed. Reports list missing trials and invalid attempts;
mixed protocols, pilots and duplicate completed trials are rejected. Identical
code hashes, GPU description/driver and recorded package versions are required
across machines; align environments before starting the team's run.

## Live dashboard

From the laptop, run `python -m ablations.dashboard` and open
<http://localhost:8765>. The plain HTML/CSS/JS dashboard uses the existing
`gcloud` login to read `optlm-rate6` in `asia-southeast1-c`. It checks the VM
every 30 seconds while the page is open and shows the current trial, request
completion counters (excluding warm-up), repeat/configuration progress, GPU
usage and recent logs. Failed latency SLOs count as completed valid trials;
invalid attempts are shown separately. Connection failures retain the previous
snapshot with an error and its age. The dashboard cannot start or stop jobs.

The local server must stay running; Ctrl-C stops only the dashboard. Its fixed
VM and checkout location are at the top of `dashboard.py`.

## Local checks (no GPU)

```bash
python -m unittest ablations.test_ablation -v
python -m unittest contbatching.test_contbatching -v
python -m unittest ablations.test_dashboard -v
```

These exercise matrix coverage, server flags, counters, retries/resume,
protocol rejection, incomplete reports and paired comparisons. Real GPU pilots
are still required to establish that the combined switches work on vLLM 0.31.0.
