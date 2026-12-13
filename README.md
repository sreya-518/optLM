# optLM

Serving experiments for Llama 3.1 8B Instruct under bursty chat and agent traffic.
The project measures latency, throughput, memory use and cost across four serving
optimizations on an NVIDIA L4, with A100 vLLM/SGLang and L4 SGLang comparisons.

See the [results and evidence index](docs/RESULTS_INDEX.md) for every workstream,
including the three-repeat ablation shares and both serving engines on A100.

| Directory | Contents |
| --- | --- |
| [docs](docs/) | Project abstract and GCP setup instructions |
| [traffic](traffic/README.md) | Shared datasets, preparation, bundle verification and bursty replay |
| [ablations](ablations/README.md) | All 16 CPKS combinations, four configurations per person, shared runner and reports |
| [contbatching](contbatching/README.md) | Continuous versus static admission, Hugging Face baseline and [results](contbatching/RESULTS.md) |
| [pagedattention](pagedattention/README.md) | PagedAttention versus reservation-based concurrency limits and [results](pagedattention/RESULTS.md) |
| [prefixcaching](prefixcaching/README.md) | Prefix caching off/on, [results](prefixcaching/RESULTS.md) and [replay validation](prefixcaching/VALIDATION.md) |
| [speculativedecoding](speculativedecoding/README.md) | Speculative decoding, draft-model memory fit and [results](speculativedecoding/RESULTS.md) |
| [hypotheses](hypotheses/README.md) | One folder per hypothesis (H1–H4): status, answer so far, analysis and figures |
| [cost](cost/README.md) | [$ per 1,000 requests table](cost/cost_table.md) and a monthly cost calculator for a team's traffic |

The earlier Qwen static/continuous batching proof of concept is retained in
[contbatching/POC_Cont_Batching.ipynb](contbatching/POC_Cont_Batching.ipynb).

## Shared workload

The frozen team workload is checked into this private repository at
`traffic/data/shared-v1`.

| Workload | Inputs | Offered-rate unit |
| --- | --- | --- |
| Chat | 1,000 independent first-turn LMSYS requests | Requests/s |
| Agent | 200 Llama-recorded HotpotQA/Wikipedia sessions, containing 1,002 model requests | Session starts/s |

Agent steps wait for the preceding response and recorded tool delay. Both
workloads use pre-rendered Llama prompts, recorded output lengths and frozen
BurstGPT arrivals. The shared rate grid is **0.5, 1, 2, 4 and 8**. See
[DATASETS.md](traffic/DATASETS.md) for provenance, terms and the bundle ID.
From the repository root, verify the bundle before an experiment:

```bash
python -m traffic.bundle verify traffic/data/shared-v1
```

Verification uses the Python standard library and supports Python 3.10 or newer.
All workstreams should use this exact bundle, its complete request order and its
saved arrival schedules. Some workstreams also report shorter subsets or derived
rates; their result documents identify those differences. Source downloads,
preparation attempts, local environments, credentials and raw benchmark runs are
ignored by Git.

## Experiment protocol and results

The shared setup uses Llama 3.1 8B Instruct in BF16, vLLM 0.31.0, an 8,192-token
context limit and a fixed **26,112-token KV budget**
(**3,422,552,064 bytes / 3.1875 GiB**). Draft-model speculative decoding reports
its memory-budget exception separately. The latency targets are p99 TTFT ≤2 s
and p99 per-request average TPOT ≤100 ms. Shared-budget cost calculations use the
team's **$0.71/hour** reference L4 price, rather than actual regional VM billing.

Results are maintained within each workstream; sample counts, capacity searches
and throughput normalization differ, so consult the methodology before comparing
their tables. The Hugging Face baseline is a matched 200-chat-request full-load
comparison, separate from full-workload SLO capacity measurements.

Prefix caching has **three locally verified repeats** across both workloads,
all five rates and both cache settings: **60 trials / 60,060 requests** with no
request or metrics errors. The final three-repeat means and sample standard
deviations are reported in the workstream results. Earlier 2 GiB pilots are preserved below the latest shared-budget
results in [RESULTS.md](prefixcaching/RESULTS.md).

## Running experiments

Start with [GCP_SETUP.md](docs/GCP_SETUP.md), then follow the relevant workstream's
README for dependencies, server settings and commands. Run inference benchmarks
on the GPU VM so laptop network latency does not affect measurements. Run one
GPU experiment at a time, preserve its protocol and raw results, and stop the
VM when finished. VM creation commands start paid resources; retained disks,
snapshots and networking can continue to incur charges after a VM stops.

## Reproducing results

Every table and figure in the report can be rebuilt **on a laptop, without a GPU**,
from the trial logs committed in this repository. Only re-running the experiments
themselves needs a GPU.

**Laptop requirements:** Python 3.10 or newer (standard library only). To build the
figures you also need [tectonic](https://tectonic-typesetting.github.io)
(`brew install tectonic`; it downloads LaTeX packages on its first run, so it needs
internet once) and optionally poppler (`brew install poppler`) for the PNG copies.
Run all commands from the repository root.

### Rebuild from committed logs (no GPU)

| Result in the report | Command | Output |
| --- | --- | --- |
| Traffic bundle integrity | `python -m traffic.bundle verify traffic/data/shared-v1` | pass/fail |
| Ablation figures: cumulative view and all 16 CPKS configurations (480 trials) | `python3 ablations/plot_capacity.py && bash hypotheses/style/build_figures.sh` | `ablations/figures/ablation_{cumulative,capacity}.pdf` |
| Leave-one-out table and cost per million tokens / per 1,000 requests / per 1,000 sessions | `python3 cost/cost_table.py` | `cost/cost_table.md`, `cost/index.html` |
| Monthly cost calculator | `python3 cost/calculator.py --chat 200000 --agent 20000` | printed table |
| H3 figure: speculation off vs. n-gram vs. 1B draft | `bash hypotheses/style/build_figures.sh` | `hypotheses/H3/figures/h3_cost.pdf` (data from [speculativedecoding/RESULTS.md](speculativedecoding/RESULTS.md)) |
| H4 tables and figures: L4 vs. A100, vLLM vs. SGLang | `python3 hypotheses/H4/analyze_h4.py && bash hypotheses/style/build_figures.sh` | `hypotheses/H4/summary.md`, `trials.csv`, `figures/h4_*.pdf` |
| Unit tests for the runners | `python -m unittest ablations.test_ablation contbatching.test_contbatching -v` | test report |

The analysis scripts rebuild the committed tables and data files exactly. The rebuilt
figure PDFs match the committed ones except for an embedded build timestamp.

### Re-run the experiments (GPU required)

These start paid Google Cloud resources. Follow [docs/GCP_SETUP.md](docs/GCP_SETUP.md)
first. Model weights are not in this repository: the VM downloads
[meta-llama/Llama-3.1-8B-Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct)
from Hugging Face, which requires accepting Meta's license and running `hf auth login`.

| Experiment | GPU | Entry point |
| --- | --- | --- |
| Four-factor ablation, all 16 CPKS configurations × 2 workloads × 5 rates × 3 repeats | 1× L4 (24 GB) | `python -m ablations.run`; see [ablations/README.md](ablations/README.md) |
| Continuous batching and Hugging Face baseline | 1× L4 | [contbatching/README.md](contbatching/README.md) |
| PagedAttention | 1× L4 | [pagedattention/README.md](pagedattention/README.md) |
| Prefix caching | 1× L4 | [prefixcaching/README.md](prefixcaching/README.md) |
| Speculative decoding (sd-r2, sd-r3) | 1× L4 | `speculativedecoding/vm/plan_sd_r{2,3}.sh`; see [speculativedecoding/README.md](speculativedecoding/README.md) |
| H4: SGLang on the L4 | 1× L4 | `speculativedecoding/l4/run_l4_sglang.py` |
| H4: vLLM and SGLang on the A100 | 1× A100 (40 GB) | `speculativedecoding/a100/run_a100.py`, `run_a100_sglang.py` |

Copy new trial logs into the matching `logs/` folder, then run the laptop commands
above to rebuild the tables and figures. Results from new runs will vary slightly
from ours; the committed logs are the ones used in the report.
