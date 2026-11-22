# Continuous batching (Sreya)

**Results: see [RESULTS.md](RESULTS.md).**

Measures how much continuous batching cuts the cost per output token on the
team's frozen chat and agent workloads, against static (request-level)
batching, on one L4 with Llama 3.1 8B.

| File | What it does |
| --- | --- |
| `gate.py` | Admission gate between the replay client and vLLM: `passthrough` (continuous) or `static` (batches of up to B) |
| `benchmark.py` | One sweep = one configuration across rates; finds capacity under the SLO; saves every request |
| `report.py` | Capacity, cost at capacity (mean ± sd over repeats), bootstrap 95% CIs for each p99 |
| `plots.py` | Figures and `figures/trials.csv` from saved trial files (needs `matplotlib`) |
| `RESULTS.md` | **The results write-up**, with figures in `figures/` |
| `hf_server.py` | Hugging Face Transformers baseline: a real static-batching server with the same streamed API as vLLM |
| `mock_vllm.py` | Simulated vLLM for testing without a GPU |
| `test_contbatching.py` | Tests: gate semantics, early-stop rule, schedule rescaling, replay equivalence, HF engine and API |
| [POC_Cont_Batching.ipynb](POC_Cont_Batching.ipynb) | Earlier Qwen static/continuous batching proof of concept; separate from the shared Llama experiments |

## Design, and how it answers the abstract feedback

**Identical offered workload.** Both modes replay the same frozen bundle
(`traffic/data/shared-v1`): same prompts, output lengths and arrival times, with
the team's replay scheduling. The static policy lives in the gate, on the
server side, so holding requests back changes how the *system* serves the
traffic, not the traffic itself. Waiting in the gate counts toward time to
first token, because that waiting is what static batching costs users.

**What the proxy isolates.** vLLM runs with the same settings in both modes
(same kernels, PagedAttention, fixed KV budget of 3,422,552,064 bytes, prefix-cache
setting, seed), and its concurrency is not capped. Only admission changes:
request-level vs. iteration-level batching. The gate does **not** reproduce the
padding and memory reservation of a real static engine; the Hugging Face
baseline (`hf_server.py`) measures that end to end. Continuous mode also passes through the gate
(as a passthrough), so both modes carry the same proxy hop; a `direct` run
checks that the gate adds no measurable cost (580.2 vs. 580.0 output tokens/s at
rate 4). The gate closes idle connections to vLLM after 1 s, before vLLM's 5 s
keep-alive timeout, and retries once if a connection drops before any response;
retries are counted in each trial's gate stats. Any request that still fails on
the server is flagged by the report, because it makes its trial count as failed.

**Capacity protocol.**
- **SLO:** p99 TTFT ≤ 2 s and p99 TPOT ≤ 100 ms, with the same definitions as the prefix-caching benchmark (`summarize_trial` is reused).
- **Rates:** the bundle grid (0.5, 1, 2, 4, 8), ascending until the first failure. If 0.5 fails, the rate is halved down to 0.0625. Then 2 midpoint steps between the last pass and the first fail. Off-grid arrival times are the 1.0 schedule divided by the rate, which is exactly the bundle's own formula; a test checks this against the frozen rates.
- **Trial size:** the full workload (1,000 chat requests or 200 agent sessions) at grid rates. Below the grid, the first 200 chat requests or 40 agent sessions (about 200 requests), so one trial stays under about an hour.
- **Overload:** a trial stops once its p99 TTFT is certain to exceed 2 s (for 1,000 requests, the 11th request over 2 s), so the verdict equals a full run and overloaded trials do not burn GPU time. Remaining requests are recorded as not sent.
- **Uncertainty:** 3 repeats per configuration (mean ± sd), plus bootstrap 95% CIs for each p99. A p99 from 200 requests rests on its 2–3 largest values, so the CI is reported next to it.

**Hugging Face baseline.** `hf_server.py` serves Llama 3.1 8B (same revision,
BF16, greedy, fixed output lengths) with plain Transformers: up to B queued
requests are left-padded into one batch, every row decodes until the longest
request in the batch is done, the KV cache is one contiguous tensor per batch,
and there is no PagedAttention, CUDA graph or prefix cache. It speaks the same
streamed API, so the same replay and benchmark drive it with no gate (`--mode hf`).
Static systems fail the 2 s TTFT target at every rate, so cost is compared at
**full load**: all systems get the same 200 chat requests at rate 8 (every
system is saturated except continuous vLLM, whose number is therefore a lower
bound on its peak), and the report converts the best tokens/s into $ per million
output tokens. The first 200 requests have output lengths like the full set
(mean 173 vs. 168 tokens; p90 415 vs. 414) and somewhat shorter prompts (mean
89 vs. 107 tokens); `python -m contbatching.report --subset 200` prints this.

## Run on the GPU VM

From `~/optLM`, with `source ~/optlm-serve/bin/activate`. **Stop any other vLLM
first** (for example the smoke-test server in tmux), because each sweep starts
its own vLLM on port 8012 and the GPU fits only one.

```bash
python -m unittest contbatching.test_contbatching -v      # about 20 s, no GPU needed
```

**Pilot (about 30 minutes):** 200 chat requests, two rates, one repeat.
```bash
COMMON="--prefix-cache on --hourly-price 0.71 --max-units 200 --rates 1 4 --min-rate 0.5 --bisect 0"
python -m contbatching.benchmark --workload chat --mode continuous $COMMON --out contbatching/results-pilot
python -m contbatching.benchmark --workload chat --mode static --batch-size 16 $COMMON --out contbatching/results-pilot
python -m contbatching.report contbatching/results-pilot --markdown contbatching/results-pilot/summary.md
```

**Full sweeps:** one command per configuration and repeat. Run them in tmux;
each writes its own folder, so a sweep cut short by the VM's time limit can be
rerun alone (delete its `repeatN` folder first).
```bash
COMMON="--prefix-cache on --hourly-price 0.71 --out contbatching/results"
for w in chat agent; do
  # 1. Pick the static batch size on repeat 0
  for b in 8 16 32; do
    python -m contbatching.benchmark --workload $w --mode static --batch-size $b --repeat 0 $COMMON
  done
  # 2. Three repeats of continuous and of the best static batch size (B below)
  for r in 0 1 2; do
    python -m contbatching.benchmark --workload $w --mode continuous --repeat $r $COMMON
  done
  for r in 1 2; do
    python -m contbatching.benchmark --workload $w --mode static --batch-size B --repeat $r $COMMON
  done
done
python -m contbatching.benchmark --workload chat --mode direct --rates 4 --bisect 0 --repeat 0 $COMMON
python -m contbatching.report contbatching/results --markdown contbatching/RESULTS-draft.md
```

**Hugging Face baseline and full-load cost (about 1 hour).** First check the
real model: batched decoding must match single-prompt decoding (about 3 minutes,
prints `SELF-TEST OK` and the time per decode step).
```bash
python -m contbatching.hf_server --self-test --batch-size 8
```
Then the same 200 chat requests at rate 8, with no early stop, into their own folder:
```bash
FL="--hourly-price 0.71 --max-units 200 --rates 8 --min-rate 8 --bisect 0 --no-early-stop --out contbatching/results-fullload"
python -m contbatching.benchmark --workload chat --mode hf --batch-size 8 --prefix-cache off $FL
python -m contbatching.benchmark --workload chat --mode hf --batch-size 16 --prefix-cache off $FL
python -m contbatching.benchmark --workload chat --mode static --batch-size 16 --prefix-cache on $FL
python -m contbatching.benchmark --workload chat --mode continuous --prefix-cache on $FL
python -m contbatching.report contbatching/results-fullload --markdown contbatching/results-fullload/summary.md
```
The HF server has no prefix cache, so it always runs with `--prefix-cache off`;
the vLLM rows use the same setting as the main runs. The report checks the vLLM
settings only across vLLM rows.

Use one `--prefix-cache` value for every run, agreed with the team: `on` matches
vLLM's default ("full setup minus speculative decoding"); `off` matches the
PagedAttention runs. The report refuses to mix settings.

## Outputs

Each sweep folder `results/<workload>/<config>/repeatN/` holds `protocol.json`
(bundle ID, model revision, KV budget, price, SLO, versions, code hashes),
`progress.log`, `server.log` (or `hf_server.log`), `gate.log`, `sweep.json` (capacity, first failing
rate, trials) and one `rate-<r>.json` per trial: every request's timings,
vLLM metric samples every 0.5 s (running, waiting, KV usage), and the gate's
batch log. Raw results are large; keep them out of Git and copy them to the
team bucket.
