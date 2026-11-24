# PagedAttention benchmark (OptLM, Mikul)

Measures how much PagedAttention's memory savings are worth in dollars on an L4, for chat and agent traffic (abstract H2), using vLLM and Llama 3.1 8B Instruct on the team's shared traffic bundle (Raghav's `traffic/data/shared-v1`).

## Files

| File | What it does |
|---|---|
| `experiments.py` | The four experiments below. Launches vLLM per config and writes `results/<experiment>.jsonl`. |
| `client.py` | Load generator: open-loop chat requests, closed-loop agent sessions, SLO summary, cost, vLLM `/metrics` scraping. |
| `server.py` | Starts and stops `vllm serve` per config, reads the KV budget from its log. |
| `make_synthetic.py` | Pilot data in the same format as the real data. |
| `mock_server.py` | Fake server for testing the code without a GPU. |
| `gcp/create.sh` | Creates the L4 VM on GCP (project `coms4995-optlm`). |
| `gcp/startup.sh` | Runs on the VM: installs vLLM, waits for the run bundle, runs the experiments (or the bundle's `plan.sh`), uploads results to GCS, powers off. |
| `gcp/plan_r6.sh` | Follow-up plan used for run r6: low-rate search for agent and static chat, plus block size. |
| `gcp/plan_r7c.sh`, `gcp/plan_r7a.sh` | Run r7 (after the proposal feedback): trace statistics, then chat and agent paged vs static with prefix caching on, 3 repeats per rate, pooled p99 with bootstrap CIs. |
| `RESULTS.md`, `summaries/` | Results for run r7 (current), runs r5 and r6, and the r3 pilot; per-rate summaries for r7. |

Data: copy `chat.jsonl`, `agent.jsonl` and `arrivals.json` from `traffic/data/shared-v1` (prefixcaching branch) into `data/`.
- `data/chat.jsonl`: `{"prompt", "out_len", ...}`, 1000 LMSYS requests, already rendered with the Llama chat template
- `data/agent.jsonl`: `{"session_id", "step", "prompt", "out_len", "tool_delay_s", ...}`, 200 sessions / 1002 steps
- `data/arrivals.json`: frozen bursty (BurstGPT) arrival times per rate, used with `--arrivals data/arrivals.json`

The model is `unsloth/Llama-3.1-8B-Instruct`, an ungated re-upload of `meta-llama/Llama-3.1-8B-Instruct` with the same weights and tokenizer, so no Hugging Face token is needed. Prompts that already start with `<|begin_of_text|>` are sent with `add_special_tokens: false` so vLLM doesn't add a second BOS.

## Experiments

1. **`kv-budget`**: how many tokens of KV cache vLLM actually gets on the GPU, and how many requests a reservation-based server could run at once (KV tokens ÷ max length).
2. **`paged-vs-static`**: capacity and $/M output tokens for normal vLLM vs. vLLM capped at that reservation-based concurrency, with prefix caching off and kernels unchanged. Run once per workload.
3. **`agent-concurrency`**: closed-loop agent sessions at 1, 2, 4, 8, 16 concurrent, prefix caching on. Finds where the prefix-cache hit rate collapses (H2).
4. **`block-size`**: paged config at block sizes 16 and 32 (8 if the attention backend allows it; unsupported sizes are logged, not fatal).
5. **`trace-stats`**: no GPU. Prompt and output lengths of the bundle with the model's tokenizer, how much of each agent step repeats the previous step, the system prompt shared across sessions, and an upper bound on the prefix-cache hit rate.

Capacity = highest rate (default 0.5 to 8 per second, or `--rates`, plus one bisection step) where p99 time to first token ≤ 2 s and p99 time per output token ≤ 100 ms. With `--arrivals`, each trial replays the first n requests (chat) or sessions (agent) of the shared bundle on its frozen arrival schedule; rates without their own schedule are rescaled from the 1.0 schedule. `--trial-seconds 120` makes every trial cover at least about 2 minutes of arrivals. The prefix cache is reset before each trial. `--configs` limits `paged-vs-static` to one config, and `--kv-tokens` fixes the KV budget so the static cap doesn't drift between launches.

Repeated grid mode (used for r7): `--repeats 3` runs every rate 3 times, each on a different window of the bundle, and decides on the pooled samples (p99 over all repeats, with 95% bootstrap CIs; the row also reports p95, single-repeat passes and a conservative capacity whose CI upper bounds meet the SLO). `--deadline-extra 120` cuts a trial off 120 s after its last arrival and counts unfinished requests as errors. `--stop-after-fails 2` stops a config after two consecutive failing rates. `--prefix-caching` turns prefix caching on for every config.

## Running on GCP

The VM has no external IP (Columbia org policy blocks it), so each region it runs in needs a Cloud NAT; `create.sh` sets that up. Every VM is created with `--max-run-duration=3h` and `--instance-termination-action=DELETE`, so Google deletes it after 3 hours no matter what. When the run finishes, the VM powers itself off; delete it (and the `nat-r` routers) afterwards.

From Cloud Shell in project `coms4995-optlm`:

```bash
# scripts
gsutil cp gcp/startup.sh gcp/create.sh gs://coms4995-optlm-runs/

# launch a run (standard first, then spot, across 17 L4 zones). The VM installs vLLM and
# downloads the model, then waits up to 45 min for this run's bundle.
gsutil cat gs://coms4995-optlm-runs/create.sh | bash -s r7 pa-l4 4    # RUN, VM name, hard cap in hours

# bundle = code + data (+ optional plan.sh that replaces the default experiment sequence)
mkdir -p build/pa_bench/data && cp *.py build/pa_bench/ && cp <shared-v1>/{chat.jsonl,agent.jsonl,arrivals.json} build/pa_bench/data/
cp gcp/plan_r6.sh build/pa_bench/plan.sh   # optional
(cd build && tar czf pa_bench.tar.gz pa_bench) && gsutil cp build/pa_bench.tar.gz gs://coms4995-optlm-runs/runs/r7/

# watch, then delete the VM when STATUS is DONE or FAILED
gsutil cat gs://coms4995-optlm-runs/runs/r7/STATUS
gsutil cat gs://coms4995-optlm-runs/runs/r7/run.log | tail -30
gcloud compute instances delete pa-l4 --zone=<zone it landed in> -q
```

Results land in `gs://coms4995-optlm-runs/runs/<run>/results/`.

## Local run order

```bash
pip install vllm httpx aiohttp
python make_synthetic.py                      # pilot data; swap in real data later
export VLLM_SERVER_DEV_MODE=1                 # enables /reset_prefix_cache

python experiments.py kv-budget
python experiments.py paged-vs-static --workload chat
python experiments.py paged-vs-static --workload agent
python experiments.py agent-concurrency
python experiments.py block-size --workload agent
```

Test without a GPU: `python mock_server.py &` then add `--base-url http://localhost:8011 --kv-tokens 30000 --model mock` to any command.

## Results

See `RESULTS.md`. Llama 3.1 8B gets **26,112 tokens (3.19 GiB, 128 KiB/token)** of KV cache on the L4, so a server that reserves the full 8192-token context per request fits only **3** concurrent requests.

## Notes

- The image needs `python3-dev`: Triton compiles a C helper when vLLM starts. `startup.sh` installs it.
- Set `--max-model-len` to 8192 or 16384. vLLM refuses to start if one full-length sequence's KV cache doesn't fit.
- Use g2-standard-8 for the L4 VM. 16 GB of host RAM (standard-4) is tight for loading 15 GB of weights.
- Output length is fixed per request (`max_tokens` + `min_tokens` + `ignore_eos`), so every config generates the same tokens.
- Prices are on-demand us-central1: L4 $0.71/hr, A100 40 GB $3.67/hr.
- Any other `vllm serve` flag can be passed with `--vllm-arg` (e.g. `--vllm-arg=--dtype --vllm-arg=half` on a T4).
