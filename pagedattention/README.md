# PagedAttention benchmark (OptLM, Mikul)

Measures how much PagedAttention's memory savings are worth in dollars on an L4, for chat and agent traffic (abstract H2), using vLLM and Qwen2.5-7B-Instruct.

## Files

| File | What it does |
|---|---|
| `experiments.py` | The four experiments below. Launches vLLM per config and writes `results/<experiment>.jsonl`. |
| `client.py` | Load generator: open-loop chat requests, closed-loop agent sessions, SLO summary, cost, vLLM `/metrics` scraping. |
| `server.py` | Starts and stops `vllm serve` per config, reads the KV budget from its log. |
| `make_synthetic.py` | Pilot data in the same format as the real data. |
| `mock_server.py` | Fake server for testing the code without a GPU. |
| `gcp/create.sh` | Creates the L4 VM on GCP (project `coms4995-optlm`). |
| `gcp/startup.sh` | Runs on the VM: installs vLLM, runs the experiments, uploads results to GCS, powers off. |

Data format (Raghav's real traces should match):
- `data/chat.jsonl`: `{"prompt", "out_len"}`
- `data/agent.jsonl`: `{"session_id", "step", "prompt", "out_len", "tool_delay_s"}`

## Experiments

1. **`kv-budget`**: how many tokens of KV cache vLLM actually gets on the GPU, and how many requests a reservation-based server could run at once (KV tokens ÷ max length).
2. **`paged-vs-static`**: capacity and $/M output tokens for normal vLLM vs. vLLM capped at that reservation-based concurrency, with prefix caching off and kernels unchanged. Run once per workload.
3. **`agent-concurrency`**: closed-loop agent sessions at 1, 2, 4, 8, 16 concurrent, prefix caching on. Finds where the prefix-cache hit rate collapses (H2).
4. **`block-size`**: paged config at block sizes 16 and 32 (8 if the attention backend allows it; unsupported sizes are logged, not fatal).

Capacity = highest request rate (0.5 to 8 req/s, plus one bisection step) where p99 time to first token ≤ 2 s and p99 time per output token ≤ 100 ms. Each trial uses a fresh random sample of prompts and resets the prefix cache when the server allows it.

## Running on GCP

The VM has no external IP (Columbia org policy blocks it), so each region it runs in needs a Cloud NAT; `create.sh` sets that up. Every VM is created with `--max-run-duration=2h`, so Google deletes it after 2 hours no matter what.

From Cloud Shell in project `coms4995-optlm`:

```bash
# upload code (run inside pagedattention/; startup.sh expects it to unpack to pa_bench/)
tar czf pa_bench.tar.gz --transform 's,^,pa_bench/,' *.py
gsutil cp pa_bench.tar.gz gcp/startup.sh gcp/create.sh gs://coms4995-optlm-runs/

# launch a run (tries spot first, then standard, across L4 zones)
gsutil cat gs://coms4995-optlm-runs/create.sh | bash -s r4
# spot only gets preempted a lot; standard only:
gsutil cat gs://coms4995-optlm-runs/create.sh | sed 's/in SPOT STANDARD/in STANDARD/' | bash -s r4

# watch, then delete the VM when STATUS is DONE or FAILED
gsutil cat gs://coms4995-optlm-runs/runs/r4/STATUS
gsutil cat gs://coms4995-optlm-runs/runs/r4/run.log | tail -30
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

## First results (Nov 9, L4, Qwen2.5-7B-Instruct, vLLM 0.31.0, max length 8192)

- vLLM KV cache: **72,464 tokens = 3.87 GiB** (56 KiB/token).
- A server that reserves the full 8192-token context per request fits **8** concurrent requests. That is the static baseline for `paged-vs-static`.

## Notes

- The image needs `python3-dev`: Triton compiles a C helper when vLLM starts. `startup.sh` installs it.
- Set `--max-model-len` to 8192 or 16384. vLLM refuses to start if one full-length sequence's KV cache doesn't fit.
- Use g2-standard-8 for the L4 VM. 16 GB of host RAM (standard-4) is tight for loading 15 GB of weights.
- Output length is fixed per request (`max_tokens` + `min_tokens` + `ignore_eos`), so every config generates the same tokens.
- Prices are on-demand us-central1: L4 $0.71/hr, A100 40 GB $3.67/hr.
- Any other `vllm serve` flag can be passed with `--vllm-arg` (e.g. `--vllm-arg=--dtype --vllm-arg=half` on a T4).
