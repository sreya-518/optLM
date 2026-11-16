# Real traffic preparation (Raghav)

Prepare reusable input data for the serving experiments. The default benchmark
and recording model is **`meta-llama/Llama-3.1-8B-Instruct`**. No model weights
are loaded by these scripts: chat preparation needs only a tokenizer; agent
recording calls a model server that you start separately.

## What PagedAttention needs from you

| Deliverable | Source and preparation | Fields consumed by the harness |
| --- | --- | --- |
| `chat.jsonl`: 1,000 independent requests | First user message and first recorded assistant response from LMSYS-Chat-1M; shared system prompt | `prompt`, `out_len` |
| `agent.jsonl`: 200 sessions, roughly 1,000 requests | Record a LangGraph agent answering HotpotQA questions with Wikipedia search | `session_id`, `step`, `prompt`, `out_len`, `tool_delay_s` |

Every prompt is rendered once with Llama's chat template, including its generation
header. `out_len` counts the recorded answer text in **Llama tokens**, without
adding special tokens. Chat answer lengths come from the dataset, not newly
generated Llama responses. Agent lengths come from actual recorded responses.
The benchmark generates that many tokens regardless of EOS; it replays recorded
history rather than using newly generated answers to decide the next step.

Both files also include `prompt_len` for inspection. Chat rows include the original
`source_id`; agent session IDs are the HotpotQA IDs. These extra fields are ignored
by `pagedattention/experiments.py`.

## Setup

Run from the repository root with Python 3.11 or newer:

```bash
python3 -m venv traffic/.venv
source traffic/.venv/bin/activate
pip install -r traffic/requirements.txt
hf auth login
```

Your Hugging Face account must have accepted access to both
[Llama 3.1 8B Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct)
and [LMSYS-Chat-1M](https://huggingface.co/datasets/lmsys/lmsys-chat-1m).
The team's frozen `traffic/data/shared-v1/` bundle is included in this private
repository. Other files under `traffic/data/` are ignored by Git. See
[DATASETS.md](DATASETS.md) for the shared data's sources, counts and usage terms.
HotpotQA's dataset card is [here](https://huggingface.co/datasets/hotpotqa/hotpot_qa).

## Chat pipeline

```bash
# Smoke run into a separate directory first.
python traffic/prepare.py chat --count 10 --out traffic/data/pilot

# Full chat workload.
python traffic/prepare.py chat --count 1000
```

The dataset is streamed with a seeded shuffle buffer of 10,000 rows. This is a
buffered shuffle, not a uniform sample of the entire million-row corpus. There is
no language filter. Malformed pairs, empty text, duplicate conversation IDs, and
requests whose prompt + output exceed 8,192 tokens are skipped and counted.
Prompts are never truncated. Only the first user turn is included; later turns
and the recorded answer text are excluded from the prompt.

## Agent pipeline

For a new GCP server, follow [GCP_SETUP.md](../docs/GCP_SETUP.md), which adapts the
existing PagedAttention infrastructure without modifying it.

Start Llama on a GPU host using a vLLM environment (the preparation dependencies
do not install vLLM). Match this 8,192-token limit to preparation and replay:

```bash
vllm serve meta-llama/Llama-3.1-8B-Instruct \
  --dtype bfloat16 --max-model-len 8192 --gpu-memory-utilization 0.90
```

Then run preparation on that host or against an SSH tunnel to it:

```bash
# Replace the contact with your own email or project contact URL.
python traffic/prepare.py agent --count 2 --out traffic/data/pilot \
  --base-url http://localhost:8000 --user-agent 'OptLM/1.0 (YOUR_CONTACT_URL_OR_EMAIL)'

python traffic/prepare.py agent --count 200 \
  --base-url http://localhost:8000 --user-agent 'OptLM/1.0 (YOUR_CONTACT_URL_OR_EMAIL)'
```

The recorder uses a LangGraph model → search → model loop. It gives the agent
only the question from the seeded HotpotQA distractor validation split, never
the gold answer or supporting facts. The shared system prompt describes two JSON
actions: `search` and `final`. vLLM's
[structured output schema](https://docs.vllm.ai/en/latest/features/structured_outputs/)
constrains recording responses. Search returns up to three Wikipedia titles,
excerpts, and URLs using the
[MediaWiki REST search API](https://www.mediawiki.org/wiki/API:REST_API/Reference#Search_pages).
These are search snippets, not full article retrieval.

For each model call, the recorder saves the full history before generation, then
appends the actual answer and search observation for the next call. Tool wall
time belongs to the request immediately before that tool; the final request has
zero delay. All sessions require at least one search and a final answer, with at
most eight model calls and 512 generated tokens per call. The request total is
measured, not padded to 1,000.

On the last permitted call, the recorder instructs the agent to answer using the
collected evidence and acknowledge uncertainty. That call's output schema allows
only a final answer, preventing another search from exceeding the step limit.
All recording calls constrain search queries to 256 characters and final answers
to 512 characters in the output schema, including answers before the last call.
The schema is saved in each new session's configuration. Older resumed sessions
retain their original prompts, responses and settings.

Invalid/truncated output, exhausted context, failed searches, and the step limit
stop preparation rather than silently publishing partial sessions. Completed
sessions are flushed to `agent.raw.jsonl` with history, rows, and configuration;
the final `agent.jsonl` is published only after all requested sessions finish.
If a run fails, use `--resume` with the same `--out` directory to retain completed
sessions and restart the failed question. Resume verifies dataset order, model
revisions, token counts and recording settings. You may raise `--max-output` for
subsequent sessions; their settings and the retained sessions' configurations are
recorded separately in the manifest. Corrupt or incompatible traces are rejected.
Start with the two-question pilot before the full run.
Set `OPENAI_API_KEY` only if your model server requires bearer authentication.

The abstract originally proposed Qwen for recording. The current default follows
the decision to use Llama for both recording and replay. To reproduce the original
recording choice, pass `--recording-model Qwen/Qwen2.5-7B-Instruct` and point at a
Qwen server; exported prompts and lengths still use the Llama benchmark tokenizer.

## Freeze the shared bursty workload

Download the real arrival trace from the [BurstGPT v2.0 release](https://github.com/HPMLL/BurstGPT).
The authors define `Timestamp` as submission time in seconds. We use those
arrivals, not BurstGPT's token counts or generated placeholder prompts.

```bash
curl -fL https://raw.githubusercontent.com/HPMLL/BurstGPT/v2.0/data/BurstGPT_1.csv \
  -o traffic/data/BurstGPT_1.csv

# Requires BOTH prepared workloads and their manifests from the commands above.
python -m traffic.bundle build --data-dir traffic/data \
  --trace traffic/data/BurstGPT_1.csv --seed 0 --out traffic/data/shared-v1
python -m traffic.bundle verify traffic/data/shared-v1
```

Default schedules cover rates **0.5, 1, 2, 4, 8**. The builder sorts the real
trace timestamps, chooses one contiguous window with a seeded offset, and
preserves ties and the relative sizes of its gaps. It never samples a Poisson
process, adds jitter, repeats a short trace, or fabricates missing data. The trace
checksum, source URL, selected offset, and selected raw timestamps are saved.
You can choose `--offset` explicitly and override `--rates`.

For `N` arrivals, select `N + 1` timestamps `t[0] ... t[N]`. Scheduled arrival
`i` (1 through N), in seconds from replay start, is:

```text
arrival[i] = (t[i] - t[0]) * N / (rate * (t[N] - t[0]))
```

The preceding timestamp is the boundary of the observation window, so there
are N measured gaps and the final scheduled arrival is at `N / rate` seconds.
Simultaneous requests remain simultaneous. A zero-duration window is rejected.
Chat and agent schedules take their respective number of arrivals from the
same selected source window; each is rescaled to its own target rate.

**Rate units differ deliberately:**

- Chat: independent **requests/second**, sent at their scheduled arrival times.
- Agent: **session starts/second**. The first step starts at that arrival; each
  later step waits for the preceding response and its recorded tool delay.
  Aggregate agent requests/second is a measured result, not the configured rate.

The bundle contains:

| File | Contract |
| --- | --- |
| `chat.jsonl` | Original prepared request order; no resampling at replay |
| `agent.jsonl` | Original sessions and ordered steps |
| `chat.manifest.json`, `agent.manifest.json` | Dataset/model commits, software versions, preparation script hash, seed, limits and counts |
| `arrivals.json` | Per-rate chat request times and agent session-start times, in seconds |
| `burst_window.json` | Selected real timestamps before rescaling |
| `agent.raw.jsonl` | Recorded history/provenance when available; never used by replay |
| `manifest.json` | SHA-256 checksums, model, context limit, rate units, trace provenance, bundle ID |

Llama's template date is fixed to `26 Jul 2024` during preparation so rerendering
on another day does not change prompt prefixes. The builder requires the two
workloads to agree on model, tokenizer commit, and context limit. It checks
positive token lengths, context limits, unique chat IDs, contiguous agent steps,
growing histories, finite tool delays, and manifest counts. It refuses to replace
an existing bundle. Verification rejects changed files before inference starts.

**Use the checked-in `shared-v1` bundle for the team's current experiments.**
Everyone should verify and record the same bundle ID, use the same rate, and
consume all rows in the frozen order. Do not regenerate or randomly sample a new
workload for each engine, optimization, rate, or repeat. Reset server caches as
required by the experiment protocol. Warm-up requests must be separate from the
measured workload. Keep measurements and server configuration alongside the
bundle ID; three repeats use the same inputs and schedules.

## Replay against a serving engine

Run against a real vLLM or compatible server running the bundle's Llama model:

```bash
python -m traffic.replay --bundle traffic/data/shared-v1 --workload chat \
  --rate 1 --base-url http://localhost:8000 --out traffic/data/runs/chat-r1.json
python -m traffic.replay --bundle traffic/data/shared-v1 --workload agent \
  --rate 1 --base-url http://localhost:8000 --out traffic/data/runs/agent-r1.json
```

This runner uses `/v1/completions`, pre-rendered prompts with
`add_special_tokens=false`, temperature 0, and fixed output lengths via
`max_tokens`, `min_tokens`, and `ignore_eos`. The server must support those
fields. It streams responses to completion, rejects incomplete streams and
reported token-count mismatches, and records scheduled/actual dispatch times,
client lateness, TTFT, errors, bundle ID, and runner hash. If usage isn't returned,
`output_tokens` is null rather than inferred from text chunks. It does not cap
concurrency or retry requests, both of which would alter the offered traffic.
A failed agent step prevents its dependent steps from being sent. Errors produce
a nonzero exit status; never treat an incomplete run as full-workload throughput.

Replay needs no tokenizer download, dataset access, Wikipedia, or live agent.
Session start schedules, prompts, output lengths, and tool delays are fixed.
Actual dispatch can be late under client load, and subsequent agent step times
depend on the tested engine's response time. Those are measured, not promised
as byte-identical wall-clock execution.

## Other workstreams: consume the shared contract

`pagedattention/` is untouched. Its existing CLI still uses Poisson arrivals,
so passing it these JSONL files alone does **not** enable bursty replay. Its
original client may also add special tokens; use the runner above or integrate
the following API into your own experiment runner:

```python
from pathlib import Path
from traffic.bundle import load
from traffic.replay import replay

manifest, sessions, starts = load(Path("traffic/data/shared-v1"), "agent", 1)

# Inside your async experiment, send_one(row) must await the full engine response.
# It receives the frozen prompt/out_len, and should raise on a failed request.
results, wall_s = await replay(sessions, starts, "agent", send_one)
```

For chat, call `load(..., "chat", rate)` and `replay(rows, starts, "chat", send_one)`.
The loader returns chat rows or grouped agent sessions in the same order as the
arrival arrays. A workstream with a different queueing or batching policy can
consume these exact arrays directly instead. Keep experiment-specific batching,
cache settings, SLO analysis, and GPU cost calculations in that workstream.

## Reproducibility limits and current readiness

Frozen bundle replay is the reproducibility boundary. Dataset and tokenizer
commit IDs, preparation software versions, script hashes, prompts, observed tool
results, and measured tool delays are retained. Live recording itself can vary
with Wikipedia changes and GPU generation, even with temperature 0. If recording
again, reuse the source revisions and software from the manifests, and serve the
specified model weights at the same revision; the script cannot verify the
server's weight revision. Share the existing artifact for identical experiments.

The verified shared bundle is checked into this private repository. Preparing a
new bundle requires authenticated access to LMSYS/Llama and a real model server
for agent recording. The pipeline does not substitute fabricated data when either
is missing. Keep source downloads and alternative preparation runs local.

## Checks

```bash
traffic/.venv/bin/python -m unittest discover -s traffic -v
```

Tests exercise the actual LangGraph, frozen bundle builder/loader, and replay
scheduler using controlled source/model responses. They cover byte-identical
rebuilds, checksum rejection, burst scaling, ties, seed selection, dependency
ordering, tool delays, and failed streams. They do not validate Llama inference
on a GPU. Small preparation runs above still use real data and a real model.
