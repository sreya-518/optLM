# Shared datasets

Use `data/shared-v1/` for all team experiments. It contains the same frozen inputs
used in the prefix-caching pilots.

| Workload | Source and preparation | Size |
| --- | --- | --- |
| Chat | First user turn from LMSYS-Chat-1M, rendered with Llama's chat template; the original assistant response supplies the output token count | 1,000 independent requests |
| Agent | Llama 3.1 8B Instruct answering HotpotQA questions through a LangGraph Wikipedia-search loop; each prompt includes the recorded history | 200 sessions, 1,002 model requests |
| Bursty arrivals | A fixed, seeded window of BurstGPT v2.0 submission timestamps, rescaled while preserving relative gaps and simultaneous arrivals | Rates 0.5, 1, 2, 4 and 8 |

Chat rates are requests/second. Agent rates are session starts/second; later steps
wait for the previous model response and recorded search delay. Replay generates
each request's recorded output length. Preparation uses an 8,192-token context
and the pinned Llama tokenizer revision in the manifests.

| File | Contents |
| --- | --- |
| `chat.jsonl`, `agent.jsonl` | Pre-rendered prompts, output lengths and request/session identifiers |
| `agent.raw.jsonl` | Recorded conversations, search observations and per-session recording settings |
| `arrivals.json`, `burst_window.json` | Frozen schedules and original selected timestamps |
| `*.manifest.json`, `manifest.json` | Preparation provenance, source/model revisions, counts and checksums |

The recording was resumed after failures. Its 200 sessions retain their actual
settings: 14 used a 512-token output allowance and 186 used 1,024 tokens; the last
58 also used bounded query/answer schemas. All experiments replay these saved
requests. Live re-recording can produce different text and search timings.

Bundle ID:

```text
0f0d868b26c7c5a1c5aebc73dcf68bb5ba78fbcdd3af8fb01fde3b40e82a43da
```

Verify from the repository root:

```bash
python -m traffic.bundle verify traffic/data/shared-v1
```

| Source | Attribution and terms |
| --- | --- |
| LMSYS-Chat-1M | L. Zheng et al., *LMSYS-Chat-1M*, 2024. [Dataset and license agreement](https://huggingface.co/datasets/lmsys/lmsys-chat-1m#lmsys-chat-1m-dataset-license-agreement) |
| HotpotQA | Z. Yang et al., *HotpotQA*, 2018. [Project and source data](https://hotpotqa.github.io/) |
| Wikipedia | Search-result titles, excerpts and attribution URLs are retained in `agent.raw.jsonl`. [Terms](https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use) |
| BurstGPT | Y. Wang et al., *BurstGPT*, KDD 2025. [Trace and CC BY 4.0 license](https://github.com/HPMLL/BurstGPT) |
| Llama 3.1 | Meta's Llama 3.1 8B Instruct generated the agent responses. [Model and license](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct) |

Keep this repository and the workload within the team's authorized access.
Source data and derived content retain their original terms, including LMSYS's
restrictions on transfers; repository visibility does not grant additional rights.
