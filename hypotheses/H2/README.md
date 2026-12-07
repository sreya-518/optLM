# H2: KV-cache memory limits agents

> On agent traffic, KV cache memory limits concurrency, so the prefix-cache hit-rate collapse reported for large
> GPUs appears with only a few concurrent agents on the L4. PagedAttention saves less on agents, whose long
> prompts and short outputs waste less reserved memory.

**Status: partly supported.** Evidence: `pagedattention/RESULTS.md` (run r7, full setup with prefix caching on,
3 repeats pooled), owned by the PagedAttention workstream.

| Claim | Result |
|---|---|
| PagedAttention saves less on agents | **Supported.** Removing it costs 30x on chat ($0.65 → $19.83 per million tokens) but 2.4x on agents ($3.32 → $8.01). |
| Hit rate collapses with a few concurrent agents | **Not as stated.** The agent hit rate holds at 0.72–0.73 from 0.0625 to 1 session/s (and from 1 to 16 concurrent sessions in r5). It drops to 0.37 only at 2 sessions/s, when the KV cache is 100% full. The collapse is driven by memory filling up, not by concurrency alone. |
| Memory is what limits agents | **Not supported at capacity.** The first failing agent rate (1 session/s) fails on time per token with the KV cache 53% full; chat fails the same way at 4 req/s with 69% full. |

| Agent sessions/s | 0.0625 | 0.125 | 0.1875 | 0.25 | 0.5 | 1 | 2 |
|---|---|---|---|---|---|---|---|
| Prefix-cache hit rate | 0.72 | 0.72 | 0.72 | 0.72 | 0.73 | 0.73 | **0.37** |
| Peak KV cache use | 13% | 13% | 18% | 19% | 28% | 53% | **100%** |
