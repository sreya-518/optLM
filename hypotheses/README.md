# Hypotheses

One folder per hypothesis from the project abstract (`docs/ABSTRACT.MD`): what it claims, where it stands, and
where the evidence is. Raw logs stay in each workstream's folder; analysis scripts and figures that combine them
live here. Figures use default pgfplots styling ([`style/`](style/README.md)).

Setup for every result: Llama 3.1 8B (BF16), vLLM 0.31.0, shared-v1 traffic (1,000 chat requests, 200 agent
sessions) on frozen BurstGPT arrivals, SLO p99 time to first token ≤ 2 s and p99 time per output token ≤ 100 ms,
cost = $ per million output tokens at capacity (L4 $0.71/h, A100 $3.67/h).

| | Hypothesis | Status | Answer so far |
|---|---|---|---|
| [H1](H1/README.md) | The most important technique flips: continuous batching on chat, prefix caching on agents | **Partly**; waiting on ablation 0100–0111 | Agents: removing prefix caching hurts most. Chat: batching and PagedAttention both essential; ranking needs config 0111 |
| [H2](H2/README.md) | KV memory limits agents; prefix-cache hits collapse with a few agents; PagedAttention saves less on agents | **Partly** | PagedAttention saves less on agents (2.4x vs. 30x). Hit rate collapses only once memory is full (2 sessions/s) |
| [H3](H3/README.md) | Speculation stops paying off at a lower rate on agents (draft competes for memory) | **Not supported (opposite)** | Speculation halves agent cost and never helps chat |
| [H4](H4/README.md) | The L4 is cheaper than the A100 on chat but not on agents | **Partly** | Agents: A100 at least 26% cheaper. Chat: not settled (A100 passes the top tested rate) |

**Which hypotheses depend on the GPU price.** Every hypothesis is judged on cost ($ per million output tokens at
capacity), but H1–H3 compare setups on the same L4, so any L4 price scales both sides equally and cannot change
their answer. Only H4 compares two GPUs, so its answer depends on the price ratio. What we actually paid was
different from the list prices (Spot, regions: [`cost/GCP_SPEND.md`](../cost/GCP_SPEND.md)); see
[H4's price sensitivity](H4/README.md#price-sensitivity).
