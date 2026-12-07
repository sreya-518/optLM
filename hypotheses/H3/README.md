# H3: speculative decoding stops paying off sooner on agents

> Speculative decoding lowers time per output token at low load, but stops paying off at a lower request rate on
> agent traffic, where the draft model competes with the KV cache for memory.

**Status: not supported; the opposite holds.** Speculation stops paying off sooner on **chat**. Evidence:
`speculativedecoding/RESULTS.md` (runs sd-r2 and sd-r3, and the four-factor ablation 1100–1111), 3 repeats each.

Figure: [cost](figures/h3_cost.pdf) ($ per million output tokens: off vs. n-gram vs. 1B draft, chat and agent;
[PNG](figures/h3_cost.png)). Data: `figures/data/h3_cost.dat`, copied from `speculativedecoding/RESULTS.md`.

| | Chat | Agent |
|---|---|---|
| Acceptance (share of guessed tokens kept, n-gram) | 0.32 | 0.60–0.66 |
| N-gram vs. off (sd-r3) | Capacity halves (4 → 2 req/s), $0.39 → $0.59 per million tokens | Capacity doubles (0.5 → 1 session/s), $3.42 → $1.71 |
| 1B draft model vs. off (sd-r2) | Fails p99 TPOT at every rate (2–3-token replies); counting only replies ≥ 8 tokens, 2 req/s | Capacity doubles, $1.71 |
| N-gram on top of prefix caching (ablation 1110 → 1111) | No capacity change; +5–10 ms p99 TPOT | Capacity doubles, $3.51 → $1.77 |

- **Why agents gain:** agent prompts repeat earlier text, so guesses copied from the prompt are usually right.
- **Memory competition is real but doesn't decide it:** the 1B draft shrinks the KV cache 2.5x, yet on agents it
  still matches n-gram's capacity; n-gram needs no extra memory at all.
- **Open team decision:** the TPOT definition (all requests vs. replies ≥ 8 tokens) only changes the 1B-draft chat
  verdict; both are reported.
