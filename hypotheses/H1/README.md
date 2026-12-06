# H1: the ranking of techniques flips between workloads

> Removing continuous batching from the full vLLM setup raises the cost the most on chat, while removing prefix
> caching raises it the most on agent traffic.

**Status: partly answered; waiting on ablation configs 0100–0111** (PagedAttention workstream), which include
**0111 = full setup without continuous batching**, the comparison H1 needs for chat.

## Evidence available now

Leave-one-out from the full setup (1111 = C, P, K, S all on), four-factor ablation, 3 repeats:

| Removed | Config | In Git | Chat | Agent |
|---|---|---|---|---|
| Speculative decoding (S) | 1110 | `speculativedecoding/logs/ablation/` | Same capacity (2 req/s), $0.62 | Capacity halves (1 → 0.5 sessions/s), $1.77 → $3.51 |
| Prefix caching (K) | 1101 | `speculativedecoding/logs/ablation/` | Same capacity (2 req/s), $0.62 | **No rate passes, even 0.5 sessions/s** |
| PagedAttention proxy (P) | 1011 | `ablations/logs/raghav/` | not analysed yet | not analysed yet |
| Continuous batching (C) | 0111 | **not pushed** | — | — |

Each technique's own study (separate protocols, so not directly comparable with the table above):
continuous batching off never meets the SLO (at least 15x the cost on chat, 7.7x on agents;
`contbatching/RESULTS.md`); PagedAttention off costs 30x on chat and 2.4x on agents (`pagedattention/RESULTS.md`, r7).

## To finish

1. Ablation share 0100–0111 pushed to Git.
2. Team report over all 16 configs: `python3 -m ablations.report <every full/ directory> --out <dir>`.
3. Leave-one-out and cumulative figures here, using the shared style.
