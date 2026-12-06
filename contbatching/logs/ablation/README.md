# Four-factor ablation: Sreya's share (CPKS 0000, 0001, 0010, 0011)

Raw results of the team runner (`ablations.run`) for configurations 0000, 0001, 0010 and 0011,
each on one NVIDIA L4 with code at `main` 441b23a:

- Repeats 0 and 1: `python -m ablations.run --person sreya --repeats 0 1` on Sreya's VM
  (`optlm`, us-central1-a).
- Repeat 2: `python -m ablations.run --configs 0000 0001 0010 0011 --repeats 2` on Joshita's
  VM (`sd-sr2`), set up with the same package versions and driver.

Contents:

- `full/`: the runner's results tree, unchanged. 120 valid trials (4 configs x chat/agent x
  rates 0.5, 1, 2, 4, 8 x repeats 0, 1 and 2). The 20 attempt folders without a `trial.json`
  (13 in repeats 0-1, 7 in repeat 2) are trials cut off by a VM's 4-hour run limit and redone
  as the next attempt.
- `ablation-full.log.gz`: the console log of the repeats 0-1 run. The repeat-2 run's logs,
  environment files and pilot trials are in `speculativedecoding/logs/cb-r2/`.
- Protocol id `adc2468390a7...` for every trial, on both machines (vLLM 0.31.0, httpx 0.28.1,
  transformers 5.17.0, torch 2.13.0, Python 3.10.12, driver 580.178.04).

Report for these configurations (accepted: 120 valid trials, no mixed protocols):

```bash
python -m ablations.report contbatching/logs/ablation/full --out ablations/reports/sreya
```

For the team report, pass this folder only. The former duplicate
`speculativedecoding/logs/cb-r2/full/` was removed after its 228 files were checked
byte-for-byte against this canonical copy. Repeat-2 environment files, console logs
and pilots remain under `speculativedecoding/logs/cb-r2/`.

None of the four configurations meets the SLO at any tested rate (continuous batching and
PagedAttention both off: at most 3 running requests, static batches of 16), so their
capacity is unavailable; the paired comparisons use latency and throughput. Mean output
throughput agrees within about 2% across the three repeats.

The logs contain request IDs, timings and token counts only, no prompt or output text.
