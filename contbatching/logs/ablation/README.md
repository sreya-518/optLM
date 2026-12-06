# Four-factor ablation: Sreya's share (CPKS 0000, 0001, 0010, 0011)

**Integration update, December 6:** `full/` now includes all three repeats: 120 valid trials. The separate repeat-2 export was renamed to `speculativedecoding/logs/cb-r2/full/`. The original 80-trial export note below is retained as provenance. To report the complete share now, run `python -m ablations.report contbatching/logs/ablation/full --out <new-directory>`; do not also include the duplicate repeat-2 export.

Raw results from `python -m ablations.run --person sreya --repeats 0 1` on one NVIDIA L4
(`optlm` VM, us-central1-a), code at `main` 441b23a.

- `full/`: the runner's results tree, unchanged. 80 valid trials (4 configs x chat/agent x
  rates 0.5, 1, 2, 4, 8 x repeats 0 and 1). The 13 attempt folders without a `trial.json`
  are trials cut off by the VM's 4-hour run limit and redone as the next attempt.
- `ablation-full.log.gz`: the runner's console log for the whole run.
- Protocol id `adc2468390a7...` for every trial (vLLM 0.31.0, httpx 0.28.1,
  transformers 5.17.0, torch 2.13.0, Python 3.10.12, driver 580.178.04).

Repeat 2 of the same configs was run by Joshita on a VM with an identical environment
(same protocol id) and is on the `speculativedecoding` branch under
`speculativedecoding/logs/sreya-r2/full/`.

Report for all three repeats (accepted: 120 valid trials, no mixed protocols):

```bash
python -m ablations.report contbatching/logs/ablation/full speculativedecoding/logs/sreya-r2/full \
  --out ablations/reports/sreya
```

None of the four configurations meets the SLO at any tested rate (continuous batching and
PagedAttention both off: at most 3 running requests, static batches of 16), so their
capacity is unavailable; the paired comparisons use latency and throughput. Mean output
throughput agrees within about 2% across the three repeats.

The logs contain request IDs, timings and token counts only, no prompt or output text.
