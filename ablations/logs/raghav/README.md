# Raghav: CPKS 1000–1011, three full repeats

Completed December 2–6, 2026 on one NVIDIA L4 with vLLM 0.31.0. All **120/120 trials** are valid: **40 per repeat**, **30 per configuration**, and **120,120 successful requests**. No workload subsets were used.

Each trial replays all 1,000 chat requests or all 200 agent sessions / 1,002 model requests, at the frozen rates 0.5, 1, 2, 4 and 8. The model, tokenizer revision, 8,192-token context, 26,112-token KV budget, warm-up, seed and cost convention match the team runner. C is on and P is the three-active-request reservation proxy in every configuration; K and S vary.

The fixed $0.71/hour is a reporting convention, not the actual Spot VM bill. All valid trials share protocol identity `adc2468390a7a4d26ee1018c0ac3b96f9a88a319125d5faf4b600604fd2b98b0`.

## Capacity by repeat

| CPKS | Workload | Repeat 0 | Repeat 1 | Repeat 2 |
| --- | --- | --- | --- | --- |
| 1000 | chat | No passing tested rate | No passing tested rate | No passing tested rate |
| 1000 | agent | No passing tested rate | No passing tested rate | No passing tested rate |
| 1001 | chat | No passing tested rate | No passing tested rate | No passing tested rate |
| 1001 | agent | No passing tested rate | No passing tested rate | No passing tested rate |
| 1010 | chat | No passing tested rate | No passing tested rate | No passing tested rate |
| 1010 | agent | No passing tested rate | No passing tested rate | No passing tested rate |
| 1011 | chat | No passing tested rate | No passing tested rate | No passing tested rate |
| 1011 | agent | 0.5 | 0.5 | 0.5 |

## Files and preservation

- `full/`: every original attempt, including failures, interruptions and the stalled attempt’s `stall.json`; the valid retry is retained alongside it.
- `pilot/`: all eight separate pilot trials.
- `report/`: the standard report, raw per-trial summaries and paired comparisons.
- `verification.json`: assignment coverage, request count, protocol identity and source archive checksum.
- `launch_wait.py`: the original launcher used to wait for both server ports between individual invocations of the unchanged team runner.

Spot preemptions interrupted several attempts. An early connection-limit failure, a server-port transition failure and a stalled engine were preserved and retried. The launcher eventually waited for server ports between unchanged runner invocations and used an open-file limit of 65,535. No trial JSON was edited to mark success.

Regenerate the report from the repository root with a new output directory:

```bash
python -m ablations.report ablations/logs/raghav/full --out /tmp/raghav-ablation-report
```

The standard report expects all 480 team trials; 360 missing cells refer to the other three assignments. A latency-SLO failure is still a valid completed measurement. Lower-rate capacity below 0.5 was not searched. Trial validity and coverage were checked; every metric was not independently recomputed from the saved request timings.
