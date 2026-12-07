# Mikul: CPKS 0100–0111, three full repeats

Completed December 1–3, 2026 on one NVIDIA L4 (g2-standard-8, flex-start) with vLLM 0.31.0, all three repeats on one VM. **120/120 trials** are valid: 40 in repeat 0, 40 in repeat 1, 40 in repeat 2, 120,120 successful requests. No workload subsets were used.

Each trial replays all 1,000 chat requests or all 200 agent sessions at the frozen rates 0.5, 1, 2, 4 and 8, with the unchanged team runner (`python -m ablations.run --person mikul`). The model, tokenizer revision, 8,192-token context, 26,112-token KV budget, warm-up, seed and cost convention match the team runner. C is off (static batches of up to 16) and P is on in every configuration; K and S vary.

The fixed $0.71/hour is a reporting convention, not the actual VM bill. All valid trials share protocol identity `d0d8a78a37c888ef254b6d301071c7e8e4a55c56728fe2dc058820cf2c4bffb0`.

## Capacity by repeat

| CPKS | Workload | Repeat 0 | Repeat 1 | Repeat 2 |
| --- | --- | --- | --- | --- |
| 0100 | chat | No passing tested rate | No passing tested rate | No passing tested rate |
| 0100 | agent | No passing tested rate | No passing tested rate | No passing tested rate |
| 0101 | chat | No passing tested rate | No passing tested rate | No passing tested rate |
| 0101 | agent | No passing tested rate | No passing tested rate | No passing tested rate |
| 0110 | chat | No passing tested rate | No passing tested rate | No passing tested rate |
| 0110 | agent | No passing tested rate | No passing tested rate | No passing tested rate |
| 0111 | chat | No passing tested rate | No passing tested rate | No passing tested rate |
| 0111 | agent | No passing tested rate | No passing tested rate | No passing tested rate |

No configuration meets the SLO (p99 TTFT ≤ 2 s and p99 TPOT ≤ 100 ms) at any tested rate. With C off, each request waits for its static batch to fill and finish; the lowest median p99 TTFT at rate 0.5 is 6.53 s.

## Medians of three repeats

| CPKS | Workload | Rate | p99 TTFT (s) | p99 TPOT (s) | Output tok/s | $ / M output tokens | Prefix hit rate | Spec acceptance |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0100 | chat | 0.5 | 233.31 | 0.119 | 74.1 | 2.66 | – | – |
| 0100 | chat | 1 | 1105.88 | 0.111 | 78.6 | 2.51 | – | – |
| 0100 | chat | 2 | 1607.34 | 0.124 | 77.8 | 2.53 | – | – |
| 0100 | chat | 4 | 1852.84 | 0.125 | 77.9 | 2.53 | – | – |
| 0100 | chat | 8 | 1970.47 | 0.119 | 78.1 | 2.53 | – | – |
| 0100 | agent | 0.5 | 19.84 | 0.259 | 47.7 | 4.14 | – | – |
| 0100 | agent | 1 | 48.84 | 0.323 | 52.5 | 3.76 | – | – |
| 0100 | agent | 2 | 60.01 | 0.327 | 55.9 | 3.53 | – | – |
| 0100 | agent | 4 | 64.57 | 0.346 | 58.1 | 3.39 | – | – |
| 0100 | agent | 8 | 69.47 | 0.360 | 59.2 | 3.33 | – | – |
| 0101 | chat | 0.5 | 140.75 | 0.101 | 77.5 | 2.55 | – | 0.32 |
| 0101 | chat | 1 | 800.42 | 0.091 | 92.0 | 2.14 | – | 0.32 |
| 0101 | chat | 2 | 1309.76 | 0.109 | 90.4 | 2.18 | – | 0.32 |
| 0101 | chat | 4 | 1563.71 | 0.101 | 90.0 | 2.19 | – | 0.32 |
| 0101 | chat | 8 | 1690.69 | 0.113 | 89.9 | 2.19 | – | 0.32 |
| 0101 | agent | 0.5 | 10.39 | 0.193 | 53.4 | 3.69 | – | 0.61 |
| 0101 | agent | 1 | 35.50 | 0.210 | 61.6 | 3.20 | – | 0.61 |
| 0101 | agent | 2 | 46.00 | 0.226 | 66.2 | 2.98 | – | 0.61 |
| 0101 | agent | 4 | 50.09 | 0.225 | 68.3 | 2.89 | – | 0.61 |
| 0101 | agent | 8 | 55.98 | 0.239 | 70.7 | 2.79 | – | 0.61 |
| 0110 | chat | 0.5 | 216.68 | 0.095 | 74.4 | 2.65 | 0.33 | – |
| 0110 | chat | 1 | 1091.93 | 0.101 | 79.1 | 2.49 | 0.33 | – |
| 0110 | chat | 2 | 1596.42 | 0.106 | 78.2 | 2.52 | 0.33 | – |
| 0110 | chat | 4 | 1843.46 | 0.104 | 78.2 | 2.52 | 0.33 | – |
| 0110 | chat | 8 | 1963.26 | 0.101 | 78.4 | 2.52 | 0.33 | – |
| 0110 | agent | 0.5 | 7.98 | 0.114 | 54.3 | 3.63 | 0.72 | – |
| 0110 | agent | 1 | 39.87 | 0.282 | 59.7 | 3.30 | 0.36 | – |
| 0110 | agent | 2 | 46.66 | 0.300 | 62.8 | 3.14 | 0.27 | – |
| 0110 | agent | 4 | 56.23 | 0.327 | 63.3 | 3.11 | 0.23 | – |
| 0110 | agent | 8 | 59.73 | 0.323 | 65.4 | 3.01 | 0.20 | – |
| 0111 | chat | 0.5 | 129.96 | 0.083 | 77.9 | 2.53 | 0.33 | 0.32 |
| 0111 | chat | 1 | 786.30 | 0.082 | 92.7 | 2.13 | 0.33 | 0.32 |
| 0111 | chat | 2 | 1301.61 | 0.088 | 90.7 | 2.17 | 0.33 | 0.32 |
| 0111 | chat | 4 | 1545.24 | 0.092 | 90.9 | 2.17 | 0.33 | 0.32 |
| 0111 | chat | 8 | 1675.83 | 0.090 | 90.7 | 2.18 | 0.33 | 0.32 |
| 0111 | agent | 0.5 | 6.53 | 0.058 | 56.1 | 3.51 | 0.72 | 0.60 |
| 0111 | agent | 1 | 22.46 | 0.144 | 82.8 | 2.38 | 0.65 | 0.61 |
| 0111 | agent | 2 | 41.40 | 0.211 | 75.2 | 2.62 | 0.28 | 0.61 |
| 0111 | agent | 4 | 41.49 | 0.216 | 77.8 | 2.54 | 0.25 | 0.61 |
| 0111 | agent | 8 | 55.33 | 0.217 | 78.1 | 2.52 | 0.21 | 0.61 |

## Files and preservation

- `full/`: every original attempt, including failed ones; the valid retry is kept alongside each failure.
- `report/`: the standard report (`summary.md`, `summary.json`, `trials.csv`, `comparisons.csv`).
- `verification.json`: coverage, request count, protocol identity and a manifest checksum of `full/`.

4 attempts failed with a transient "Address already in use" error when the next server started before the previous port was released; the runner was rerun and each cell's retry is the valid trial. No trial JSON was edited.

Regenerate the report from the repository root with a new output directory:

```bash
python -m ablations.report ablations/logs/mikul/full --out /tmp/mikul-ablation-report
```

The standard report expects all 480 team trials; 360 missing cells refer to the other three assignments. A latency-SLO failure is still a valid completed measurement. Lower-rate capacity below 0.5 was not searched.
