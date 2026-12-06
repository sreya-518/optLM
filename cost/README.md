# Cost: $ per 1,000 requests and the cost calculator

Two scripts, standard-library Python 3 only, reading the trial logs already in Git.

| File | What it is |
|---|---|
| `cost_table.py` | Builds the cost table from the trial logs |
| [`cost_table.md`](cost_table.md) | Cost at capacity for every measured setup: $ / M output tokens, $ / 1,000 requests, and for agents $ / 1,000 sessions |
| `calculator.py` | Monthly cost of a team's traffic on each measured setup |
| [`index.html`](index.html) | The same calculator as a webpage: open the file in a browser (no server needed) |
| [`GCP_SPEND.md`](GCP_SPEND.md) | What the runs actually cost on Google Cloud (region, Spot vs. on-demand) vs. the list prices |

```bash
python3 cost/cost_table.py                               # rebuild the table after new logs land (e.g. 0100-0111)
python3 cost/calculator.py --chat 200000 --agent 20000   # compare all setups, everything on (CPKS 1111)
python3 cost/calculator.py --agent 50000 --config 1110 --setup "L4 vLLM" --peak 3
```

## How the numbers are made

- **Capacity** of a repeat = highest grid rate (0.5, 1, 2, 4, 8 per second) meeting p99 time to first token
  ≤ 2 s and p99 time per output token ≤ 100 ms, with every lower rate meeting it too. Same rule as
  `hypotheses/H4/`. Chat rates are requests/s; agent rates are sessions/s.
- **Cost** = the GPU's hourly price ($0.71 L4, $3.67 A100) divided by what it served at capacity. A session
  is one agent task, about 5 model requests.
- **Calculator:** GPUs needed = your peak rate as a share of the lowest measured capacity over 3 repeats,
  rounded up; monthly bill = GPUs × hourly price × 730 h. The **floor** is the cost if those GPUs were always
  loaded exactly to capacity. Real cost lies between the two.
- Capacities were measured under bursty arrivals (BurstGPT) at each average rate, so short bursts are
  included. `--peak` covers slower swings (busiest hour vs. daily average).

## Limits

- **`≤`** marks setups that passed the top tested rate (8/s); their real capacity is higher, so their cost is lower.
- **Mixed chat and agent traffic** on one GPU is estimated by adding each workload's share of capacity.
  Each workload was measured alone.
- **Configs 0100–0111** are not in Git yet; rerun `cost_table.py` once they are.
- **Load-generator version:** the speculative-decoding ablation share ran with httpx 0.29.0, the other
  shares with 0.28.1. The protocol is otherwise identical; `cost_table.py` allows only that difference.
