#!/usr/bin/env python3
"""Monthly serving cost for a team's traffic, from our measurements (cost/cost_table.csv).

Give your daily chat requests and agent sessions; it reports, for each measured setup (or one you pick):
  - GPUs needed: enough GPUs that the average rate (times --peak) stays within the measured capacity,
    using the lowest capacity over the 3 repeats;
  - monthly cost of those GPUs, running all month (730 h);
  - floor: what the same traffic would cost if the GPUs were always loaded exactly to capacity
    (traffic x $ per request or session at capacity). Real cost lies between the floor and the GPU bill.

Our capacities were measured under bursty real-world arrivals (BurstGPT) at the stated average rate, so
short bursts are already included. Use --peak for slower swings, e.g. --peak 3 if your busiest hour has
3x your daily average rate.

Mixed traffic on one GPU is estimated by adding each workload's share of capacity (chat rate / chat
capacity + agent rate / agent capacity). We measured each workload alone, so treat mixed results as an estimate.

  python3 cost/calculator.py --chat 200000 --agent 20000
  python3 cost/calculator.py --chat 200000 --agent 20000 --setup "L4 vLLM" --config 1110 --peak 3
"""
import argparse
import csv
import math
from pathlib import Path

TABLE = Path(__file__).resolve().parent / "cost_table.csv"
HOURS_PER_MONTH = 730
DAYS_PER_MONTH = HOURS_PER_MONTH / 24


def num(v):
    return None if v in ("", None) else float(v)


def load():
    rows = {}
    for r in csv.DictReader(TABLE.open()):
        rows.setdefault((r["setup"], r["config"]), {})[r["workload"]] = r
    return rows


def estimate(cell, chat_per_day, agent_per_day, peak):
    """Returns a dict, or a string explaining why the setup cannot serve this traffic."""
    load_share, floor, bound, price = 0.0, 0.0, False, None
    for workload, per_day in (("chat", chat_per_day), ("agent", agent_per_day)):
        if per_day <= 0:
            continue
        r = cell.get(workload)
        if r is None:
            return f"{workload} not measured"
        if r["servable_all_repeats"] != "True":
            return f"misses the latency target on {workload} at every tested rate"
        price = float(r["hourly_price"])
        rate = per_day / 86400 * peak  # chat requests/s or agent sessions/s
        load_share += rate / float(r["capacity_min"])
        per_unit = num(r["usd_per_1000_requests"] if workload == "chat" else r["usd_per_1000_sessions"]) / 1000
        floor += per_day * DAYS_PER_MONTH * per_unit
        bound = bound or r["at_grid_ceiling"] == "True"
    if price is None:
        return "no traffic given"
    gpus = max(1, math.ceil(load_share - 1e-9))
    return {"gpus": gpus, "load": load_share, "price": price, "monthly": gpus * price * HOURS_PER_MONTH,
            "floor": floor, "upper_bound": bound}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--chat", type=float, default=0, help="chat requests per day")
    ap.add_argument("--agent", type=float, default=0, help="agent sessions (tasks) per day; ~5 model requests each")
    ap.add_argument("--peak", type=float, default=1.0, help="busiest-hour rate / daily average rate (default 1)")
    ap.add_argument("--setup", help='one setup, e.g. "L4 vLLM", "A100 vLLM" (default: compare all)')
    ap.add_argument("--config", default="1111", help="CPKS config, 1 = technique on (default 1111, all on)")
    a = ap.parse_args()
    if a.chat <= 0 and a.agent <= 0:
        ap.error("give --chat and/or --agent")

    rows = load()
    picks = [k for k in rows if k[1] == a.config and (a.setup is None or k[0] == a.setup)]
    if not picks:
        ap.error(f"config {a.config} not measured" + (f" for {a.setup}" if a.setup else "") + "; see cost/cost_table.md")

    print(f"Traffic: {a.chat:,.0f} chat requests/day, {a.agent:,.0f} agent sessions/day, peak factor {a.peak:g}")
    print(f"Config {a.config} (continuous batching, PagedAttention, prefix caching, speculative decoding; 1 = on)\n")
    print(f"{'Setup':<13} {'GPUs':>5} {'load':>6} {'$/month (GPUs)':>15} {'$/month (floor)':>16}")
    for key in picks:
        e = estimate(rows[key], a.chat, a.agent, a.peak)
        if isinstance(e, str):
            print(f"{key[0]:<13} cannot serve: {e}")
            continue
        mark = "≤" if e["upper_bound"] else " "
        print(f"{key[0]:<13} {mark}{e['gpus']:>4} {e['load']:>6.2f} {mark}{e['monthly']:>14,.0f} "
              f"{mark}{e['floor']:>15,.0f}")
    print("\nload = fraction of one GPU's measured capacity your peak traffic needs.")
    print("≤ = this setup passed our top tested rate (8/s), so it may need fewer GPUs and cost less.")
    print(f"GPU bill assumes GPUs run all month ({HOURS_PER_MONTH} h) at $0.71/h (L4) or $3.67/h (A100).")


if __name__ == "__main__":
    main()
