#!/usr/bin/env python3
"""H4 and engine comparison: vLLM vs. SGLang on the L4 and the A100, CPKS 1111 (everything on).

Reads the trial.json files already in Git and writes
  speculativedecoding/h4/summary.md      capacity and cost table, per-rate table
  speculativedecoding/h4/trials.csv      one row per (setup, workload, rate, repeat)
  speculativedecoding/figures/data/h4_*.dat   pgfplots tables for speculativedecoding/figures/h4_*.tex

Rules, matching the team runner (ablations/run.py, ablations/report.py):
  - a trial is valid if every planned request succeeded with no errors, metric errors or abort (check_trial);
  - per (setup, workload, rate, repeat) the latest attempt is used; if no attempt is valid, that point fails
    (the only case: SGLang on the L4 at 8 chat req/s, where every attempt ran out of memory);
  - capacity of a repeat = highest grid rate that meets the SLO with every lower grid rate also meeting it
    (the team's grid-only rule); cost = that trial's $/M output tokens at the setup's hourly price.

  python3 speculativedecoding/h4/analyze_h4.py
"""
import csv
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOGS = ROOT / "speculativedecoding" / "logs"
OUT = ROOT / "speculativedecoding" / "h4"
DATA = ROOT / "speculativedecoding" / "figures" / "data"

# (id, GPU, engine, results directory). Order is the legend order in every figure.
SETUPS = [
    ("l4vllm", "L4", "vLLM", LOGS / "ablation" / "full" / "1111"),
    ("l4sglang", "L4", "SGLang", LOGS / "l4-sglang" / "full" / "1111"),
    ("a100vllm", "A100", "vLLM", LOGS / "a100" / "full" / "1111"),
    ("a100sglang", "A100", "SGLang", LOGS / "a100-sglang" / "full" / "1111"),
]
WORKLOADS = ("chat", "agent")
RATES = (0.5, 1, 2, 4, 8)
REPEATS = (0, 1, 2)


def check_trial(t):  # same rule as ablations/run.py check_trial
    s = t["summary"]
    return (s["successful_requests"] == s["planned_requests"] == len(t["requests"])
            and not s["errors"] and not s["metric_errors"] and not s["aborted"])


def load(directory):
    """Latest attempt per (workload, rate, repeat); value is the trial dict, or None if it is not valid."""
    found = {}
    for path in sorted(directory.rglob("trial.json")):
        t = json.loads(path.read_text())
        if t["protocol"].get("pilot"):
            raise ValueError(f"pilot trial in a full directory: {path}")
        k = (t["workload"], float(t["rate"]), int(t["repeat"]))
        attempt = path.parent.name  # attempt-NNN, sorts in order
        if k not in found or attempt > found[k][0]:
            found[k] = (attempt, t)
    return {k: (t if check_trial(t) else None) for k, (_, t) in found.items()}


def stats(values):
    v = [x for x in values if x is not None]
    if not v:
        return None
    return {"median": statistics.median(v), "min": min(v), "max": max(v), "mean": statistics.mean(v),
            "sd": statistics.stdev(v) if len(v) > 1 else 0.0, "n": len(v)}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)
    rows, caps, kv, price = [], [], {}, {}
    for sid, gpu, engine, directory in SETUPS:
        trials = load(directory)
        expected = {(w, float(r), p) for w in WORKLOADS for r in RATES for p in REPEATS}
        missing = expected - trials.keys()
        if missing:
            raise ValueError(f"{sid}: missing trials {sorted(missing)}")
        for t in trials.values():
            if t:
                kv[sid] = (t.get("kv_cache_tokens") or t["protocol"].get("kv_cache_tokens")
                           or t["protocol"]["kv_cache_bytes"] // (128 * 1024))  # Llama 3.1 8B: 128 KiB/token
                price[sid] = t["protocol"]["hourly_price"]
        for w in WORKLOADS:
            for p in REPEATS:
                cap, chain = None, True
                for r in RATES:
                    t = trials[(w, float(r), p)]
                    ok = bool(t and t["summary"]["meets_slo"])
                    s = t["summary"] if t else {}
                    rows.append({"setup": sid, "gpu": gpu, "engine": engine, "workload": w, "rate": r, "repeat": p,
                                 "valid": t is not None, "meets_slo": ok,
                                 "ttft_p99_s": s.get("ttft_p99_s"), "tpot_p99_s": s.get("tpot_p99_s"),
                                 "out_tokens_per_s": s.get("out_tokens_per_s"),
                                 "usd_per_million_output_tokens": s.get("usd_per_million_output_tokens"),
                                 "usd_per_1000_requests": s.get("usd_per_1000_requests"),
                                 "kv_usage_peak_fraction": s.get("kv_usage_peak_fraction"),
                                 "prefix_cache_hit_rate": s.get("prefix_cache_hit_rate"),
                                 "spec_acceptance_rate": s.get("spec_acceptance_rate")})
                    if ok and chain:  # every lower grid rate passed too
                        cap = {"rate": r, "usd_m": s["usd_per_million_output_tokens"],
                               "usd_k": s["usd_per_1000_requests"], "tok_s": s["out_tokens_per_s"]}
                    chain = chain and ok
                caps.append({"setup": sid, "gpu": gpu, "engine": engine, "workload": w, "repeat": p,
                             "capacity": cap["rate"] if cap else None,
                             "usd_per_million_output_tokens": cap["usd_m"] if cap else None,
                             "usd_per_1000_requests": cap["usd_k"] if cap else None,
                             "out_tokens_per_s": cap["tok_s"] if cap else None})

    with (OUT / "trials.csv").open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)

    # ---- pgfplots data: per setup x workload, metric vs rate (median, error to min/max over repeats) ----
    for sid, *_ in SETUPS:
        for w in WORKLOADS:
            lines = ["rate ttft ttft_lo ttft_hi tpot tpot_lo tpot_hi tok tok_lo tok_hi pass"]
            for r in RATES:
                g = [x for x in rows if x["setup"] == sid and x["workload"] == w and x["rate"] == r]
                tt, tp, tk = (stats([x[m] for x in g]) for m in ("ttft_p99_s", "tpot_p99_s", "out_tokens_per_s"))
                if tt is None:  # no valid repeat at this rate (L4 SGLang chat at 8): leave the point out
                    continue
                n_pass = sum(x["meets_slo"] for x in g)
                lines.append(" ".join(f"{v:.6g}" for v in (
                    r, tt["median"], tt["median"] - tt["min"], tt["max"] - tt["median"],
                    1000 * tp["median"], 1000 * (tp["median"] - tp["min"]), 1000 * (tp["max"] - tp["median"]),
                    tk["median"], tk["median"] - tk["min"], tk["max"] - tk["median"], n_pass)))
            (DATA / f"h4_{sid}_{w}.dat").write_text("\n".join(lines) + "\n")

    # ---- capacity / cost summary ----
    summary = []
    for sid, gpu, engine, _ in SETUPS:
        for w in WORKLOADS:
            g = [c for c in caps if c["setup"] == sid and c["workload"] == w]
            capacity = [c["capacity"] for c in g]
            usd = stats([c["usd_per_million_output_tokens"] for c in g])
            usdk = stats([c["usd_per_1000_requests"] for c in g])
            summary.append({"setup": sid, "gpu": gpu, "engine": engine, "workload": w, "capacity": capacity,
                            "usd_m": usd, "usd_k": usdk, "complete": all(v is not None for v in capacity)})
    lines = ["label gpu engine workload capacity usd_m usd_m_sd usd_k"]
    for s in summary:
        lab = f"{s['gpu']}-{s['engine']}"
        lines.append(f"{lab} {s['gpu']} {s['engine']} {s['workload']} "
                     f"{statistics.mean(s['capacity']) if s['complete'] else 'nan'} "
                     f"{s['usd_m']['mean'] if s['usd_m'] else 'nan'} {s['usd_m']['sd'] if s['usd_m'] else 'nan'} "
                     f"{s['usd_k']['mean'] if s['usd_k'] else 'nan'}")
    (DATA / "h4_cost.dat").write_text("\n".join(lines) + "\n")
    for w in WORKLOADS:  # one bar-chart table per workload; label = symbolic x coordinate
        out = ["label usd usd_sd top capacity"]  # top = usd + sd, where the value label sits
        for s in summary:
            if s["workload"] == w and s["usd_m"]:
                out.append(f"{s['gpu']}-{s['engine']} {s['usd_m']['mean']:.4f} {s['usd_m']['sd']:.4f} "
                           f"{s['usd_m']['mean'] + s['usd_m']['sd']:.4f} "
                           f"{statistics.mean(c for c in s['capacity'] if c is not None):.3g}")
        (DATA / f"h4_cost_{w}.dat").write_text("\n".join(out) + "\n")

    md = ["# H4 and engine comparison: L4 vs. A100, vLLM vs. SGLang (CPKS 1111)", "",
          "Generated by `speculativedecoding/h4/analyze_h4.py` from the trial logs in Git. Everything on "
          "(continuous batching, paged KV, prefix caching, 4-token n-gram speculation); same bundle, harness, gate, "
          "SLO (p99 TTFT ≤ 2 s, p99 TPOT ≤ 100 ms) and rate grid as the four-factor ablation. 3 repeats per point.", "",
          "| Setup | KV cache (tokens) | $/hour |", "|---|---:|---:|"]
    for sid, gpu, engine, _ in SETUPS:
        md.append(f"| {gpu} {engine} | {kv[sid]:,} | {price[sid]:.2f} |")
    md += ["", "## Capacity and cost at capacity", "",
           "Capacity per repeat = highest grid rate passing the SLO with every lower rate passing (team grid rule). "
           "Cost = mean ± SD over repeats of $/M output tokens at that rate.", "",
           "| Workload | Setup | Capacity per repeat | $ / M output tokens | $ / 1,000 requests (chat) or sessions (agent) |",
           "|---|---|---|---:|---:|"]
    for s in summary:
        capt = ", ".join("none" if c is None else f"{c:g}" for c in s["capacity"])
        u = f"{s['usd_m']['mean']:.2f} ± {s['usd_m']['sd']:.2f}" if s["complete"] and s["usd_m"] else "—"
        k = f"{s['usd_k']['mean']:.3f}" if s["complete"] and s["usd_k"] else "—"
        md.append(f"| {s['workload']} | {s['gpu']} {s['engine']} | {capt} | {u} | {k} |")
    md += ["", "Chat rates are requests/s; agent rates are session starts/s.", "",
           "## Per rate (median of 3 repeats; SLO passes out of 3)", "",
           "| Workload | Rate | " + " | ".join(f"{g} {e}: p99 TTFT s / p99 TPOT ms / pass" for _, g, e, _ in SETUPS) + " |",
           "|---|---|" + "---|" * len(SETUPS)]
    for w in WORKLOADS:
        for r in RATES:
            cells = []
            for sid, *_ in SETUPS:
                g = [x for x in rows if x["setup"] == sid and x["workload"] == w and x["rate"] == r]
                tt, tp = stats([x["ttft_p99_s"] for x in g]), stats([x["tpot_p99_s"] for x in g])
                n = sum(x["meets_slo"] for x in g)
                cells.append("invalid (out of memory)" if tt is None else f"{tt['median']:.2f} / {1000 * tp['median']:.0f} / {n}/3")
            md.append(f"| {w} | {r:g} | " + " | ".join(cells) + " |")
    (OUT / "summary.md").write_text("\n".join(md) + "\n")
    print((OUT / "summary.md").read_text())


if __name__ == "__main__":
    main()
