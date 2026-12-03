"""Ablation capacity under two TPOT definitions, side by side (same reason as analyze_tpot.py).

  python3 speculativedecoding/analyze_ablation_tpot.py speculativedecoding/results/ablation/full [--min-tokens 8]

Reads the shared runner's layout CPKS/WORKLOAD/rate-R/repeat-N/attempt-NNN/trial.json (latest attempt
with a trial.json per trial; timing and token counts only, no text). The team's report
(python -m ablations.report) stays the official result; this only adds the second definition:
  all     : p99 TPOT over every request (the team's current definition; trial.json "meets_slo")
  >=N tok : p99 TPOT over requests with at least N output tokens; every other check unchanged
Capacity = highest rate on the grid that passes, per config / workload / repeat.
"""
import argparse, glob, json, os, re
from collections import defaultdict

SLO_TTFT, SLO_TPOT = 2.0, 0.100


def pct(xs, p):  # linear interpolation, same as analyze_tpot.pct
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    k = (len(xs) - 1) * p / 100
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def load(root):
    latest = {}
    for path in glob.glob(os.path.join(root, "*", "*", "rate-*", "repeat-*", "attempt-*", "trial.json")):
        parts = path.split(os.sep)
        cfg, wl, rate, rep, att = parts[-6], parts[-5], float(parts[-4][5:]), int(parts[-3][7:]), parts[-2]
        key = (cfg, wl, rep, rate)
        if key not in latest or att > latest[key][0]:
            latest[key] = (att, path)
    return {k: json.load(open(p)) for k, (_, p) in latest.items()}


def verdicts(trial, n_min):
    s = trial["summary"]
    rs = trial["requests"]
    ok = [r for r in rs if not r.get("error") and r.get("response")]
    tp = lambda r: r["response"].get("tpot_s")
    long_ = [r for r in ok if (r["response"].get("output_tokens") or 0) >= n_min]
    ttft = pct([r["response"].get("ttft_s") for r in ok], 99)
    base = len(ok) == len(rs) and not s.get("aborted") and ttft is not None and ttft <= SLO_TTFT
    p_all, p_long = s.get("tpot_p99_s"), pct([tp(r) for r in long_], 99)
    return {"ttft": s.get("ttft_p99_s"), "all": p_all, "long": p_long, "short": len(ok) - len(long_),
            "pass_all": bool(s.get("meets_slo")),
            "pass_long": base and (p_long is None or p_long <= SLO_TPOT)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--min-tokens", type=int, default=8)
    a = ap.parse_args()
    N = a.min_tokens
    trials = load(a.root)
    rows = {k: verdicts(t, N) for k, t in sorted(trials.items())}

    print(f"# {a.root}: {len(rows)} trials; p99 TPOT over all requests vs. requests with >= {N} tokens\n")
    print(f"| CPKS | Workload | Rep | Rate | <{N} tok | p99 TTFT (s) | p99 TPOT all (ms) | p99 TPOT >={N} (ms) | Pass: all / >={N} |")
    print("|---|---|---|---|---|---|---|---|---|")
    yn = lambda b: "yes" if b else "**no**"
    ms = lambda x: "-" if x is None else f"{1000 * x:.0f}"
    for (cfg, wl, rep, rate), r in rows.items():
        flag = " ⚑" if r["pass_all"] != r["pass_long"] else ""
        print(f"| {cfg} | {wl} | {rep} | {rate:g} | {r['short']} | {r['ttft']:.2f} | {ms(r['all'])} | "
              f"{ms(r['long'])} | {yn(r['pass_all'])} / {yn(r['pass_long'])}{flag} |")

    cap = defaultdict(dict)
    grid = defaultdict(set)
    for (cfg, wl, rep, rate), r in rows.items():
        grid[(cfg, wl, rep)].add(rate)
        for d in ("all", "long"):
            if r[f"pass_{d}"]:
                cap[(cfg, wl, rep)][d] = max(rate, cap[(cfg, wl, rep)].get(d, 0))
    print(f"\n## Capacity (highest passing rate; '-' = none pass; chat req/s, agent session starts/s)\n")
    print(f"| CPKS | Workload | Rep | Rates run | Capacity: all | Capacity: >={N} tok |")
    print("|---|---|---|---|---|---|")
    for k in sorted(grid):
        c = cap.get(k, {})
        f = lambda d: "-" if d not in c else f"{c[d]:g}"
        mark = " ⚑" if f("all") != f("long") else ""
        print(f"| {k[0]} | {k[1]} | {k[2]} | {len(grid[k])}/5 | {f('all')} | {f('long')}{mark} |")
    print(f"\n⚑ = the two TPOT definitions disagree. Only the 'all' column matches the runner's meets_slo.")


if __name__ == "__main__":
    main()
