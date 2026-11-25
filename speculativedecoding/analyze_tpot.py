"""SLO verdicts for a session-layout run under two TPOT definitions, side by side.

  python3 speculativedecoding/analyze_tpot.py speculativedecoding/results/sd-r2 [--min-tokens 8]

Why: TPOT = (last token - first token) / (output tokens - 1). Under speculative decoding a
2-3 token reply spans one whole draft+verify step (~115 ms with the 1B draft), while long
replies average ~35 ms per token; with 1,000 requests those few short replies set the p99
(sd-r2 rep 1: every one of the 12 slowest spec-on chat requests at 0.5 req/s had 2-3 tokens).
The team hasn't chosen a definition yet, so this reports both, for every config:
  all     : p99 TPOT over every request (the team's current definition; what the run used)
  >=N tok : p99 TPOT over requests with at least N output tokens (default 8); TTFT and the
            other checks are unchanged
Pass (either definition) = no errors, no early stop, p99 TTFT <= 2 s, p99 TPOT <= 100 ms.
Reads only requests.jsonl and trials.jsonl (timing and token data); no text.
"""
import argparse, glob, json, os
from collections import defaultdict

SLO_TTFT, SLO_TPOT = 2.0, 0.100


def pct(xs, p):  # same interpolation as client.pct
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    k = (len(xs) - 1) * p / 100
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def ms(x):
    return "-" if x is None else f"{1000 * x:.0f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--min-tokens", type=int, default=8)
    a = ap.parse_args()
    N = a.min_tokens

    trials = {}
    for path in glob.glob(os.path.join(a.run_dir, "*", "rep*", "trials.jsonl")):
        for line in open(path):
            t = json.loads(line)
            trials[(t["config"], t["repeat"], t["workload"], float(t["rate"]))] = t
    reqs = defaultdict(list)
    for path in glob.glob(os.path.join(a.run_dir, "*", "rep*", "requests.jsonl")):
        for line in open(path):
            r = json.loads(line)
            key = (r["config"], r["repeat"], r["workload"], float(r["rate"]))
            if key in trials:  # skip rows of an interrupted trial
                reqs[key].append(r)

    rows = []
    for key in sorted(trials):
        t, rs = trials[key], reqs.get(key, [])
        ok = [r for r in rs if not r["error"]]
        long_ = [r for r in ok if (r.get("out_tokens") or 0) >= N]
        ttft = pct([r["ttft"] for r in ok], 99)
        tpot_all = pct([r["tpot"] for r in ok], 99)
        tpot_long = pct([r["tpot"] for r in long_], 99)
        base = len(ok) == len(rs) and not t.get("aborted") and ttft is not None and ttft <= SLO_TTFT
        rows.append({"key": key, "n": len(rs), "short": len(ok) - len(long_), "ttft": ttft,
                     "p50": pct([r["tpot"] for r in ok], 50), "all": tpot_all, "long": tpot_long,
                     "pass_all": base and (tpot_all is None or tpot_all <= SLO_TPOT),
                     "pass_long": base and (tpot_long is None or tpot_long <= SLO_TPOT),
                     "aborted": t.get("aborted"), "accept": t.get("acceptance_rate")})

    print(f"# {a.run_dir}: p99 TPOT, all requests vs. requests with >= {N} output tokens\n")
    print(f"| Config | Rep | Workload | Rate | n | <{N} tok | p99 TTFT (s) | p50 TPOT (ms) | p99 TPOT all (ms) | "
          f"p99 TPOT >={N} (ms) | Pass: all / >={N} | Acceptance |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    yn = lambda b: "yes" if b else "**no**"
    for r in rows:
        c, rep, wl, rate = r["key"]
        note = " (early stop)" if r["aborted"] else ""
        ttft = "-" if r["ttft"] is None else "%.2f" % r["ttft"]
        acc = "-" if r["accept"] is None else "%.2f" % r["accept"]
        print(f"| {c} | {rep} | {wl} | {rate:g} | {r['n']} | {r['short']} | {ttft} | {ms(r['p50'])} | "
              f"{ms(r['all'])} | {ms(r['long'])} | {yn(r['pass_all'])} / {yn(r['pass_long'])}{note} | {acc} |")

    # Highest passing rate per repeat (rates below it all pass too), per definition.
    print(f"\n## Highest rate passing every lower rate, per repeat (all / >={N} tok)\n")
    by = defaultdict(dict)
    for r in rows:
        c, rep, wl, rate = r["key"]
        by[(c, wl, rep)][rate] = r

    def capacity(d, field):
        best = None
        for rate in sorted(d):
            if not d[rate][field]:
                break
            best = rate
        return best
    print("| Config | Workload | Rep | Capacity, all | Capacity, >=%d tok |" % N)
    print("|---|---|---|---|---|")
    for (c, wl, rep), d in sorted(by.items()):
        print(f"| {c} | {wl} | {rep} | {capacity(d, 'pass_all')} | {capacity(d, 'pass_long')} |")


if __name__ == "__main__":
    main()
