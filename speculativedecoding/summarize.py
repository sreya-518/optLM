"""Print the results tables from a run's files, so every number can be regenerated. Only reads.

  python3 speculativedecoding/summarize.py speculativedecoding/results/sd-r2              # session layout (sd-r2 on)
  python3 speculativedecoding/summarize.py speculativedecoding/results/sd-r1/results      # sd-r1 flat files

Session layout (results/<run>/<session>-<config>/rep<N>/{trials,requests}.jsonl):
  1. crossover   rep 1: spec-on vs spec-off at every rate (TPOT/TTFT/goodput, % change, acceptance)
  2. repeats     mean +- sd over repeats per rate
  3. cost        capacity per repeat (highest rate passing before the first failure) and $/M output
                 tokens there, mean +- sd
  4. greedy-match from the request logs, per workload, at --match-rate (default 0.5):
                 spec-on rep 1 vs spec-off rep 1 = match rate; spec-off rep 1 vs rep 2 = noise floor.
                 Per mismatch: first differing token, top-2 logprob gap there (baseline side),
                 and whether the other run picked the baseline's runner-up.
Percent change = (spec - baseline) / baseline at the same rate. L4 price $0.71/hr.
"""
import argparse, glob, json, math, os
from collections import defaultdict

PRICE = 0.71


def load(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def fmt(x, scale=1, nd=2, pct=False):
    if x is None:
        return "-"
    v = x * scale
    return f"{v:.0f}%" if pct else f"{v:.{nd}f}"


def change(base, other):
    return f"{(other - base) / base * 100:+.0f}%" if base and other is not None else "-"


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def sd(xs):
    xs = [x for x in xs if x is not None]
    if len(xs) < 2:
        return None
    m = sum(xs) / len(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def pm(xs, scale=1, nd=2):
    m, s = mean(xs), sd(xs)
    if m is None:
        return "-"
    return f"{m * scale:.{nd}f}" + (f" ± {s * scale:.{nd}f}" if s is not None else "") + f" (n={len([x for x in xs if x is not None])})"


def cost(tps):
    return PRICE / (tps * 3600) * 1e6 if tps else None


# ---------------- session layout ----------------

def load_sessions(run_dirs):
    """{config: {rep: {"trials": [...], "requests": [...]}}}; several run folders are merged."""
    out = defaultdict(lambda: defaultdict(lambda: {"trials": [], "requests": []}))
    meta = {}
    for rd in run_dirs:
        for sdir in sorted(glob.glob(os.path.join(rd, "s*-*"))):
            m = None
            sj = os.path.join(sdir, "session.json")
            if os.path.exists(sj):
                with open(sj) as f:
                    m = json.load(f)
            cfg = (m or {}).get("config") or os.path.basename(sdir).split("-", 1)[1]
            meta.setdefault(cfg, []).append(m)
            for repdir in sorted(glob.glob(os.path.join(sdir, "rep*"))):
                rep = int(os.path.basename(repdir)[3:])
                out[cfg][rep]["trials"] += load(os.path.join(repdir, "trials.jsonl"))
                out[cfg][rep]["requests"] += load(os.path.join(repdir, "requests.jsonl"))
    return out, meta


def trial_at(S, cfg, rep, wl, rate):
    for t in S.get(cfg, {}).get(rep, {}).get("trials", []):
        if t["workload"] == wl and t["rate"] == rate:
            return t
    return None


def crossover(S, base, others):
    for wl in ("chat", "agent"):
        rates = sorted({t["rate"] for c in S for t in S[c].get(1, {}).get("trials", []) if t["workload"] == wl})
        if not rates:
            continue
        print(f"\n## 1. crossover, rep 1: {wl}")
        print("| config | rate | realized | meets SLO | p99 TTFT s | p50 TPOT ms | p99 TPOT ms | p99 TPOT vs off | "
              "p50 TPOT vs off | goodput /s | goodput vs off | accept | tok/step | peak run | peak KV | preempt | errors |")
        print("|" + "---|" * 17)
        for cfg in [base] + others:
            for rate in rates:
                t, b = trial_at(S, cfg, 1, wl, rate), trial_at(S, base, 1, wl, rate)
                if not t:
                    continue
                vs = cfg != base and b
                print(f"| {cfg} | {rate} | {fmt(t['realized_rate'])} | {'yes' if t['meets_slo'] else 'no'} | "
                      f"{fmt(t['ttft_p99'])} | {fmt(t['tpot_p50'], 1000, 0)} | {fmt(t['tpot_p99'], 1000, 0)} | "
                      f"{change(b['tpot_p99'], t['tpot_p99']) if vs else ''} | {change(b['tpot_p50'], t['tpot_p50']) if vs else ''} | "
                      f"{fmt(t.get('goodput_req_per_s'), nd=3)} | {change(b.get('goodput_req_per_s'), t.get('goodput_req_per_s')) if vs else ''} | "
                      f"{fmt(t.get('acceptance_rate'))} | {fmt(t.get('mean_accepted_len'))} | {fmt(t.get('running_peak'), nd=0)} | "
                      f"{fmt(t.get('kv_usage_peak'), 100, pct=True)} | {fmt(t.get('preemptions'), nd=0)} | {t['errors']} |")
        # rough crossover: lowest rate where spec-on p99 TPOT is no better than spec-off
        for cfg in others:
            worse = [r for r in rates if trial_at(S, cfg, 1, wl, r) and trial_at(S, base, 1, wl, r)
                     and trial_at(S, cfg, 1, wl, r)["tpot_p99"] >= trial_at(S, base, 1, wl, r)["tpot_p99"]]
            better = [r for r in rates if r not in worse and trial_at(S, cfg, 1, wl, r)]
            print(f"\n{cfg} vs {base}, {wl}: p99 TPOT better at {better or 'none'}; no better at {worse or 'none'}"
                  f" -> rough crossover {'below ' + str(rates[0]) if worse and worse[0] == rates[0] else ('between the last better and first no-better rate' if worse else 'above ' + str(rates[-1]))}")


def repeats(S):
    print("\n## 2. repeats: mean ± sd over repeats at each rate")
    print("| config | workload | rate | p99 TTFT s | p99 TPOT ms | goodput /s | accept | meets SLO (per rep) |\n|---|---|---|---|---|---|---|---|")
    for cfg in S:
        for wl in ("chat", "agent"):
            rates = sorted({t["rate"] for rep in S[cfg].values() for t in rep["trials"] if t["workload"] == wl})
            for rate in rates:
                ts = [trial_at(S, cfg, rep, wl, rate) for rep in sorted(S[cfg])]
                ts = [t for t in ts if t]
                print(f"| {cfg} | {wl} | {rate} | {pm([t['ttft_p99'] for t in ts])} | {pm([t['tpot_p99'] for t in ts], 1000, 0)} | "
                      f"{pm([t.get('goodput_req_per_s') for t in ts], nd=3)} | {pm([t.get('acceptance_rate') for t in ts])} | "
                      f"{'/'.join('yes' if t['meets_slo'] else 'no' for t in ts)} |")


def capacity_cost(S):
    print("\n## 3. capacity and cost per repeat (capacity = highest rate passing before the first failure)")
    print("| config | workload | capacity per rep | $/M output tokens at capacity | $/1k units at capacity | out tok/s at capacity |\n|---|---|---|---|---|---|")
    for cfg in S:
        for wl in ("chat", "agent"):
            caps, costs, k1, tps = [], [], [], []
            for rep in sorted(S[cfg]):
                ts = sorted([t for t in S[cfg][rep]["trials"] if t["workload"] == wl], key=lambda t: t["rate"])
                if not ts:
                    continue
                best = None
                for t in ts:
                    if not t["meets_slo"]:
                        break
                    best = t
                caps.append(best["rate"] if best else None)
                tps.append(best["offered_out_tok_per_s"] if best else None)
                costs.append(cost(best["offered_out_tok_per_s"]) if best else None)
                k1.append(PRICE / 3600 * 1000 / best["realized_rate"] if best else None)
            if caps:
                print(f"| {cfg} | {wl} | {', '.join(str(c) for c in caps)} | {pm(costs)} | {pm(k1)} | {pm(tps, nd=1)} |")
    print("\nEach repeat walks the rate grid on its own (up to the first rate failing both configs), "
          "so repeats can reach different capacities.")


def top2_gap(top):
    if not top or len(top) < 2:
        return None
    a, b = sorted(top.values(), reverse=True)[:2]
    return a - b


def compare_requests(A, B):
    """A = baseline requests, B = other; matched by id. Returns summary + per-mismatch details."""
    bmap = {r["id"]: r for r in B}
    rows = []
    for a in A:
        b = bmap.get(a["id"])
        if not b or a.get("error") or b.get("error"):
            continue
        at, bt = a.get("tokens"), b.get("tokens")
        if at is None or bt is None:  # no logprobs: fall back to text
            rows.append({"id": a["id"], "identical": a.get("text") == b.get("text")})
            continue
        if at == bt:
            rows.append({"id": a["id"], "identical": True})
            continue
        i = next((j for j, (x, y) in enumerate(zip(at, bt)) if x != y), min(len(at), len(bt)))
        atop = (a.get("top_logprobs") or [None] * len(at))[i] if i < len(at) else None
        runner = sorted(atop, key=atop.get, reverse=True)[1] if atop and len(atop) >= 2 else None
        rows.append({"id": a["id"], "identical": False, "first_diff": i, "n_tokens": len(at),
                     "frac_before": i / max(len(at), 1), "base_token": at[i] if i < len(at) else None,
                     "other_token": bt[i] if i < len(bt) else None, "gap": top2_gap(atop),
                     "runner_up": runner is not None and i < len(bt) and bt[i] == runner})
    mism = [r for r in rows if not r["identical"]]
    gaps = sorted(r["gap"] for r in mism if r.get("gap") is not None)
    return {"compared": len(rows), "exact": (len(rows) - len(mism)) / len(rows) if rows else None,
            "mismatches": len(mism), "median_gap": gaps[len(gaps) // 2] if gaps else None,
            "max_gap": gaps[-1] if gaps else None,
            "gap_lt_0.1": sum(g < 0.1 for g in gaps) / len(gaps) if gaps else None,
            "runner_up": sum(bool(r.get("runner_up")) for r in mism) / len(mism) if mism else None,
            "frac_before": mean([r.get("frac_before") for r in mism])}, mism


def greedy(S, base, others, rate, show):
    print(f"\n## 4. greedy-match at rate {rate} (matched by request id; temperature 0, same fixed lengths)")
    print("| pair | workload | compared | exact match | mismatches | median top-2 gap at diff | max gap | gap < 0.1 | "
          "picked runner-up | mean frac before diff |\n|" + "---|" * 10)
    pairs = [(f"{base} rep1 vs {base} rep2 (noise floor)", base, 1, base, 2)]
    pairs += [(f"{o} rep1 vs {base} rep1", base, 1, o, 1) for o in others]
    for label, ca, ra, cb, rb in pairs:
        for wl in ("chat", "agent"):
            A = [r for r in S.get(ca, {}).get(ra, {}).get("requests", []) if r["workload"] == wl and r["rate"] == rate]
            B = [r for r in S.get(cb, {}).get(rb, {}).get("requests", []) if r["workload"] == wl and r["rate"] == rate]
            if not A or not B:
                print(f"| {label} | {wl} | - | (missing) | | | | | | |")
                continue
            s, mism = compare_requests(A, B)
            print(f"| {label} | {wl} | {s['compared']} | {fmt(s['exact'], 100, pct=True)} | {s['mismatches']} | "
                  f"{fmt(s['median_gap'], nd=3)} | {fmt(s['max_gap'], nd=3)} | {fmt(s['gap_lt_0.1'], 100, pct=True)} | "
                  f"{fmt(s['runner_up'], 100, pct=True)} | {fmt(s['frac_before'])} |")
            for m in mism[:show]:
                print(f"    {wl} {m['id']}: diff at token {m.get('first_diff')}/{m.get('n_tokens')} "
                      f"{m.get('base_token')!r} -> {m.get('other_token')!r}, top-2 gap {fmt(m.get('gap'), nd=3)}")


# ---------------- sd-r1 flat layout (sweep.jsonl etc.) ----------------

def legacy(d, base):
    for r in load(os.path.join(d, "draft-fit.jsonl")):
        print(f"draft-fit | {r['config']} | {r['mode']} | fits={r['fits']} | KV={r.get('kv_tokens')} | 8k requests={r.get('full_length_requests_that_fit')}")
    for g in load(os.path.join(d, "greedy-match.jsonl")):
        print("\n## greedy-match (sd-r1: one request at a time, up to 128 tokens)\n| pair | exact match | mean shared prefix |\n|---|---|---|")
        for k, v in g.items():
            if k.endswith("_by_workload"):
                for w, s in v.items():
                    print(f"| {k[:-12]} ({w}) | {fmt(s['exact_match'], 100, pct=True)} | {fmt(s['mean_common_prefix_frac'])} |")
            elif isinstance(v, dict) and "exact_match" in v:
                print(f"| {k} | {fmt(v['exact_match'], 100, pct=True)} | {fmt(v['mean_common_prefix_frac'])} |")
    S = defaultdict(lambda: defaultdict(lambda: {"trials": [], "requests": []}))
    for r in load(os.path.join(d, "sweep.jsonl")):
        for t in r["trials"]:
            S[r["config"]][r.get("repeat", 0) + 1]["trials"].append({**t, "workload": r["workload"]})
    if S:
        others = [c for c in S if c != base]
        crossover(S, base, others)
        capacity_cost(S)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run_dirs", nargs="+", help="one or more run folders (merged), or an sd-r1 results folder")
    p.add_argument("--baseline", default="none")
    p.add_argument("--match-rate", type=float, default=0.5)
    p.add_argument("--show-mismatches", type=int, default=5, help="example mismatches printed per pair/workload")
    a = p.parse_args()
    if any(os.path.exists(os.path.join(d, "sweep.jsonl")) for d in a.run_dirs):
        for d in a.run_dirs:
            legacy(d, a.baseline)
        return
    S, meta = load_sessions(a.run_dirs)
    for cfg, ms in meta.items():
        for m in ms:
            if m:
                print(f"session {m.get('session')} {cfg}: KV {m.get('kv_tokens')} tokens, logprobs {m.get('logprobs')}, "
                      f"passing rep-1 rates {m.get('passing_rates_rep1')}")
    for d in a.run_dirs:
        for r in load(os.path.join(d, "draft-fit", "draft-fit.jsonl")):
            print(f"draft-fit | {r['config']} | {r['mode']} | fits={r['fits']} | KV={r.get('kv_tokens')}")
    others = [c for c in S if c != a.baseline]
    crossover(S, a.baseline, others)
    repeats(S)
    capacity_cost(S)
    greedy(S, a.baseline, others, a.match_rate, a.show_mismatches)


if __name__ == "__main__":
    main()
