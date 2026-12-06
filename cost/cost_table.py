#!/usr/bin/env python3
"""Cost at capacity for every measured serving setup: $ per million output tokens, $ per 1,000 requests,
and (agent traffic) $ per 1,000 sessions.

Reads the trial.json files already in Git and writes
  cost/cost_table.md    readable table
  cost/index.html       the calculator webpage: its data line (const D=...) is refreshed here
build_rows() returns the same rows for cost/calculator.py (no file in between).

Setups
  - L4 vLLM, four-factor ablation (CPKS configs from the three shares on main; 0100-0111 not yet in Git)
  - L4 SGLang, A100 vLLM, A100 SGLang: CPKS 1111 only (the H4 runs)

Rules (same as hypotheses/H4/analyze_h4.py):
  - latest attempt per (workload, rate, repeat); an invalid trial (ablations/run.py check_trial) counts as a fail;
  - capacity of a repeat = highest grid rate meeting the SLO with every lower grid rate meeting it too;
  - cost of a repeat = that trial's own $ figures; table = mean +- SD over the 3 repeats;
  - capacity 8 is the top of the tested grid, so capacity there is a lower bound and cost an upper bound;
  - no passing rate: the setup cannot meet the SLO even at 0.5 req/s (or sessions/s), so no cost is given.

Protocols: the ablation shares share one protocol except the load generator's HTTP client (httpx 0.28.1 in the
continuous-batching and prefix-caching shares, 0.29.0 in the speculative-decoding share). Server, model, GPU,
traffic and settings are identical; this script allows that one difference and refuses any other.

  python3 cost/cost_table.py
"""
import json
import re
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent
RATES = (0.5, 1, 2, 4, 8)
REPEATS = (0, 1, 2)
WORKLOADS = ("chat", "agent")
ALLOWED_ENV_DIFF = {"httpx"}

# (setup label, GPU, engine, directory holding <config>/<workload>/rate-*/repeat-*/attempt-*/trial.json)
SOURCES = [
    ("L4 vLLM", "L4", "vLLM", ROOT / "contbatching" / "logs" / "ablation" / "full"),
    ("L4 vLLM", "L4", "vLLM", ROOT / "ablations" / "logs" / "raghav" / "full"),
    ("L4 vLLM", "L4", "vLLM", ROOT / "speculativedecoding" / "logs" / "ablation" / "full"),
    ("L4 SGLang", "L4", "SGLang", ROOT / "speculativedecoding" / "logs" / "l4-sglang" / "full"),
    ("A100 vLLM", "A100", "vLLM", ROOT / "speculativedecoding" / "logs" / "a100" / "full"),
    ("A100 SGLang", "A100", "SGLang", ROOT / "speculativedecoding" / "logs" / "a100-sglang" / "full"),
]
FACTORS = ("continuous batching", "PagedAttention", "prefix caching", "speculative decoding")


def check_trial(t):  # same rule as ablations/run.py check_trial
    s = t["summary"]
    return (s["successful_requests"] == s["planned_requests"] == len(t["requests"])
            and not s["errors"] and not s["metric_errors"] and not s["aborted"])


def describe(config):
    off = [f for bit, f in zip(config, FACTORS) if bit == "0"]
    return "all on" if not off else "no " + ", no ".join(off)


def load():
    """{(setup, gpu, engine, config): {(workload, rate, repeat): trial or None}} using the latest attempt."""
    found, reference = {}, {}
    for setup, gpu, engine, directory in SOURCES:
        for path in sorted(directory.glob("*/*/rate-*/repeat-*/attempt-*/trial.json")):
            t = json.loads(path.read_text())
            if t["protocol"].get("pilot"):
                raise ValueError(f"pilot trial in a full directory: {path}")
            env = dict(t["protocol"]["environment"])
            protocol = {k: v for k, v in t["protocol"].items() if k != "environment"}
            ref = reference.setdefault(setup, (protocol, env, path))
            if setup == "L4 vLLM":  # shares must match apart from the allowed environment fields
                diff = {k for k in set(env) | set(ref[1]) if env.get(k) != ref[1].get(k)} - ALLOWED_ENV_DIFF
                pdiff = {k for k in set(protocol) | set(ref[0]) if protocol.get(k) != ref[0].get(k)}
                if diff or pdiff:
                    raise ValueError(f"{path}: differs from {ref[2]} in {sorted(diff | pdiff)}")
            cell = (setup, gpu, engine, t["config"])
            k = (t["workload"], float(t["rate"]), int(t["repeat"]))
            attempt = path.parent.name
            prev = found.setdefault(cell, {}).get(k)
            if prev is None or attempt > prev[0]:
                found[cell][k] = (attempt, t)
    return {cell: {k: (t if check_trial(t) else None) for k, (_, t) in v.items()} for cell, v in found.items()}


def stats(values):
    v = [x for x in values if x is not None]
    if not v:
        return None, None
    return statistics.mean(v), (statistics.stdev(v) if len(v) > 1 else 0.0)


def build_rows():
    """One dict per (setup, config, workload) that has all 15 rate x repeat trials."""
    trials = load()
    rows = []
    for (setup, gpu, engine, config), cell in sorted(trials.items(), key=lambda kv: (
            [s[0] for s in SOURCES].index(kv[0][0]), kv[0][3][::-1] != "1111", kv[0][3])):
        for w in WORKLOADS:
            expected = {(w, float(r), p) for r in RATES for p in REPEATS}
            if not expected <= cell.keys():
                continue  # this config/workload has not been run (or not pushed) yet
            price, per_repeat = None, []
            for p in REPEATS:
                cap, chain = None, True
                for r in RATES:
                    t = cell[(w, float(r), p)]
                    if t:
                        price = t["protocol"]["hourly_price"]
                    ok = bool(t and t["summary"]["meets_slo"])
                    if ok and chain:
                        s = t["summary"]
                        sessions = len({q["request_id"].rsplit(":", 1)[0] for q in t["requests"]})
                        per_repeat_k_sess = s["usd_per_1000_requests"] * len(t["requests"]) / sessions
                        cap = {"rate": r, "usd_m": s["usd_per_million_output_tokens"],
                               "usd_k": s["usd_per_1000_requests"],
                               "usd_k_sess": per_repeat_k_sess if w == "agent" else None,
                               "req_s": s["requests_per_s"], "tok_s": s["out_tokens_per_s"],
                               "req_per_session": len(t["requests"]) / sessions,
                               "out_per_req": sum(q["out_len"] for q in t["requests"]) / len(t["requests"])}
                    chain = chain and ok
                per_repeat.append(cap)
            caps = [c["rate"] if c else None for c in per_repeat]
            row = {"setup": setup, "gpu": gpu, "engine": engine, "config": config, "description": describe(config),
                   "workload": w, "hourly_price": price,
                   "capacity_per_repeat": " ".join("none" if c is None else f"{c:g}" for c in caps),
                   "capacity_min": min(caps) if all(c is not None for c in caps) else None,
                   "at_grid_ceiling": any(c == max(RATES) for c in caps if c is not None),
                   "servable_all_repeats": all(c is not None for c in caps)}
            for name, key in (("usd_per_million_output_tokens", "usd_m"), ("usd_per_1000_requests", "usd_k"),
                              ("usd_per_1000_sessions", "usd_k_sess"), ("requests_per_s", "req_s"),
                              ("out_tokens_per_s", "tok_s"), ("requests_per_session", "req_per_session"),
                              ("out_tokens_per_request", "out_per_req")):
                mean, sd = stats([c[key] if c else None for c in per_repeat]) if row["servable_all_repeats"] else (None, None)
                row[name] = mean
                if name.startswith("usd"):
                    row[name + "_sd"] = sd
            rows.append(row)
    return rows


def main():
    rows = build_rows()

    def money(row, key, digits):
        if row[key] is None:
            return "no rate passes" if row["capacity_per_repeat"] == "none none none" else "—"
        sign = "≤ " if row["at_grid_ceiling"] else ""
        return f"{sign}{row[key]:.{digits}f} ± {row[key + '_sd']:.{digits}f}"

    md = ["# Cost at capacity", "",
          "Generated by `cost/cost_table.py` from the trial logs in Git. Capacity per repeat = highest grid rate "
          "(0.5, 1, 2, 4, 8 req/s for chat, sessions/s for agent) meeting p99 TTFT ≤ 2 s and p99 TPOT ≤ 100 ms with "
          "every lower rate meeting it too. Costs are mean ± SD over 3 repeats at each repeat's capacity, at "
          "$0.71/h (L4) and $3.67/h (A100). `≤` marks setups that passed the top tested rate: their real capacity "
          "is higher and their cost lower. \"no rate passes\" means the SLO fails even at 0.5. "
          "\"—\" means some repeats pass and others don't.", "",
          "CPKS = continuous batching, PagedAttention, prefix caching, speculative decoding (1 = on). "
          "Configs 0100–0111 are not in Git yet.", ""]
    for w in WORKLOADS:
        unit = "req/s" if w == "chat" else "sessions/s"
        extra = "" if w == "chat" else " $ / 1,000 sessions |"
        md += [f"## {w.capitalize()}", "",
               f"| Setup | CPKS | Off | Capacity per repeat ({unit}) | $ / M output tokens | $ / 1,000 requests |{extra}",
               "|---|---|---|---|---:|---:|" + ("---:|" if w == "agent" else "")]
        for r in rows:
            if r["workload"] != w:
                continue
            line = (f"| {r['setup']} | {r['config']} | {r['description']} | {r['capacity_per_repeat']} | "
                    f"{money(r, 'usd_per_million_output_tokens', 2)} | {money(r, 'usd_per_1000_requests', 3)} |")
            if w == "agent":
                line += f" {money(r, 'usd_per_1000_sessions', 3)} |"
            md.append(line)
        md.append("")
    md += ["One agent session is one HotpotQA question: about 5 model requests (each step resends the growing "
           "history) with about 23 output tokens each; one chat request has about 168 output tokens. So per "
           "request, agent traffic is cheap; per output token, it is expensive.", "",
           "The speculative-decoding share ran with httpx 0.29.0 in the load generator, the other shares with 0.28.1; "
           "everything else in the protocol is identical."]
    (OUT / "cost_table.md").write_text("\n".join(md) + "\n")

    page = OUT / "index.html"  # calculator webpage: replace its one data line with the fresh numbers
    data = [[r["setup"], r["config"], r["workload"], r["capacity_min"], r["servable_all_repeats"], r["at_grid_ceiling"],
             *(None if r[k] is None else round(r[k], d) for k, d in (("usd_per_1000_requests", 5),
               ("usd_per_1000_sessions", 5), ("usd_per_million_output_tokens", 4))),
             r["capacity_per_repeat"]] for r in rows]
    html, count = re.subn(r"^const D=.*;$", lambda _: "const D=" + json.dumps(data, separators=(",", ":")) + ";",
                          page.read_text(), flags=re.M)
    if count != 1:
        raise ValueError("cost/index.html: expected exactly one 'const D=...;' line")
    page.write_text(html)
    print((OUT / "cost_table.md").read_text())


if __name__ == "__main__":
    main()
