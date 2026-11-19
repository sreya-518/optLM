"""Summarize continuous-batching sweeps: capacity, cost at capacity, and uncertainty.

    python -m contbatching.report contbatching/results --markdown contbatching/RESULTS-draft.md

For every workload and configuration it reports, per repeat, the capacity (the
highest passing rate) and the first failing rate, then the mean and standard
deviation across repeats of capacity, throughput and cost at capacity. Each p99
gets a 95% bootstrap confidence interval (resampling requests), because p99
from 200-1,000 requests rests on only a few values. When a configuration fails
even at the lowest tried rate, its cost is reported as a lower bound.
"""
import argparse
import json
import math
from pathlib import Path
import random
import statistics

from prefixcaching.benchmark import percentile
from traffic import bundle

PROTOCOL_KEYS = ("bundle_id", "model_revision", "kv_cache_bytes", "prefix_cache", "hourly_price",
                 "slo_ttft_s", "slo_tpot_s", "warmup_requests")


def bootstrap_p99(values, resamples=1000, seed=0):
    if len(values) < 2:
        return None
    rng = random.Random(seed)
    estimates = sorted(percentile([rng.choice(values) for _ in values], 99) for _ in range(resamples))
    return [estimates[int(0.025 * resamples)], estimates[int(0.975 * resamples) - 1]]


def tokens_per_unit(directory, workload):
    rows = bundle.read_jsonl(directory / f"{workload}.jsonl")
    units = len(rows) if workload == "chat" else len({row["session_id"] for row in rows})
    return sum(row["out_len"] for row in rows) / units


def mean_sd(values):
    if not values:
        return None
    return {"mean": statistics.mean(values), "sd": statistics.stdev(values) if len(values) > 1 else 0.0,
            "n": len(values)}


def load_sweeps(results):
    sweeps = []
    for path in sorted(results.rglob("sweep.json")):
        folder = path.parent
        meta = json.loads((folder / "protocol.json").read_text())
        trials = {json.loads(p.read_text())["rate"]: p for p in folder.glob("rate-*.json")}
        sweeps.append({"folder": folder, "sweep": json.loads(path.read_text()), "protocol": meta["protocol"],
                       "config": meta["config"], "trial_paths": trials})
    if not sweeps:
        raise ValueError(f"no sweep.json files under {results}")
    reference = {key: sweeps[0]["protocol"][key] for key in PROTOCOL_KEYS}
    for item in sweeps:
        differing = [k for k in PROTOCOL_KEYS if item["protocol"][k] != reference[k]]
        if differing:
            raise ValueError(f"mixed protocols ({', '.join(differing)}) in {item['folder']}; "
                             "keep different settings in different result directories")
    return sweeps, reference


def summarize_capacity_trial(path):
    trial = json.loads(path.read_text())
    ok = [r["response"] for r in trial["requests"] if r["error"] is None]
    ttft = [r["ttft_s"] for r in ok]
    tpot = [r["tpot_s"] for r in ok if r["tpot_s"] is not None]
    s = trial["summary"]
    return {"rate": trial["rate"], "units": trial["units"], "requests": s["planned_requests"],
            "ttft_p99_s": s["ttft_p99_s"], "ttft_p99_ci95": bootstrap_p99(ttft),
            "tpot_p99_s": s["tpot_p99_s"], "tpot_p99_ci95": bootstrap_p99(tpot),
            "out_tokens_per_s": s["out_tokens_per_s"],
            "usd_per_million_output_tokens": s["usd_per_million_output_tokens"],
            "usd_per_1000_requests": s["usd_per_1000_requests"],
            "running_mean": s.get("running_mean"), "batch_size_mean": s.get("batch_size_mean"),
            "gate_wait_p99_s": s.get("gate_wait_p99_s"), "preemptions": s.get("preemptions")}


def report(results, bundle_dir):
    sweeps, protocol = load_sweeps(results)
    output = {"protocol": protocol, "workloads": {}}
    for workload in ("chat", "agent"):
        group = [s for s in sweeps if s["config"]["workload"] == workload]
        if not group:
            continue
        per_unit = tokens_per_unit(bundle_dir, workload)
        configs = {}
        for label in sorted({s["config"]["label"] for s in group}):
            repeats = []
            for item in sorted((s for s in group if s["config"]["label"] == label),
                               key=lambda s: s["config"]["repeat"]):
                sweep = item["sweep"]
                entry = {"repeat": item["config"]["repeat"], "capacity": sweep["capacity"],
                         "first_fail": sweep["first_fail"], "at_grid_ceiling": sweep["at_grid_ceiling"],
                         "trials": sweep["trials"]}
                if sweep["capacity"] is not None:
                    entry["at_capacity"] = summarize_capacity_trial(item["trial_paths"][sweep["capacity"]])
                else:
                    lowest = min(t["rate"] for t in sweep["trials"])
                    entry["cost_lower_bound_usd_per_million"] = \
                        protocol["hourly_price"] * 1e6 / (3600 * lowest * per_unit)
                repeats.append(entry)
            passing = [r for r in repeats if r["capacity"] is not None]
            stats = {"repeats": len(repeats), "repeats_without_capacity": len(repeats) - len(passing)}
            if passing and len(passing) == len(repeats):
                stats.update(
                    capacity=mean_sd([r["capacity"] for r in passing]),
                    out_tokens_per_s=mean_sd([r["at_capacity"]["out_tokens_per_s"] for r in passing]),
                    usd_per_million_output_tokens=mean_sd(
                        [r["at_capacity"]["usd_per_million_output_tokens"] for r in passing]),
                    usd_per_1000_requests=mean_sd([r["at_capacity"]["usd_per_1000_requests"] for r in passing]),
                    any_at_grid_ceiling=any(r["at_grid_ceiling"] for r in passing))
            elif not passing:
                stats["cost_lower_bound_usd_per_million"] = min(r["cost_lower_bound_usd_per_million"]
                                                                for r in repeats)
            configs[label] = {"by_repeat": repeats, "statistics": stats}
        comparison = {}
        continuous = configs.get("continuous", {}).get("statistics", {})
        for label, item in configs.items():
            if not label.startswith("static"):
                continue
            static = item["statistics"]
            if "usd_per_million_output_tokens" in continuous and "usd_per_million_output_tokens" in static:
                c, s = continuous["usd_per_million_output_tokens"]["mean"], \
                    static["usd_per_million_output_tokens"]["mean"]
                comparison[label] = {"cost_saving_fraction": 1 - c / s,
                                     "capacity_ratio": continuous["capacity"]["mean"] / static["capacity"]["mean"]}
            elif "usd_per_million_output_tokens" in continuous and "cost_lower_bound_usd_per_million" in static:
                c = continuous["usd_per_million_output_tokens"]["mean"]
                comparison[label] = {"cost_saving_fraction_at_least":
                                     1 - c / static["cost_lower_bound_usd_per_million"]}
        output["workloads"][workload] = {"configs": configs, "continuous_vs_static": comparison}
    return output


def fmt(stat, scale=1.0, digits=3):
    if not stat:
        return "—"
    return f"{stat['mean'] * scale:.{digits}f} ± {stat['sd'] * scale:.{digits}f}"


def markdown(data):
    p = data["protocol"]
    lines = ["# Continuous batching results (draft)", "",
             f"Bundle `{p['bundle_id'][:12]}`, KV budget {p['kv_cache_bytes']:,} bytes, "
             f"prefix cache {'on' if p['prefix_cache'] else 'off'}, ${p['hourly_price']}/hour, "
             f"SLO p99 TTFT ≤ {p['slo_ttft_s']} s and p99 TPOT ≤ {p['slo_tpot_s'] * 1000:.0f} ms.", ""]
    for workload, block in data["workloads"].items():
        lines += [f"## {workload.capitalize()}", "",
                  "| Configuration | Repeats | Capacity (mean ± sd) | Output tokens/s at capacity | "
                  "$ per million output tokens | $ per 1,000 requests |",
                  "| --- | ---: | ---: | ---: | ---: | ---: |"]
        for label, item in block["configs"].items():
            s = item["statistics"]
            if "capacity" in s:
                ceiling = " (grid ceiling)" if s.get("any_at_grid_ceiling") else ""
                lines.append(f"| {label} | {s['repeats']} | {fmt(s['capacity'], digits=3)}{ceiling} | "
                             f"{fmt(s['out_tokens_per_s'], digits=1)} | "
                             f"{fmt(s['usd_per_million_output_tokens'])} | {fmt(s['usd_per_1000_requests'])} |")
            elif "cost_lower_bound_usd_per_million" in s:
                lines.append(f"| {label} | {s['repeats']} | below lowest tried rate | — | "
                             f"> {s['cost_lower_bound_usd_per_million']:.2f} | — |")
            else:
                lines.append(f"| {label} | {s['repeats']} | mixed: some repeats without capacity | — | — | — |")
        lines.append("")
        for label, item in block["configs"].items():
            for r in item["by_repeat"]:
                if "at_capacity" in r:
                    a = r["at_capacity"]
                    ci = lambda v: f"[{v[0]:.3f}, {v[1]:.3f}]" if v else "n/a"
                    lines.append(f"- {label}, repeat {r['repeat']}: capacity {r['capacity']} "
                                 f"(first fail {r['first_fail']}), {a['requests']} requests; p99 TTFT "
                                 f"{a['ttft_p99_s']:.3f} s, 95% CI {ci(a['ttft_p99_ci95'])}; p99 TPOT "
                                 f"{(a['tpot_p99_s'] or 0) * 1000:.0f} ms")
        lines.append("")
        for label, c in block["continuous_vs_static"].items():
            if "cost_saving_fraction" in c:
                lines.append(f"- Continuous vs {label}: {c['cost_saving_fraction']:.0%} lower cost per token, "
                             f"{c['capacity_ratio']:.1f}× capacity.")
            else:
                lines.append(f"- Continuous vs {label}: at least {c['cost_saving_fraction_at_least']:.0%} "
                             "lower cost per token (static failed at every tried rate).")
        lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", type=Path)
    parser.add_argument("--bundle", type=Path, default=Path("traffic/data/shared-v1"))
    parser.add_argument("--markdown", type=Path, help="also write a markdown summary here")
    args = parser.parse_args()
    data = report(args.results, args.bundle)
    print(json.dumps(data, indent=2, allow_nan=False))
    if args.markdown:
        args.markdown.write_text(markdown(data) + "\n")


if __name__ == "__main__":
    main()
