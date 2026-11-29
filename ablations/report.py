"""Validate and merge full ablation results; missing trials remain explicit."""
import argparse
import csv
import itertools
import json
from pathlib import Path
import statistics

from ablations.run import CONFIGS, RATES, check_trial, save
from traffic import bundle

METRICS = ("ttft_p99_s", "tpot_p99_s", "out_tokens_per_s",
           "usd_per_million_output_tokens", "dispatch_lateness_p99_s",
           "kv_usage_peak_fraction", "prefix_cache_hit_rate", "spec_acceptance_rate")
EXPECTED = set(itertools.product(CONFIGS, ("chat", "agent"), RATES, range(3)))


def key(trial):
    return trial["config"], trial["workload"], trial["rate"], trial["repeat"]


def collect(directories):
    trials, protocols, invalid = {}, set(), []
    paths = set(p.resolve() for directory in directories for p in directory.rglob("trial.json"))
    for path in sorted(paths):
        trial = json.loads(path.read_text())
        protocol = trial["protocol"]
        if protocol["pilot"]:
            raise ValueError(f"pilot results cannot enter the full report: {path}; select the full/ directory")
        if trial["protocol_id"] != bundle.identity(protocol):
            raise ValueError(f"protocol checksum mismatch: {path}")
        protocols.add(trial["protocol_id"])
        if len(protocols) > 1:
            raise ValueError("mixed protocols; compare matching code, hardware, versions and settings")
        trial_key = key(trial)
        if trial_key not in EXPECTED:
            raise ValueError(f"unexpected trial: {path}")
        if not check_trial(trial):
            invalid.append(str(path))
            continue
        if trial_key in trials:
            raise ValueError(f"duplicate completed trial: {trial_key}")
        trials[trial_key] = trial
    return trials, invalid


def capacity_rows(trials):
    rows = []
    for config, workload in itertools.product(CONFIGS, ("chat", "agent")):
        repeat_rows = []
        for repeat in range(3):
            group = [trials.get((config, workload, rate, repeat)) for rate in RATES]
            complete = all(t is not None for t in group)
            passing = [t for t in group if t is not None and t["summary"]["meets_slo"]]
            best = max(passing, key=lambda t: t["rate"]) if complete and passing else None
            repeat_rows.append({"repeat": repeat, "complete": complete,
                                "capacity": best["rate"] if best else None,
                                "at_grid_ceiling": bool(best and best["rate"] == max(RATES)),
                                "out_tokens_per_s": best["summary"]["out_tokens_per_s"] if best else None,
                                "usd_per_million_output_tokens": best["summary"]["usd_per_million_output_tokens"] if best else None})
        row = {"config": config, "workload": workload, "complete": all(r["complete"] for r in repeat_rows),
               "repeats": repeat_rows}
        for metric in ("capacity", "out_tokens_per_s", "usd_per_million_output_tokens"):
            values = [r[metric] for r in repeat_rows]
            usable = row["complete"] and all(v is not None for v in values)
            row[metric + "_mean"] = statistics.mean(values) if usable else None
            row[metric + "_sd"] = statistics.stdev(values) if usable else None
        rows.append(row)
    return rows


def comparisons(trials):
    rows = []
    for trial_key, off in sorted(trials.items()):
        config, workload, rate, repeat = trial_key
        for index, factor in enumerate("CPKS"):
            if config[index] != "0":
                continue
            on_config = config[:index] + "1" + config[index + 1:]
            on = trials.get((on_config, workload, rate, repeat))
            if on is None:
                continue
            row = {"factor": factor, "off_config": config, "on_config": on_config,
                   "workload": workload, "rate": rate, "repeat": repeat,
                   "off_meets_slo": off["summary"]["meets_slo"], "on_meets_slo": on["summary"]["meets_slo"]}
            for metric in METRICS:
                a, b = off["summary"].get(metric), on["summary"].get(metric)
                row[metric + "_on_minus_off"] = b - a if a is not None and b is not None else None
            rows.append(row)
    return rows


def write_csv(path, rows, fields):
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def report(directories, out):
    if any(not p.is_dir() for p in directories):
        raise ValueError("every input must be an existing results directory")
    trials, invalid = collect(directories)
    missing = sorted(EXPECTED - trials.keys())
    capacities = capacity_rows(trials)
    out.mkdir(parents=True, exist_ok=False)
    save(out / "summary.json", {"expected_trials": len(EXPECTED), "valid_trials": len(trials),
                               "missing": missing, "invalid_attempts": invalid, "capacities": capacities})
    rows = [{"config": k[0], "workload": k[1], "rate": k[2], "repeat": k[3],
             "meets_slo": t["summary"]["meets_slo"],
             **{metric: t["summary"].get(metric) for metric in METRICS}} for k, t in sorted(trials.items())]
    write_csv(out / "trials.csv", rows, ["config", "workload", "rate", "repeat", "meets_slo", *METRICS])
    differences = comparisons(trials)
    write_csv(out / "comparisons.csv", differences,
              ["factor", "off_config", "on_config", "workload", "rate", "repeat",
               "off_meets_slo", "on_meets_slo", *[m + "_on_minus_off" for m in METRICS]])
    lines = ["# Ablation results", "", f"Valid trials: {len(trials)}/{len(EXPECTED)}. Missing: {len(missing)}. "
             f"Invalid attempts: {len(invalid)}.", "",
             "Capacity is the highest passing frozen-grid rate. Incomplete repeats have no capacity estimate.", "",
             "| CPKS | Workload | Complete | Capacity mean ± sample SD |",
             "| --- | --- | --- | --- |"]
    for row in capacities:
        value = (f"{row['capacity_mean']:.3g} ± {row['capacity_sd']:.3g}"
                 if row["capacity_mean"] is not None else "unavailable")
        lines.append(f"| {row['config']} | {row['workload']} | {row['complete']} | {value} |")
    lines += ["", "Chat rates are requests/s; agent rates are session starts/s. A capacity of 8 is a grid ceiling.",
              "C and P use scheduling/reservation proxies; S uses four-token n-gram speculation.",
              "comparisons.csv contains paired on-minus-off differences with the other three switches fixed.",
              "Inspect SLO flags and dispatch lateness before interpreting throughput or cost differences."]
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print(f"Saved {out}: {len(trials)}/{len(EXPECTED)} valid trials, {len(missing)} missing")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True, help="new report directory")
    args = parser.parse_args()
    report(args.directories, args.out)


if __name__ == "__main__":
    main()
