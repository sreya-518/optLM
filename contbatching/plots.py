"""Figures for the continuous-batching results.

    python -m contbatching.plots --results contbatching/results \
        --fullload contbatching/results-fullload --out contbatching/figures

Grid rates above capacity (contbatching/results-rate*) are added to the latency
chart and trials.csv automatically when those folders exist.

Reads only the saved trial files (no GPU). Writes PNGs plus trials.csv, one row
of summary statistics per trial (no prompts or request IDs).
"""
import argparse
import csv
import json
from pathlib import Path
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402,F401

# Light-mode chart tokens (the dataviz reference palette; first three slots validate all-pairs).
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
CONTINUOUS, STATIC, HF = "#2a78d6", "#eb6834", "#1baf7a"
DPI = 200

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.family": "sans-serif", "font.size": 10, "text.color": INK,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK, "axes.titlesize": 11,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
    "legend.frameon": False, "legend.labelcolor": INK2,
})


def load(root):
    trials = []
    for path in sorted(Path(root).glob("*/*/repeat*/rate-*.json")):
        t = json.loads(path.read_text())
        s = t["summary"]
        trials.append({"workload": path.parts[-4], "label": path.parts[-3], "repeat": int(path.parts[-2][6:]),
                       "rate": t["rate"], "rate_unit": t["rate_unit"], "summary": s, "samples": t["samples"]})
    sweeps = {}
    for path in sorted(Path(root).glob("*/*/repeat*/sweep.json")):
        sweeps[(path.parts[-4], path.parts[-3], int(path.parts[-2][6:]))] = json.loads(path.read_text())
    return trials, sweeps


def mean_sd(values):
    return statistics.mean(values), (statistics.stdev(values) if len(values) > 1 else 0.0)


def finish(fig, path, note=None):
    if note:
        # Place the note just below everything already drawn (axis labels included), never over it.
        fig.canvas.draw()
        box = fig.get_tightbbox(fig.canvas.get_renderer())
        width, height = fig.get_size_inches()
        fig.text(box.x0 / width, (box.y0 - 0.12) / height, note, color=MUTED, fontsize=8, ha="left", va="top",
                 wrap=True)
    fig.savefig(path, dpi=DPI, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print("wrote", path)


def capacity_stats(sweeps, workload, label, hourly_price, trials):
    caps, costs = [], []
    for (w, l, r), sweep in sweeps.items():
        if w == workload and l == label and sweep["capacity"] is not None:
            caps.append(sweep["capacity"])
            trial = next(t for t in trials if (t["workload"], t["label"], t["repeat"], t["rate"]) ==
                         (w, l, r, sweep["capacity"]))
            costs.append(trial["summary"]["usd_per_million_output_tokens"])
    return caps, costs


def lowest_rate(trials, workload, label):
    return min(t["rate"] for t in trials if t["workload"] == workload and t["label"] == label)


def tokens_per_unit(bundle_dir, workload):
    rows = [json.loads(line) for line in (Path(bundle_dir) / f"{workload}.jsonl").read_text().splitlines()]
    units = len({r["session_id"] for r in rows}) if workload == "agent" else len(rows)
    return sum(r["out_len"] for r in rows) / units


# ---------------------------------------------------------------- figure 1
def cost_at_slo(trials, sweeps, bundle_dir, price, out):
    rows = []
    for workload, unit in (("chat", "requests/s"), ("agent", "sessions/s")):
        _, costs = capacity_stats(sweeps, workload, "continuous", price, trials)
        mean, sd = mean_sd(costs)
        rate = lowest_rate(trials, workload, "static-b16")
        bound = price * 1e6 / (3600 * rate * tokens_per_unit(bundle_dir, workload))
        rows.append((f"{workload.capitalize()}, static batching", bound, None, STATIC,
                     f"more than ${bound:.2f}  (fails even at {rate:g} {unit})"))
        rows.append((f"{workload.capitalize()}, continuous batching", mean, sd, CONTINUOUS,
                     f"${mean:.2f} ± {sd:.2f}"))
    fig, ax = plt.subplots(figsize=(8, 3.4))
    labels = [r[0] for r in rows][::-1]
    for i, (label, value, sd, color, text) in enumerate(rows[::-1]):
        lower_bound = sd is None
        ax.barh(i, value, height=0.55, color=color if not lower_bound else "none", edgecolor=color,
                hatch="////" if lower_bound else None, linewidth=1.2 if lower_bound else 0)
        if not lower_bound and sd:
            ax.errorbar(value, i, xerr=sd, color=INK2, capsize=3, linewidth=1)
        ax.text(value + (sd or 0) + 0.6, i, text + ("  →" if lower_bound else ""), va="center", color=INK,
                fontsize=9)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlim(0, max(r[1] for r in rows) * 1.75)
    ax.set_xlabel("$ per million output tokens at the highest rate that meets the latency target")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    ax.set_title("Cost per token at the latency target (lower is better)")
    finish(fig, out / "cost_at_slo.png",
           "Llama 3.1 8B on one L4 at $0.71/hour. Target: p99 time to first token ≤ 2 s and p99 time per output "
           "token ≤ 100 ms. Continuous: mean ± sd over 3 repeats. Static (batch 16; 8 and 32 are the same) never "
           "met the target, so its cost is a lower bound (hatched).")


# ---------------------------------------------------------------- figure 2
def latency_vs_load(trials, sweeps, out, extra=()):
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.4), sharex="col")
    for col, (workload, unit) in enumerate((("chat", "requests per second"), ("agent", "sessions per second"))):
        group = [t for t in list(trials) + list(extra) if t["workload"] == workload and t["label"] == "continuous"]
        rates = sorted({t["rate"] for t in group})
        caps = [s["capacity"] for (w, l, _), s in sweeps.items() if w == workload and l == "continuous"]
        for row, (key, scale, target, name) in enumerate((("ttft_p99_s", 1, 2.0, "p99 time to first token (s)"),
                                                          ("tpot_p99_s", 1000, 100, "p99 time per output token (ms)"))):
            ax = axes[row][col]
            for t in group:
                ax.scatter(t["rate"], t["summary"][key] * scale, s=18, color=CONTINUOUS, alpha=0.45, linewidths=0)
            means = [statistics.mean(t["summary"][key] * scale for t in group if t["rate"] == r) for r in rates]
            ax.plot(rates, means, color=CONTINUOUS, linewidth=2, solid_capstyle="round")
            ax.axhline(target, color=INK2, linewidth=1)
            ax.text(rates[-1], target, f"target {target:g}{' s' if row == 0 else ' ms'} ", va="bottom", ha="right",
                    color=INK2, fontsize=8.5)
            # Log scale: past capacity, latency grows by orders of magnitude.
            ax.set_yscale("log")
            ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
            ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            low = 0.2 if row == 0 else 40
            top = max(m for m in means) * 1.8
            ax.set_ylim(low, top)
            ticks = (0.5, 1, 2, 5, 10, 20, 50) if row == 0 else (50, 100, 200, 400)
            ax.set_yticks([v for v in ticks if low <= v <= top])
            ax.set_xticks([r for r in rates if r in (0.5, 1, 2, 4, 6, 8)])
            ax.set_xticklabels([f"{r:g}" for r in rates if r in (0.5, 1, 2, 4, 6, 8)])
            ax.axvline(statistics.mean(caps), color=MUTED, linewidth=1)
            if row == 1:
                ax.text(statistics.mean(caps), low * 1.15, f" capacity {statistics.mean(caps):.2f}",
                        color=INK2, fontsize=8.5)
                ax.set_xlabel(unit)
            ax.set_ylabel(name)
            if row == 0:
                ax.set_title(f"{workload.capitalize()} workload")
    fig.suptitle("Continuous batching: latency as load rises", x=0.01, ha="left", fontsize=12,
                 fontweight="bold", color=INK)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    finish(fig, out / "latency_vs_load.png",
           "Dots: each of 3 repeats; line: mean; log scale. Below capacity, time to first token stays far below 2 s "
           "and time per token reaches 100 ms first, so it sets capacity. Well above capacity the KV cache fills, "
           "vLLM preempts requests and both latencies jump. Static batching is not shown: every static trial stopped "
           "early because its p99 time to first token was certain to exceed 2 s.")


# ---------------------------------------------------------------- figure 3
def fullload_cost(full, out):
    order = [("hf-b8", "Hugging Face, static batch 8", HF), ("hf-b16", "Hugging Face, static batch 16", HF),
             ("static-b16", "vLLM, static batch 16", STATIC), ("continuous", "vLLM, continuous batching", CONTINUOUS)]
    values = {}
    for t in full:
        values[t["label"]] = (t["summary"]["usd_per_million_output_tokens"], t["summary"]["out_tokens_per_s"])
    fig, ax = plt.subplots(figsize=(8, 3.2))
    rows = [o for o in order if o[0] in values][::-1]
    compare = {"static-b16": ("hf-b16", "than Hugging Face batch 16 (engine)"),
               "continuous": ("static-b16", "than vLLM static (scheduling)")}
    for i, (key, name, color) in enumerate(rows):
        cost, tps = values[key]
        ax.barh(i, cost, height=0.55, color=color)
        text = f"${cost:.2f}   ({tps:.0f} tokens/s)"
        if key in compare:
            other, words = compare[key]
            text += f"   {values[other][0] / cost:.1f}x cheaper {words}"
        ax.text(cost + 0.08, i, text, va="center", color=INK, fontsize=9)
    ax.set_yticks(range(len(rows)), [r[1] for r in rows])
    ax.set_xlim(0, max(v[0] for v in values.values()) * 1.6)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("$ per million output tokens at full load")
    ax.set_title("Same 200 chat requests, every system fully busy (lower is better)")
    hf, st, co = values["hf-b16"][0], values["static-b16"][0], values["continuous"][0]
    finish(fig, out / "fullload_cost.png",
           f"Latency ignored: every request served, cost from output tokens per second at $0.71/hour. Hugging Face "
           f"batch 16 to vLLM continuous: {hf / co:.0f}x cheaper in total. Arrival rate 8 requests/s; continuous vLLM "
           "still had spare room, so its saving is a lower bound.")


# ---------------------------------------------------------------- figure 4
def occupancy(full, out):
    fig, ax = plt.subplots(figsize=(8, 3.4))
    for key, name, color in (("static-b16", "vLLM, static batch 16", STATIC),
                             ("continuous", "vLLM, continuous batching", CONTINUOUS)):
        trial = next(t for t in full if t["label"] == key)
        xs = [s["t_s"] for s in trial["samples"] if s["running"] is not None]
        ys = [s["running"] for s in trial["samples"] if s["running"] is not None]
        ax.plot(xs, ys, color=color, linewidth=1.6, label=f"{name}: mean {statistics.mean(ys):.1f} running, "
                f"done at {trial['summary']['wall_s']:.0f} s")
    ax.set_xlabel("seconds since the first request")
    ax.set_ylabel("requests running on the GPU")
    ax.set_ylim(0, None)
    ax.legend(loc="upper right", fontsize=8.5)
    ax.set_title("Same 200 chat requests: how full the GPU stays")
    finish(fig, out / "occupancy_fullload.png",
           "Sampled every 0.5 s from vLLM's metrics. Static batches drain as their shorter requests finish and "
           "no new request may join, so the GPU runs a few requests at a time. Continuous batching fills every "
           "free slot at once and finishes the same work far sooner.")


# ---------------------------------------------------------------- figure 5
def step_time(trials, full, out):
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for workload, marker, face in (("chat", "o", CONTINUOUS), ("agent", "s", "none")):
        group = [t for t in trials if t["workload"] == workload and t["label"] == "continuous"]
        ax.scatter([t["summary"]["running_mean"] for t in group], [t["summary"]["tpot_p50_s"] * 1000 for t in group],
                   s=42, marker=marker, facecolors=face, edgecolors=CONTINUOUS, linewidths=1.4,
                   label=f"continuous, {workload} (each trial)")
    st = next(t for t in full if t["label"] == "static-b16")["summary"]
    ax.scatter([st["running_mean"]], [st["tpot_p50_s"] * 1000], s=60, marker="D", color=STATIC,
               label="static batch 16, full load")
    ax.set_xlim(0, None)
    ax.set_ylim(0, None)
    ax.set_xlabel("average requests running on the GPU")
    ax.set_ylabel("median time per output token (ms)")
    ax.legend(loc="lower right", fontsize=8.5)
    ax.set_title("Running 10x more requests makes each token only about a third slower")
    finish(fig, out / "step_time_vs_batch.png",
           "Each decode step reads all 16 GB of model weights, so on an L4 a step takes about 60 ms with a few "
           "requests and only about 80 ms with fifty, so output per second grows with the number of requests running "
           "(about 7x for 10x more requests). Continuous batching keeps that number high. Agent steps have long prompts, so their "
           "prefill adds time.")


def write_csv(trials, full, out, extra=()):
    keys = ["planned_requests", "successful_requests", "errors", "aborted", "meets_slo", "ttft_p50_s", "ttft_p99_s",
            "tpot_p50_s", "tpot_p99_s", "out_tokens_per_s", "usd_per_million_output_tokens", "running_mean",
            "running_peak", "kv_usage_peak_fraction", "preemptions", "wall_s"]
    with (out / "trials.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["set", "workload", "config", "repeat", "rate", "rate_unit"] + keys)
        for name, group in (("capacity", trials), ("above-capacity grid rates", extra), ("full-load", full)):
            for t in group:
                writer.writerow([name, t["workload"], t["label"], t["repeat"], t["rate"], t["rate_unit"]] +
                                [t["summary"].get(k) for k in keys])
    print("wrote", out / "trials.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=Path("contbatching/results"))
    parser.add_argument("--fullload", type=Path, default=Path("contbatching/results-fullload"))
    parser.add_argument("--bundle", type=Path, default=Path("traffic/data/shared-v1"))
    parser.add_argument("--hourly-price", type=float, default=0.71)
    parser.add_argument("--out", type=Path, default=Path("contbatching/figures"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    trials, sweeps = load(args.results)
    full, _ = load(args.fullload)
    extra = [t for folder in sorted(args.results.parent.glob("results-rate*")) for t in load(folder)[0]]
    cost_at_slo(trials, sweeps, args.bundle, args.hourly_price, args.out)
    latency_vs_load(trials, sweeps, args.out, extra)
    fullload_cost(full, args.out)
    occupancy(full, args.out)
    step_time(trials, full, args.out)
    write_csv(trials, full, args.out, extra)


if __name__ == "__main__":
    main()
