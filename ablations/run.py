"""Run assigned CPKS combinations against the frozen team workload."""
import argparse
import asyncio
from contextlib import ExitStack
import json
import logging
import math
from pathlib import Path
import re
import shlex

from contbatching import benchmark as cb
from prefixcaching import benchmark as pc
from traffic import bundle

ASSIGNMENTS = {
    "sreya": ("0000", "0001", "0010", "0011"),
    "mikul": ("0100", "0101", "0110", "0111"),
    "raghav": ("1000", "1001", "1010", "1011"),
    "joshita": ("1100", "1101", "1110", "1111"),
}
CONFIGS = tuple(c for group in ASSIGNMENTS.values() for c in group)
RATES = (0.5, 1, 2, 4, 8)
SPEC = {"method": "ngram", "num_speculative_tokens": 4,
        "prompt_lookup_min": 2, "prompt_lookup_max": 4}
SPEC_METRICS = {"draft_tokens": "vllm:spec_decode_num_draft_tokens_total",
                "accepted_tokens": "vllm:spec_decode_num_accepted_tokens_total"}


def server_command(manifest, config, port):
    command = pc.server_command(manifest, config[2] == "1", port, 3422552064)
    command += ["--max-num-seqs", "256" if config[1] == "1" else "3"]
    if config[3] == "1":
        command += ["--speculative-config", json.dumps(SPEC)]
    return command


def parse_metrics(text):
    metrics = cb.parse_metrics(text)
    for key, name in SPEC_METRICS.items():
        values = re.findall(r"^" + re.escape(name) + r"(?:\{[^\n]*\})?\s+([0-9.eE+-]+)\s*$",
                            text, re.MULTILINE)
        if values:
            numbers = [float(v) for v in values]
            if any(not math.isfinite(v) or v < 0 for v in numbers):
                raise ValueError(f"invalid metric: {name}")
            metrics[key] = sum(numbers)
    return metrics


def check_trial(trial):
    """Keep broken trials, but never resume past them or use them as capacity."""
    s = trial["summary"]
    return (s["successful_requests"] == s["planned_requests"] == len(trial["requests"])
            and not s["errors"] and not s["metric_errors"] and not s["aborted"])


def add_counter_summary(trial, config):
    before, after = trial["metrics"]["before"], trial["metrics"]["after"]
    summary = trial["summary"]
    for keys, output, required in [(("hits", "queries"), "prefix_cache_hit_rate", config[2] == "1"),
                                   (("accepted_tokens", "draft_tokens"), "spec_acceptance_rate", config[3] == "1")]:
        summary[output] = None
        if all(k in before and k in after for k in keys):
            numerator, denominator = (after[k] - before[k] for k in keys)
            if 0 <= numerator <= denominator:
                summary[output] = numerator / denominator if denominator else None
            else:
                summary["metric_errors"].append(f"inconsistent counters: {output}")
        elif required:
            summary["metric_errors"].append(f"missing counters: {output}")
    summary["meets_slo"] = summary["meets_slo"] and check_trial(trial)


def jobs(configs, workloads, rates, repeats):
    for repeat in repeats:
        order = configs[repeat % len(configs):] + configs[:repeat % len(configs)]
        for config in order:
            for workload in workloads:
                for rate in rates:
                    yield config, workload, rate, repeat


def save(path, value):
    if path.exists():
        raise FileExistsError(path)
    partial = path.with_suffix(".partial")
    with partial.open("x") as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write("\n")
    partial.rename(path)


async def measure(*args, **kwargs):
    task = asyncio.create_task(cb.run_trial(*args, **kwargs))
    began = asyncio.get_running_loop().time()
    try:
        while not task.done():
            done, _ = await asyncio.wait({task}, timeout=15)
            if not done:
                logging.info("Replay/warm-up active: %.0fs elapsed", asyncio.get_running_loop().time() - began)
        return task.result()
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


def run(args):
    manifest = bundle.verify(args.bundle)
    if manifest["max_context"] != 8192 or any(r not in manifest["rates"] for r in args.rates):
        raise ValueError("requires 8192 context and frozen schedules for every selected rate")
    configs = list(args.configs or ASSIGNMENTS[args.person])
    workloads = args.workloads
    repeats = args.repeats if args.repeats is not None else ([0] if args.pilot else [0, 1, 2])
    rates = args.rates
    if args.dry_run:
        for config, workload, rate, repeat in jobs(configs, workloads, rates, repeats):
            print(f"CPKS={config} {workload} rate={rate:g} repeat={repeat} "
                  f"gate={'passthrough' if config[0] == '1' else 'static'} batch=16\n"
                  + shlex.join(server_command(manifest, config, args.port)))
        return
    env = cb.environment()
    if env["vllm"] != "0.31.0" or not env["gpu"] or len(env["gpu"].splitlines()) != 1 or "L4" not in env["gpu"]:
        raise ValueError("requires vLLM 0.31.0 and exactly one NVIDIA L4")
    protocol = {"bundle_id": manifest["bundle_id"], "model": manifest["model"],
                "model_revision": manifest["tokenizer_commit"], "max_context": 8192,
                "kv_cache_bytes": 3422552064, "hourly_price": 0.71, "batch_size": 16,
                "max_num_seqs_on": 256, "max_num_seqs_off": 3, "speculation": SPEC,
                "warmup_requests": 20, "slo_ttft_s": 2, "slo_tpot_s": 0.1,
                "pilot": args.pilot, "environment": env,
                "runner_sha256": bundle.digest(Path(__file__)),
                "bundle_loader_sha256": bundle.digest(Path(bundle.__file__))}
    protocol_id = bundle.identity(protocol)
    root = args.out / ("pilot" if args.pilot else "full")
    for config, workload, rate, repeat in jobs(configs, workloads, rates, repeats):
        directory = root / config / workload / f"rate-{rate:g}" / f"repeat-{repeat}"
        completed = list(directory.glob("attempt-*/trial.json"))
        if len(completed) > 1:
            valid = [p for p in completed if check_trial(json.loads(p.read_text()))]
            if len(valid) > 1:
                raise ValueError(f"duplicate completed trials: {directory}")
        for path in completed:
            old = json.loads(path.read_text())
            if old["protocol_id"] != protocol_id:
                raise ValueError(f"protocol changed; choose a new --out: {path}")
        if any(check_trial(json.loads(p.read_text())) for p in completed):
            print(f"Skipping completed {directory}", flush=True)
            continue
        directory.mkdir(parents=True, exist_ok=True)
        attempt = directory / f"attempt-{len(list(directory.glob('attempt-*'))) + 1:03d}"
        attempt.mkdir()
        command = server_command(manifest, config, args.port)
        metadata = {"protocol": protocol, "protocol_id": protocol_id, "config": config,
                    "workload": workload, "rate": rate, "repeat": repeat,
                    "server_command": command, "rate_unit": manifest["units"][workload]}
        save(attempt / "protocol.json", metadata)
        handler = logging.FileHandler(attempt / "progress.log", mode="x")
        handler.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
        logging.getLogger().addHandler(handler)
        try:
            print(f"Running {directory}; logs: {attempt}", flush=True)
            _, units, starts = bundle.load(args.bundle, workload, rate)
            if args.pilot:
                limit = 20 if workload == "chat" else 4
                units, starts = units[:limit], starts[:limit]
            with ExitStack() as stack:
                upstream = stack.enter_context(pc.server(command, attempt / "server.log", args.port))
                target = stack.enter_context(cb.gate_process(upstream, args.gate_port,
                    "passthrough" if config[0] == "1" else "static", 16, attempt / "gate.log"))
                trial = asyncio.run(measure(target, manifest, units, starts, workload,
                    config[2] == "1", 0.71, early_stop=False, metrics_parser=parse_metrics))
            trial.update(metadata)
            add_counter_summary(trial, config)
            save(attempt / "trial.json", trial)
            if not check_trial(trial):
                raise RuntimeError(f"incomplete or invalid trial saved in {attempt}; rerun to retry")
            print(json.dumps(trial["summary"]), flush=True)
        except BaseException as error:
            logging.exception("Trial failed: %s", attempt)
            save(attempt / "failure.json", {"error": str(error)})
            raise
        finally:
            logging.getLogger().removeHandler(handler)
            handler.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--person", choices=ASSIGNMENTS)
    selection.add_argument("--configs", nargs="+", choices=CONFIGS)
    parser.add_argument("--bundle", type=Path, default=Path("traffic/data/shared-v1"))
    parser.add_argument("--out", type=Path, default=Path("ablations/results"))
    parser.add_argument("--workloads", nargs="+", choices=["chat", "agent"], default=["chat", "agent"])
    parser.add_argument("--rates", type=float, nargs="+", choices=RATES, default=list(RATES))
    parser.add_argument("--repeats", type=int, nargs="+", choices=[0, 1, 2])
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--port", type=int, default=8012)
    parser.add_argument("--gate-port", type=int, default=8013)
    args = parser.parse_args()
    if not (0 < args.port < 65536 and 0 < args.gate_port < 65536) or args.port == args.gate_port:
        parser.error("use two distinct valid ports")
    for values in (args.configs or [], args.workloads, args.rates, args.repeats or []):
        if len(values) != len(set(values)):
            parser.error("duplicate selections are not allowed")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    run(args)


if __name__ == "__main__":
    main()
