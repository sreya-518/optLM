"""Paired vLLM prefix-cache ablation using the team's frozen bursty traffic."""
import argparse
import asyncio
from contextlib import contextmanager
from importlib.metadata import version
import json
import logging
import math
import os
from pathlib import Path
import re
import signal
import socket
import statistics
import subprocess
import time

import httpx
from traffic import bundle, replay

logger = logging.getLogger(__name__)
PROGRESS_INTERVAL_S = 15


def percentile(values, p):
    values = sorted(values)
    if not values:
        return None
    index = (len(values) - 1) * p / 100
    lo, hi = math.floor(index), math.ceil(index)
    return values[lo] + (values[hi] - values[lo]) * (index - lo)


def summarize_trial(results, wall, planned, hourly_price):
    ok = [r for r in results if r["error"] is None]
    ttft = [r["response"]["ttft_s"] for r in ok]
    tpot = [r["response"]["tpot_s"] for r in ok if r["response"]["tpot_s"] is not None]
    throughput = sum(r["response"]["output_tokens"] for r in ok) / wall
    requests_per_s = len(ok) / wall
    complete = len(ok) == planned
    return {"planned_requests": planned, "sent_requests": len(results), "successful_requests": len(ok),
            "errors": len(results) - len(ok), "wall_s": wall,
            "ttft_p99_s": percentile(ttft, 99), "tpot_p99_s": percentile(tpot, 99),
            "out_tokens_per_s": throughput, "requests_per_s": requests_per_s,
            "meets_slo": complete and bool(ttft) and percentile(ttft, 99) <= 2
                         and (not tpot or percentile(tpot, 99) <= 0.1),
            "usd_per_million_output_tokens": hourly_price * 1_000_000 / (3600 * throughput)
                                            if complete and throughput else None,
            "usd_per_1000_requests": hourly_price * 1000 / (3600 * requests_per_s)
                                     if complete and requests_per_s else None,
            "dispatch_lateness_p99_s": percentile([r["lateness_s"] for r in results], 99)}


def parse_metrics(text):
    names = {"hits": "vllm:prefix_cache_hits", "queries": "vllm:prefix_cache_queries",
             "kv_usage": "vllm:kv_cache_usage_perc", "running": "vllm:num_requests_running",
             "preemptions": "vllm:num_preemptions"}
    output = {}
    for key, name in names.items():
        samples = re.findall(r"^" + re.escape(name) + r"(?:_total)?(?:\{[^\n]*\})?\s+([0-9.eE+-]+)\s*$",
                             text, re.MULTILINE)
        if samples:
            values = [float(sample) for sample in samples]
            if any(not math.isfinite(value) or value < 0 for value in values):
                raise ValueError(f"invalid metric: {name}")
            output[key] = max(values) if key == "kv_usage" else sum(values)
    if not all(key in output for key in ("kv_usage", "running", "preemptions")):
        raise ValueError("required vLLM metrics missing; check the server version")
    return output


async def measure(base_url, manifest, units, starts, workload, cache, hourly_price, warmup=20):
    limits = httpx.Limits(max_connections=None, max_keepalive_connections=None)
    async with httpx.AsyncClient(limits=limits, timeout=600) as http:
        async def send(row):
            began = time.perf_counter()
            response = await replay.completion(http, base_url, manifest["model"], row)
            elapsed = time.perf_counter() - began
            if response["output_tokens"] is None:
                raise ValueError("server must return streamed completion token usage")
            response["latency_s"] = elapsed
            response["tpot_s"] = max(0, elapsed - response["ttft_s"]) / (row["out_len"] - 1) \
                if row["out_len"] > 1 else None
            return response

        async def scrape():
            response = await http.get(base_url + "/metrics", timeout=10)
            response.raise_for_status()
            return parse_metrics(response.text)

        rows = units if workload == "chat" else [row for session in units for row in session]
        logger.info("Warm-up starting: %d requests", warmup)
        for i in range(warmup):
            row = rows[i % len(rows)]
            await send({**row, "out_len": min(16, row["out_len"])})
            if (i + 1) % 5 == 0 or i + 1 == warmup:
                logger.info("Warm-up completed: %d/%d requests", i + 1, warmup)
        if cache:
            logger.info("Resetting prefix cache after warm-up")
            reset = await http.post(base_url + "/reset_prefix_cache", timeout=30)
            reset.raise_for_status()
            if reset.content and reset.json() is False:
                raise ValueError("server refused to reset the prefix cache")
        before = await scrape()
        if cache and not all(key in before for key in ("hits", "queries")):
            raise ValueError("prefix-cache counters missing")
        samples = [before]
        metric_errors = []
        stop = asyncio.Event()

        async def sample():
            while not stop.is_set():
                try:
                    samples.append(await scrape())
                except Exception as error:
                    metric_errors.append(str(error))
                    logger.error("Metrics sampling failed: %s", error)
                    return
                try:
                    await asyncio.wait_for(stop.wait(), timeout=0.5)
                except asyncio.TimeoutError:
                    pass

        sent = finished = errors = 0
        replay_started = time.monotonic()

        async def measured_send(row):
            nonlocal sent, finished, errors
            sent += 1
            try:
                return await send(row)
            except Exception:
                errors += 1
                raise
            finally:
                finished += 1

        async def progress():
            while not stop.is_set():
                try:
                    await asyncio.wait_for(stop.wait(), timeout=PROGRESS_INTERVAL_S)
                except asyncio.TimeoutError:
                    logger.info("Replay progress: finished %d/%d requests; sent %d; active %d; "
                                "errors %d; elapsed %.0fs", finished, len(rows), sent,
                                sent - finished, errors, time.monotonic() - replay_started)

        logger.info("Measured replay starting: %s, %d requests, %d arrivals; "
                    "last scheduled arrival at %.1fs", workload, len(rows), len(starts), max(starts, default=0))
        sampler = asyncio.create_task(sample())
        reporter = asyncio.create_task(progress())
        try:
            results, wall = await replay.replay(units, starts, workload, measured_send)
        finally:
            stop.set()
            await asyncio.gather(sampler, reporter)
        logger.info("Measured replay finished: %d/%d requests; errors %d; elapsed %.1fs",
                    finished, len(rows), errors, wall)
        try:
            after = await scrape()
        except Exception as error:
            metric_errors.append(str(error))
            logger.error("Final metrics scrape failed: %s", error)
            after = samples[-1]
    samples.append(after)
    summary = summarize_trial(results, wall, len(rows), hourly_price)
    queries = after.get("queries", 0) - before.get("queries", 0)
    hits = after.get("hits", 0) - before.get("hits", 0)
    preemptions = after["preemptions"] - before["preemptions"]
    if preemptions < 0 or not 0 <= hits <= queries:
        metric_errors.append("vLLM counters reset or have inconsistent deltas")
    summary["metric_errors"] = metric_errors
    summary["meets_slo"] = summary["meets_slo"] and not metric_errors
    summary.update(prefix_cache_hit_rate=hits / queries if queries else None,
                   prefix_cache_hits=hits, prefix_cache_queries=queries,
                   preemptions=preemptions,
                   kv_usage_peak_fraction=max(s["kv_usage"] for s in samples),
                   running_peak=max(s["running"] for s in samples))
    return {"summary": summary, "requests": results, "metrics": {"before": before, "after": after}}


def server_command(manifest, cache, port, kv_bytes):
    return ["vllm", "serve", manifest["model"], "--host", "127.0.0.1", "--port", str(port),
            "--revision", manifest["tokenizer_commit"], "--tokenizer-revision", manifest["tokenizer_commit"],
            "--dtype", "bfloat16", "--max-model-len", str(manifest["max_context"]),
            "--kv-cache-memory-bytes", str(kv_bytes), "--seed", "0",
            "--enable-prefix-caching" if cache else "--no-enable-prefix-caching"]


@contextmanager
def server(command, log_path, port):
    # Refuse to reuse or stop another server already listening on this port.
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", port))
    process = None
    with log_path.open("x") as log:
        try:
            logger.info("Starting vLLM; server log: %s", log_path)
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                       start_new_session=True, env={**os.environ, "VLLM_SERVER_DEV_MODE": "1"})
            began = time.monotonic()
            deadline = began + 1200
            next_progress = began + PROGRESS_INTERVAL_S
            with httpx.Client(timeout=2, trust_env=False) as http:
                while time.monotonic() < deadline:
                    if process.poll() is not None:
                        raise RuntimeError(f"vLLM exited; inspect {log_path}")
                    try:
                        if http.get(f"http://127.0.0.1:{port}/health").status_code == 200:
                            break
                    except httpx.HTTPError:
                        pass
                    if time.monotonic() >= next_progress:
                        logger.info("Waiting for vLLM readiness: %.0fs elapsed; server log: %s",
                                    time.monotonic() - began, log_path)
                        next_progress = time.monotonic() + PROGRESS_INTERVAL_S
                    time.sleep(1)
                else:
                    raise TimeoutError(f"vLLM did not become ready; inspect {log_path}")
            logger.info("vLLM ready after %.1fs", time.monotonic() - began)
            yield f"http://127.0.0.1:{port}"
        finally:
            if process is not None:
                logger.info("Stopping vLLM process %d", process.pid)
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    process.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    logger.warning("vLLM did not stop within 60s; terminating its process group")
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()


def run(args):
    manifest, units, starts = bundle.load(args.bundle, args.workload, args.rate)
    if args.out.exists():
        raise ValueError("output directory exists; use a new one")
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                         check=True, capture_output=True, text=True).stdout.strip()
    if len(gpu.splitlines()) != 1:
        raise ValueError("this benchmark expects exactly one GPU on the host")
    environment = {"vllm": version("vllm"), "httpx": version("httpx"), "gpu": gpu,
                   "benchmark_sha256": bundle.digest(Path(__file__)),
                   "replay_sha256": bundle.digest(Path(replay.__file__))}
    protocol = {"bundle_id": manifest["bundle_id"], "model": manifest["model"],
                "model_revision": manifest["tokenizer_commit"], "max_context": manifest["max_context"],
                "kv_cache_bytes": args.kv_cache_bytes, "hourly_price": args.hourly_price,
                "warmup_requests": 20, "slo_ttft_s": 2, "slo_tpot_s": 0.1,
                "environment": environment, "rates": manifest["rates"]}
    protocol_id = bundle.identity(protocol)
    args.out.mkdir(parents=True)
    (args.out / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    handlers = [logging.StreamHandler(), logging.FileHandler(args.out / "progress.log", mode="x")]
    previous_level = logger.level
    logger.setLevel(logging.INFO)
    for handler in handlers:
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    try:
        logger.info("Benchmark starting: workload=%s rate=%s %s repeat=%d; results=%s",
                    args.workload, args.rate, manifest["units"][args.workload], args.repeat, args.out)
        # Alternate order across repeats to reduce systematic order bias.
        failed = False
        order = [False, True] if args.repeat % 2 == 0 else [True, False]
        for phase, cache in enumerate(order, 1):
            label = "on" if cache else "off"
            logger.info("Phase %d/2: prefix caching %s", phase, label)
            command = server_command(manifest, cache, args.port, args.kv_cache_bytes)
            with server(command, args.out / f"server-{label}.log", args.port) as base_url:
                trial = asyncio.run(measure(base_url, manifest, units, starts, args.workload,
                                            cache, args.hourly_price))
            trial.update(protocol_id=protocol_id, protocol=protocol, cache=label,
                         workload=args.workload, rate=args.rate, rate_unit=manifest["units"][args.workload],
                         repeat=args.repeat, server_command=command)
            trial_path = args.out / f"trial-{label}.json"
            trial_path.write_text(json.dumps(trial, indent=2, allow_nan=False) + "\n")
            logger.info("Phase %d/2 saved: %s", phase, trial_path)
            failed = failed or bool(trial["summary"]["errors"] or trial["summary"]["metric_errors"])
            print(json.dumps({"cache": label, **trial["summary"]}), flush=True)
        if failed:
            raise RuntimeError("trial errors recorded; inspect saved results before using this run")
        logger.info("Benchmark finished; both trial results saved in %s", args.out)
    except Exception:
        logger.exception("Benchmark failed; inspect partial results in %s", args.out)
        raise
    finally:
        for handler in handlers:
            logger.removeHandler(handler)
            handler.close()
        logger.setLevel(previous_level)


def report(directory, repeats):
    trials = [json.loads(path.read_text()) for path in directory.rglob("trial-*.json")]
    if not trials:
        raise ValueError("no saved trials found")
    if any(bundle.identity(trial["protocol"]) != trial["protocol_id"] for trial in trials):
        raise ValueError("saved protocol identity mismatch")
    if len({trial["protocol_id"] for trial in trials}) != 1:
        raise ValueError("mixed protocols: use separate result directories for different hardware/settings/bundles")
    seen = set()
    for trial in trials:
        key = (trial["workload"], trial["cache"], trial["repeat"], trial["rate"])
        if key in seen:
            raise ValueError(f"duplicate trial: {key}")
        seen.add(key)
    output = {"protocol_id": trials[0]["protocol_id"], "workloads": {}}
    rates = set(trials[0]["protocol"]["rates"])
    for workload in ("chat", "agent"):
        groups = {}
        for cache in ("off", "on"):
            capacities = []
            missing = []
            for repeat in range(repeats):
                rows = [t for t in trials if (t["workload"], t["cache"], t["repeat"]) == (workload, cache, repeat)]
                if {t["rate"] for t in rows} != rates:
                    missing.append(repeat)
                    continue
                passing = [t for t in rows if t["summary"]["meets_slo"]]
                best = max(passing, key=lambda t: t["rate"]) if passing else None
                capacities.append({"repeat": repeat, "rate": best["rate"] if best else None,
                                   "summary": best["summary"] if best else None,
                                   "at_grid_ceiling": bool(best and best["rate"] == max(rates))})
            stats = {}
            if not missing and all(c["summary"] for c in capacities):
                for key in ("out_tokens_per_s", "usd_per_million_output_tokens", "usd_per_1000_requests"):
                    values = [c["summary"][key] for c in capacities]
                    stats[key] = {"mean": statistics.mean(values),
                                  "stddev": statistics.stdev(values) if len(values) > 1 else 0}
            groups[cache] = {"missing_repeats": missing, "capacity_by_repeat": capacities, "statistics": stats}
        off = groups["off"]["statistics"].get("usd_per_million_output_tokens")
        on = groups["on"]["statistics"].get("usd_per_million_output_tokens")
        groups["cost_saving_fraction"] = 1 - on["mean"] / off["mean"] if off and on else None
        output["workloads"][workload] = groups
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    trial = sub.add_parser("run", help="run one cache-off/on pair on the GPU host")
    trial.add_argument("--bundle", type=Path, required=True)
    trial.add_argument("--workload", choices=["chat", "agent"], required=True)
    trial.add_argument("--rate", type=float, required=True)
    trial.add_argument("--repeat", type=int, default=0)
    trial.add_argument("--kv-cache-bytes", type=int, default=3422552064,
                       help="KV budget in bytes, fixed across configurations (default: 26112 BF16 Llama tokens)")
    trial.add_argument("--hourly-price", type=float, required=True, help="chosen GPU/VM hourly cost in USD")
    trial.add_argument("--port", type=int, default=8012)
    trial.add_argument("--out", type=Path, required=True)
    summary = sub.add_parser("report")
    summary.add_argument("directory", type=Path)
    summary.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.action == "run":
        if args.repeat < 0 or args.kv_cache_bytes <= 0 or not 1 <= args.port <= 65535 \
                or not math.isfinite(args.hourly_price) or args.hourly_price <= 0:
            parser.error("invalid repeat, KV budget, port, or hourly price")
        run(args)
    else:
        if args.repeats < 1:
            parser.error("repeats must be positive")
        print(json.dumps(report(args.directory, args.repeats), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
