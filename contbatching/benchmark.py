"""Continuous-batching ablation on the team's frozen bursty workload.

One `sweep` measures one configuration (workload, admission mode, batch size,
repeat) across request rates and finds its capacity: the highest rate where
p99 TTFT <= 2 s and p99 TPOT <= 100 ms. The offered workload is identical in
every mode; only the gate's admission rule changes (see gate.py).

Modes:
  continuous  requests pass through the gate unchanged; vLLM batches continuously
  static      the gate forms batches of up to B requests (request-level batching)
  direct      no gate at all; used once to show the gate itself adds no cost
  hf          the Hugging Face Transformers baseline (hf_server.py): a real static
              engine with padding, no PagedAttention and no CUDA graphs

Capacity protocol:
  * Rates: the bundle's frozen grid (0.5, 1, 2, 4, 8), ascending, stopping at the
    first failure. If the lowest grid rate fails, halve the rate down to
    --min-rate. Then --bisect midpoint steps between the last pass and the
    first fail. Off-grid arrival times are the 1.0 schedule divided by the rate,
    which is exactly the bundle's own rescaling formula.
  * Trial size: the full workload at grid rates; below the grid, the first 200
    chat requests or 40 agent sessions (about 200 requests), to bound run time.
  * Early stop: a trial ends as soon as enough requests have waited longer than
    2 s for their first token that its p99 TTFT must exceed 2 s. The pass/fail
    verdict is therefore the same as running it to completion, and overloaded
    trials stop costing GPU time. Remaining requests are recorded as not sent.
  * Uncertainty: three repeats per configuration; report.py adds bootstrap
    confidence intervals for each p99.

Each trial uses a fresh warm-up (20 sequential requests capped at 16 tokens,
excluded), resets the prefix cache when it is enabled, and records every
request. Summaries use prefixcaching.benchmark.summarize_trial, so latency,
throughput, SLO and cost definitions match the prefix-caching workstream.
"""
import argparse
from contextlib import ExitStack, contextmanager
from importlib.metadata import PackageNotFoundError, version
import asyncio
import json
import logging
import math
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import time

import httpx
from prefixcaching import benchmark as pc
from traffic import bundle, replay

logger = logging.getLogger("contbatching")
SLO_TTFT_S = 2.0
SLO_TPOT_S = 0.1
WARMUP_REQUESTS = 20
LOW_RATE_UNITS = {"chat": 200, "agent": 40}
MODES = ("continuous", "static", "direct", "hf")


class TrialAborted(Exception):
    """Raised for requests not sent (or cut off) after the SLO failure became certain."""


def guaranteed_fail_count(n, p=99):
    """Fewest requests above the TTFT target that force the trial's p99 above it.

    Uses the same linear-interpolation percentile as prefixcaching.benchmark: with
    k of n values above T, the sorted value at index floor((n-1)p/100) exceeds T,
    and so does the interpolated percentile, once k >= n - floor((n-1)p/100).
    """
    return n - math.floor((n - 1) * p / 100)


def load_schedule(directory, workload, rate, max_units=None):
    """Frozen arrivals for grid rates; the exactly rescaled 1.0 schedule otherwise."""
    manifest, units, base = bundle.load(directory, workload, 1.0)
    frozen = json.loads((directory / "arrivals.json").read_text())
    key = str(float(rate))
    if key in frozen:
        starts, derived = frozen[key][workload], False
    else:
        starts, derived = [start / rate for start in base], True
    if max_units:
        units, starts = units[:max_units], starts[:max_units]
    return manifest, units, starts, derived


def parse_metrics(text):
    output = pc.parse_metrics(text)
    waiting = re.findall(r"^vllm:num_requests_waiting(?:\{[^\n]*\})?\s+([0-9.eE+-]+)\s*$", text, re.MULTILINE)
    output["waiting"] = sum(float(value) for value in waiting) if waiting else None
    return output


async def replay_with_stop(units, starts, workload, send, stop):
    """traffic.replay.replay with one addition: once `stop` is set, waiting sessions wake
    at once instead of sleeping until their arrival time, so an early-stopped trial ends
    promptly. Scheduling, ordering and result fields are otherwise identical (see tests)."""
    if workload not in ("chat", "agent") or len(units) != len(starts):
        raise ValueError("invalid workload or arrival count")
    loop = asyncio.get_running_loop()
    origin = loop.time()

    async def wait_until(deadline):
        delay = deadline - loop.time()
        if delay > 0 and not stop.is_set():
            try:
                await asyncio.wait_for(stop.wait(), timeout=delay)
            except asyncio.TimeoutError:
                pass

    async def session(unit, start):
        await wait_until(origin + start)
        rows = [unit] if workload == "chat" else unit
        results = []
        eligible = origin + start
        for row in rows:
            began = loop.time()
            result = {"request_id": row["source_id"] if workload == "chat" else f'{row["session_id"]}:{row["step"]}',
                      "scheduled_s": eligible - origin, "started_s": began - origin,
                      "lateness_s": max(0, began - eligible), "out_len": row["out_len"]}
            try:
                result["response"] = await send(row)
                result["error"] = None
            except Exception as error:
                result["error"] = str(error)
            ended = loop.time()
            result["ended_s"] = ended - origin
            results.append(result)
            if result["error"] is not None:
                break  # Do not continue an agent whose preceding request failed.
            if workload == "agent":
                eligible = ended + row["tool_delay_s"]
                if row["tool_delay_s"]:
                    await wait_until(eligible)
        return results

    nested = await asyncio.gather(*(session(unit, start) for unit, start in zip(units, starts)))
    return [result for session_results in nested for result in session_results], loop.time() - origin


async def completion(http, base_url, model, row, on_first_token):
    """Same request as traffic.replay.completion, with first-token timing exposed."""
    body = {"model": model, "prompt": row["prompt"], "add_special_tokens": False,
            "max_tokens": row["out_len"], "min_tokens": row["out_len"], "ignore_eos": True,
            "temperature": 0, "seed": 0, "stream": True, "stream_options": {"include_usage": True}}
    loop = asyncio.get_running_loop()
    began = loop.time()
    first_token, output_tokens, done = None, None, False
    async with http.stream("POST", base_url + "/v1/completions", json=body) as response:
        response.raise_for_status()
        async for line in response.aiter_lines():
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                done = True
                break
            chunk = json.loads(data)
            if chunk.get("error"):
                raise ValueError(f"inference error: {chunk['error']}")
            if first_token is None and any(c.get("text") for c in chunk.get("choices", [])):
                first_token = loop.time() - began
                on_first_token(first_token)
            if chunk.get("usage"):
                output_tokens = chunk["usage"].get("completion_tokens")
    latency = loop.time() - began
    if not done or first_token is None:
        raise ValueError("incomplete completion stream")
    if output_tokens is None:
        raise ValueError("server must return streamed completion token usage")
    if output_tokens != row["out_len"]:
        raise ValueError(f"expected {row['out_len']} output tokens, received {output_tokens}")
    tpot = max(0.0, latency - first_token) / (row["out_len"] - 1) if row["out_len"] > 1 else None
    return {"ttft_s": first_token, "output_tokens": output_tokens, "latency_s": latency, "tpot_s": tpot}


async def run_trial(base_url, manifest, units, starts, workload, prefix_cache, hourly_price,
                    gate=True, early_stop=True, metrics_parser=parse_metrics):
    rows = units if workload == "chat" else [row for session in units for row in session]
    planned = len(rows)
    fail_at = guaranteed_fail_count(planned)
    loop = asyncio.get_running_loop()
    # Expire idle connections before vLLM's 5 s keep-alive timeout closes them (see gate.py).
    limits = httpx.Limits(max_connections=None, max_keepalive_connections=None, keepalive_expiry=1.0)
    async with httpx.AsyncClient(limits=limits, timeout=None, trust_env=False) as http:
        async def scrape():
            response = await http.get(base_url + "/metrics", timeout=10)
            response.raise_for_status()
            return metrics_parser(response.text)

        for i in range(WARMUP_REQUESTS):
            row = rows[i % planned]
            await completion(http, base_url, manifest["model"], {**row, "out_len": min(16, row["out_len"])},
                             lambda _: None)
        if prefix_cache:
            reset = await http.post(base_url + "/reset_prefix_cache", timeout=30)
            reset.raise_for_status()
            if reset.content and reset.json() is False:
                raise ValueError("server refused to reset the prefix cache")
        if gate:  # cancelled requests from an early-stopped trial may still be draining
            for attempt in range(60):
                reset = await http.post(base_url + "/gate/reset", timeout=10)
                if reset.status_code != 409:
                    break
                await asyncio.sleep(1)
            reset.raise_for_status()

        before = await scrape()
        samples, metric_errors = [], []
        stop, abort = asyncio.Event(), asyncio.Event()
        waiting_first = {}            # request key -> send time, until its first token arrives
        late = {"count": 0}           # requests whose first token took longer than the target
        state = {"aborted_at_s": None, "late_at_abort": None}
        origin = loop.time()

        async def sample():
            while not stop.is_set():
                try:
                    m = await scrape()
                    samples.append({"t_s": loop.time() - origin, "running": m["running"],
                                    "waiting": m["waiting"], "kv_usage": m["kv_usage"],
                                    "preemptions": m["preemptions"]})
                except Exception as error:
                    metric_errors.append(str(error))
                    return
                try:
                    await asyncio.wait_for(stop.wait(), timeout=0.5)
                except asyncio.TimeoutError:
                    pass

        async def watchdog():
            while not stop.is_set():
                now = loop.time()
                certain = late["count"] + sum(1 for t in waiting_first.values() if now - t > SLO_TTFT_S)
                if certain >= fail_at:
                    state.update(aborted_at_s=now - origin, late_at_abort=certain)
                    logger.info("Early stop: %d/%d requests over %.0f s TTFT; p99 must fail",
                                certain, planned, SLO_TTFT_S)
                    abort.set()
                    return
                try:
                    await asyncio.wait_for(stop.wait(), timeout=0.25)
                except asyncio.TimeoutError:
                    pass

        async def send(row):
            if abort.is_set():
                raise TrialAborted("not sent: SLO failure already certain")
            key = object()
            waiting_first[key] = loop.time()

            def first_token(ttft):
                waiting_first.pop(key, None)
                if ttft > SLO_TTFT_S:
                    late["count"] += 1

            request = asyncio.ensure_future(completion(http, base_url, manifest["model"], row, first_token))
            stopper = asyncio.ensure_future(abort.wait())
            try:
                done, _ = await asyncio.wait({request, stopper}, return_when=asyncio.FIRST_COMPLETED)
                if request in done:
                    return request.result()
                request.cancel()
                await asyncio.gather(request, return_exceptions=True)
                raise TrialAborted("cut off: SLO failure already certain")
            finally:
                stopper.cancel()
                waiting_first.pop(key, None)

        tasks = [asyncio.create_task(sample())]
        if early_stop:
            tasks.append(asyncio.create_task(watchdog()))
        try:
            results, wall = await replay_with_stop(units, starts, workload, send, abort)
        finally:
            stop.set()
            await asyncio.gather(*tasks)
        try:
            after = await scrape()
        except Exception as error:
            metric_errors.append(str(error))
            after = before
        gate_stats = (await http.get(base_url + "/gate/stats", timeout=30)).json() if gate else None

    summary = pc.summarize_trial(results, wall, planned, hourly_price)
    ok = [r for r in results if r["error"] is None]
    summary.update(
        aborted=state["aborted_at_s"] is not None, aborted_at_s=state["aborted_at_s"],
        late_requests_at_abort=state["late_at_abort"], abort_threshold=fail_at,
        not_sent_or_cut_off=sum(1 for r in results if r["error"] and "SLO failure" in r["error"])
                            + (planned - len(results)),
        ttft_p50_s=pc.percentile([r["response"]["ttft_s"] for r in ok], 50),
        tpot_p50_s=pc.percentile([r["response"]["tpot_s"] for r in ok if r["response"]["tpot_s"] is not None], 50),
        e2e_p99_s=pc.percentile([r["ended_s"] - r["scheduled_s"] for r in ok], 99),
        preemptions=after["preemptions"] - before["preemptions"],
        kv_usage_peak_fraction=max([before["kv_usage"]] + [s["kv_usage"] for s in samples]),
        running_peak=max([before["running"]] + [s["running"] for s in samples]),
        running_mean=sum(s["running"] for s in samples) / len(samples) if samples else None,
        metric_errors=metric_errors)
    summary["meets_slo"] = bool(summary["meets_slo"]) and not metric_errors and not summary["aborted"]
    if gate_stats and gate_stats["batches"]:
        sizes = [b["size"] for b in gate_stats["batches"]]
        waits = [r["dispatched_s"] - r["enqueued_s"] for r in gate_stats["requests"] if r["dispatched_s"] is not None]
        summary.update(batches=len(sizes), batch_size_mean=sum(sizes) / len(sizes),
                       gate_wait_p50_s=pc.percentile(waits, 50), gate_wait_p99_s=pc.percentile(waits, 99))
    return {"summary": summary, "requests": results, "samples": samples, "gate": gate_stats,
            "metrics": {"before": before, "after": after}}


# ------------------------------------------------------------------ processes
def port_is_free(port):
    with socket.socket() as probe:
        try:
            probe.bind(("127.0.0.1", port))
            return True
        except OSError:
            return False


def wait_for_free_port(port, timeout_s=180):
    """A server that just stopped can hold its port for a short while; wait for it."""
    deadline = time.monotonic() + timeout_s
    while not port_is_free(port):
        if time.monotonic() > deadline:
            raise RuntimeError(f"port {port} still busy after {timeout_s} s; look for a leftover server "
                               "with: pgrep -af vllm")
        logger.info("Waiting for port %d to be released by the previous server", port)
        time.sleep(5)


@contextmanager
def hf_process(bundle_dir, batch_size, port, log_path):
    """Start the Hugging Face baseline server and stop it afterwards."""
    wait_for_free_port(port)
    command = [sys.executable, "-m", "contbatching.hf_server", "--bundle", str(bundle_dir),
               "--batch-size", str(batch_size), "--port", str(port)]
    with log_path.open("x") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            url = f"http://127.0.0.1:{port}"
            with httpx.Client(timeout=2, trust_env=False) as http:
                for _ in range(600):  # loading 15 GB of weights can take a few minutes
                    if process.poll() is not None:
                        raise RuntimeError(f"Hugging Face server exited; inspect {log_path}")
                    try:
                        if http.get(url + "/health").status_code == 200:
                            break
                    except httpx.HTTPError:
                        pass
                    time.sleep(1)
                else:
                    raise TimeoutError(f"Hugging Face server did not start; inspect {log_path}")
            logger.info("Hugging Face baseline ready: static batch size %s at %s", batch_size, url)
            yield url
        finally:
            try:
                os.killpg(process.pid, signal.SIGTERM)
                process.wait(timeout=60)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                os.killpg(process.pid, signal.SIGKILL)


@contextmanager
def gate_process(upstream, port, policy, batch_size, log_path):
    wait_for_free_port(port)
    command = [sys.executable, "-m", "contbatching.gate", "--upstream", upstream, "--port", str(port),
               "--policy", policy, "--batch-size", str(batch_size)]
    with log_path.open("x") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            url = f"http://127.0.0.1:{port}"
            with httpx.Client(timeout=2, trust_env=False) as http:
                for _ in range(120):
                    if process.poll() is not None:
                        raise RuntimeError(f"gate exited; inspect {log_path}")
                    try:
                        if http.get(url + "/gate/stats").status_code == 200:
                            break
                    except httpx.HTTPError:
                        pass
                    time.sleep(0.5)
                else:
                    raise TimeoutError(f"gate did not start; inspect {log_path}")
            logger.info("Gate ready: policy=%s batch_size=%s at %s", policy, batch_size, url)
            yield url
        finally:
            try:
                os.killpg(process.pid, signal.SIGTERM)
                process.wait(timeout=30)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                os.killpg(process.pid, signal.SIGKILL)


def environment():
    def package(name):
        try:
            return version(name)
        except PackageNotFoundError:
            return None
    try:
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                             check=True, capture_output=True, text=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        gpu = None
    here = Path(__file__).parent
    return {"vllm": package("vllm"), "httpx": package("httpx"), "transformers": package("transformers"),
            "torch": package("torch"), "python": sys.version.split()[0], "gpu": gpu,
            "benchmark_sha256": bundle.digest(Path(__file__)), "gate_sha256": bundle.digest(here / "gate.py"),
            "hf_server_sha256": bundle.digest(here / "hf_server.py"),
            "replay_sha256": bundle.digest(Path(replay.__file__)),
            "prefixcaching_benchmark_sha256": bundle.digest(Path(pc.__file__))}


# ---------------------------------------------------------------------- sweep
def sweep(args):
    manifest = bundle.verify(args.bundle)
    grid = sorted(args.rates or manifest["rates"])
    label = {"static": f"static-b{args.batch_size}", "hf": f"hf-b{args.batch_size}"}.get(args.mode, args.mode)
    out = args.out / args.workload / label / f"repeat{args.repeat}"
    if out.exists():
        raise ValueError(f"{out} exists; use a new --out directory or remove the old sweep first")
    out.mkdir(parents=True)
    protocol = {"bundle_id": manifest["bundle_id"], "model": manifest["model"],
                "model_revision": manifest["tokenizer_commit"], "max_context": manifest["max_context"],
                "kv_cache_bytes": args.kv_cache_bytes, "prefix_cache": args.prefix_cache == "on",
                "hourly_price": args.hourly_price, "slo_ttft_s": SLO_TTFT_S, "slo_tpot_s": SLO_TPOT_S,
                "warmup_requests": WARMUP_REQUESTS, "rate_grid": grid, "min_rate": args.min_rate,
                "bisect_steps": args.bisect, "low_rate_units": LOW_RATE_UNITS[args.workload],
                "max_units": args.max_units, "early_stop": not args.no_early_stop,
                "server": "external " + args.base_url if args.base_url else
                          "hf_server.py (Transformers)" if args.mode == "hf" else "vllm (prefixcaching.server_command)",
                "environment": environment()}
    config = {"workload": args.workload, "mode": args.mode, "label": label,
              "batch_size": args.batch_size if args.mode in ("static", "hf") else None, "repeat": args.repeat}
    (out / "protocol.json").write_text(json.dumps({"protocol": protocol, "config": config}, indent=2) + "\n")
    handlers = [logging.StreamHandler(), logging.FileHandler(out / "progress.log", mode="x")]
    formatter = logging.Formatter("%(asctime)s %(message)s", datefmt="%H:%M:%S")
    for handler in handlers:
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    prefix_cache = args.prefix_cache == "on"
    trials = []
    try:
        with ExitStack() as stack:
            if args.base_url:
                upstream = args.base_url.rstrip("/")
            elif args.mode == "hf":
                upstream = stack.enter_context(hf_process(args.bundle, args.batch_size, args.hf_port,
                                                          out / "hf_server.log"))
            else:
                command = pc.server_command(manifest, prefix_cache, args.vllm_port, args.kv_cache_bytes)
                protocol["server_command"] = command
                wait_for_free_port(args.vllm_port)
                upstream = stack.enter_context(pc.server(command, out / "server.log", args.vllm_port))
            if args.mode in ("direct", "hf"):
                target = upstream
            else:
                policy = "static" if args.mode == "static" else "passthrough"
                target = stack.enter_context(gate_process(upstream, args.gate_port, policy, args.batch_size,
                                                          out / "gate.log"))

            def trial_at(rate):
                below_grid = rate < grid[0] - 1e-12
                max_units = args.max_units or (LOW_RATE_UNITS[args.workload] if below_grid else None)
                _, units, starts, derived = load_schedule(args.bundle, args.workload, rate, max_units)
                logger.info("Trial %s %s rate=%g (%s units%s)", args.workload, label, rate, len(units),
                            ", rescaled schedule" if derived else "")
                trial = asyncio.run(run_trial(target, manifest, units, starts, args.workload, prefix_cache,
                                              args.hourly_price, gate=args.mode not in ("direct", "hf"),
                                              early_stop=not args.no_early_stop))
                trial.update(config=config, rate=rate, rate_unit=manifest["units"][args.workload],
                             derived_schedule=derived, units=len(units))
                (out / f"rate-{rate:g}.json").write_text(json.dumps(trial, allow_nan=False) + "\n")
                s = trial["summary"]
                logger.info("  -> %s | p99 TTFT %s | p99 TPOT %s | %.1f tok/s | $/M tok %s%s",
                            "PASS" if s["meets_slo"] else "FAIL",
                            f"{s['ttft_p99_s']:.2f}s" if s["ttft_p99_s"] is not None else "n/a (none finished)",
                            f"{s['tpot_p99_s'] * 1000:.0f} ms" if s["tpot_p99_s"] else "n/a",
                            s["out_tokens_per_s"], f"{s['usd_per_million_output_tokens']:.3f}"
                            if s["usd_per_million_output_tokens"] else "n/a",
                            " (early stop)" if s["aborted"] else "")
                trials.append({"rate": rate, "meets_slo": s["meets_slo"], "units": len(units)})
                return s["meets_slo"]

            last_pass = first_fail = None
            for rate in grid:
                if trial_at(rate):
                    last_pass = rate
                else:
                    first_fail = rate
                    break
            if last_pass is None:
                rate = grid[0] / 2
                while rate >= args.min_rate - 1e-12:
                    if trial_at(rate):
                        last_pass = rate
                        break
                    first_fail, rate = rate, rate / 2
            for _ in range(args.bisect):
                if last_pass is None or first_fail is None:
                    break
                mid = round((last_pass + first_fail) / 2, 6)
                if trial_at(mid):
                    last_pass = mid
                else:
                    first_fail = mid
        result = {"config": config, "capacity": last_pass, "first_fail": first_fail,
                  "at_grid_ceiling": last_pass == grid[-1] and first_fail is None,
                  "below_min_rate": last_pass is None, "trials": trials}
        (out / "sweep.json").write_text(json.dumps(result, indent=2) + "\n")
        (out / "protocol.json").write_text(json.dumps({"protocol": protocol, "config": config}, indent=2) + "\n")
        logger.info("Sweep done: capacity=%s, first fail=%s; results in %s", last_pass, first_fail, out)
        return result
    except Exception:
        logger.exception("Sweep failed; partial results kept in %s", out)
        raise
    finally:
        for handler in handlers:
            logger.removeHandler(handler)
            handler.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bundle", type=Path, default=Path("traffic/data/shared-v1"))
    parser.add_argument("--workload", choices=["chat", "agent"], required=True)
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--batch-size", type=int, default=16, help="static batch size B")
    parser.add_argument("--repeat", type=int, default=0)
    parser.add_argument("--prefix-cache", choices=["on", "off"], required=True,
                        help="vLLM prefix caching; keep the same value for every configuration")
    parser.add_argument("--hourly-price", type=float, required=True, help="USD per GPU hour (team: 0.71)")
    parser.add_argument("--kv-cache-bytes", type=int, default=3422552064,
                        help="fixed KV budget (default 26,112 Llama BF16 tokens, the team's value)")
    parser.add_argument("--rates", type=float, nargs="+", help="override the bundle's rate grid")
    parser.add_argument("--min-rate", type=float, default=0.0625, help="lowest rate tried below the grid")
    parser.add_argument("--bisect", type=int, default=2, help="midpoint steps after the first failure")
    parser.add_argument("--max-units", type=int, help="use only the first N requests/sessions (pilots)")
    parser.add_argument("--no-early-stop", action="store_true", help="always replay the full trial")
    parser.add_argument("--base-url", help="use an already running server (mock, Hugging Face baseline)")
    parser.add_argument("--vllm-port", type=int, default=8012)
    parser.add_argument("--gate-port", type=int, default=8013)
    parser.add_argument("--hf-port", type=int, default=8020)
    parser.add_argument("--out", type=Path, default=Path("contbatching/results"))
    args = parser.parse_args()
    if args.repeat < 0 or args.batch_size < 1 or args.hourly_price <= 0 or args.kv_cache_bytes <= 0 \
            or args.min_rate <= 0 or args.bisect < 0 or (args.max_units is not None and args.max_units < 1):
        parser.error("invalid numeric argument")
    if args.mode == "hf" and args.prefix_cache == "on":
        parser.error("the Hugging Face baseline has no prefix cache; use --prefix-cache off")
    sweep(args)


if __name__ == "__main__":
    main()
