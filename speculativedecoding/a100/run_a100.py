"""CPKS 1111 (vLLM with every optimization on) on one NVIDIA A100 40 GB, for H4 (L4 vs A100 cost).

A thin wrapper around the team runner (ablations/run.py, unchanged): it reuses its trial loop pieces
(jobs, measure, check_trial, add_counter_summary, parse_metrics, save) and the same bundle, gate, replay,
SLO, warm-up, n-gram speculation and max-num-seqs. Only these differ from the L4 runs, and all of them are
recorded in the protocol:
  - GPU: requires exactly one A100 (the team runner requires an L4).
  - Price: $3.67/h (proposal: A100 40 GB on-demand) instead of $0.71/h.
  - KV cache: the A100's own memory (--gpu-memory-utilization 0.90) instead of the L4's fixed
    3,422,552,064 bytes, because H4 is about the A100's larger KV cache. The KV size vLLM actually reserved
    is read from server.log into each trial ("kv_cache_tokens").
  - Configuration: 1111 only. Same frozen rate grid 0.5-8, so a capacity of 8 is a grid ceiling.
Run from the team code root (~/optlm on the VM):
  python run_a100.py --pilot --rates 1 --out ~/sd_bench/results/a100
  python run_a100.py --repeats 0 1 2 --out ~/sd_bench/results/a100
"""
import argparse
import asyncio
from contextlib import ExitStack
import json
import logging
from pathlib import Path
import re

from ablations import run as ar
from contbatching import benchmark as cb
from prefixcaching import benchmark as pc
from traffic import bundle

CONFIG = "1111"
HOURLY_PRICE = 3.67
GPU_MEMORY_UTILIZATION = 0.90


def server_command(manifest, port):
    command = pc.server_command(manifest, True, port, 0)
    i = command.index("--kv-cache-memory-bytes")
    del command[i:i + 2]
    command += ["--gpu-memory-utilization", f"{GPU_MEMORY_UTILIZATION:.2f}",
                "--max-num-seqs", "256", "--speculative-config", json.dumps(ar.SPEC)]
    return command


def kv_cache_tokens(server_log):
    found = re.findall(r"GPU KV cache size: ([\d,]+) tokens", server_log.read_text(errors="replace"))
    return int(found[-1].replace(",", "")) if found else None


def run(args):
    manifest = bundle.verify(args.bundle)
    if manifest["max_context"] != 8192 or any(r not in manifest["rates"] for r in args.rates):
        raise ValueError("requires 8192 context and frozen schedules for every selected rate")
    repeats = args.repeats if args.repeats is not None else ([0] if args.pilot else [0, 1, 2])
    if args.dry_run:
        for config, workload, rate, repeat in ar.jobs([CONFIG], args.workloads, args.rates, repeats):
            print(f"CPKS={config} {workload} rate={rate:g} repeat={repeat} gate=passthrough batch=16\n"
                  + " ".join(server_command(manifest, args.port)))
        return
    env = cb.environment()
    if env["vllm"] != "0.31.0" or not env["gpu"] or len(env["gpu"].splitlines()) != 1 or "A100" not in env["gpu"]:
        raise ValueError("requires vLLM 0.31.0 and exactly one NVIDIA A100")
    protocol = {"bundle_id": manifest["bundle_id"], "model": manifest["model"],
                "model_revision": manifest["tokenizer_commit"], "max_context": 8192,
                "kv_cache_bytes": None, "gpu_memory_utilization": GPU_MEMORY_UTILIZATION,
                "hourly_price": HOURLY_PRICE, "batch_size": 16, "max_num_seqs_on": 256,
                "speculation": ar.SPEC, "warmup_requests": 20, "slo_ttft_s": 2, "slo_tpot_s": 0.1,
                "pilot": args.pilot, "environment": env,
                "runner_sha256": bundle.digest(Path(__file__)),
                "team_runner_sha256": bundle.digest(Path(ar.__file__)),
                "bundle_loader_sha256": bundle.digest(Path(bundle.__file__))}
    protocol_id = bundle.identity(protocol)
    root = args.out / ("pilot" if args.pilot else "full")
    for config, workload, rate, repeat in ar.jobs([CONFIG], args.workloads, args.rates, repeats):
        directory = root / config / workload / f"rate-{rate:g}" / f"repeat-{repeat}"
        completed = list(directory.glob("attempt-*/trial.json"))
        for path in completed:
            if json.loads(path.read_text())["protocol_id"] != protocol_id:
                raise ValueError(f"protocol changed; choose a new --out: {path}")
        if any(ar.check_trial(json.loads(p.read_text())) for p in completed):
            print(f"Skipping completed {directory}", flush=True)
            continue
        directory.mkdir(parents=True, exist_ok=True)
        attempt = directory / f"attempt-{len(list(directory.glob('attempt-*'))) + 1:03d}"
        attempt.mkdir()
        command = server_command(manifest, args.port)
        metadata = {"protocol": protocol, "protocol_id": protocol_id, "config": config,
                    "workload": workload, "rate": rate, "repeat": repeat,
                    "server_command": command, "rate_unit": manifest["units"][workload]}
        ar.save(attempt / "protocol.json", metadata)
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
                target = stack.enter_context(cb.gate_process(upstream, args.gate_port, "passthrough", 16,
                                                             attempt / "gate.log"))
                trial = asyncio.run(ar.measure(target, manifest, units, starts, workload, True, HOURLY_PRICE,
                                               early_stop=False, metrics_parser=ar.parse_metrics))
            trial.update(metadata)
            trial["kv_cache_tokens"] = kv_cache_tokens(attempt / "server.log")
            ar.add_counter_summary(trial, config)
            ar.save(attempt / "trial.json", trial)
            if not ar.check_trial(trial):
                raise RuntimeError(f"incomplete or invalid trial saved in {attempt}; rerun to retry")
            print(json.dumps({**trial["summary"], "kv_cache_tokens": trial["kv_cache_tokens"]}), flush=True)
        except BaseException as error:
            logging.exception("Trial failed: %s", attempt)
            ar.save(attempt / "failure.json", {"error": str(error)})
            raise
        finally:
            logging.getLogger().removeHandler(handler)
            handler.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bundle", type=Path, default=Path("traffic/data/shared-v1"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workloads", nargs="+", choices=["chat", "agent"], default=["chat", "agent"])
    parser.add_argument("--rates", type=float, nargs="+", choices=ar.RATES, default=list(ar.RATES))
    parser.add_argument("--repeats", type=int, nargs="+", choices=[0, 1, 2])
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--port", type=int, default=8012)
    parser.add_argument("--gate-port", type=int, default=8013)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    run(args)


if __name__ == "__main__":
    main()
