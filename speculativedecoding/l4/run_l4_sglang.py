"""CPKS 1111 (every optimization on) served by SGLang on one NVIDIA L4 24 GB: the engine comparison to the vLLM
L4 four-factor ablation (ablations/run.py, CPKS 1111). Adapted from speculativedecoding/a100/run_a100_sglang.py;
only the GPU check, hourly price ($0.71, as the L4 ablation), KV budget and memory fraction differ.

Same harness as the team runner (ablations/run.py, unchanged): bundle, passthrough gate, replay,
warm-up, SLO, rate grid and per-trial checks. Only the engine differs, and these are recorded in the protocol:
  - Server: SGLang (its own venv, default ~/sgl-venv) with radix (prefix) cache on, continuous batching on,
    up to 256 running requests, bf16, context 8,192, seed 0.
  - KV cache: fixed to the token count vLLM reserved on the L4 in the ablation (--max-total-tokens, default 26,112:
    vLLM's --kv-cache-memory-bytes 3,422,552,064), so the two engines get the same KV budget.
  - Speculation: SGLang's NGRAM drafter, 4 drafts per step in one chain (--speculative-num-draft-tokens 5, BFS breadth
    1). Unlike vLLM's prompt lookup (match 2-4 tokens in this prompt), SGLang matches against a trie built from all
    requests' tokens; that is an engine difference, not something we can switch off.
Shims, all local to this file (team code untouched):
  1. Prompts are sent as token ids, tokenized here with add_special_tokens=False. SGLang's /v1/completions has no
     add_special_tokens field, so a text prompt would get a second BOS; ids give both engines identical tokens.
  2. The harness flushes the prefix cache after warm-up via vLLM's POST /reset_prefix_cache; here that call is
     redirected to SGLang's /flush_cache and answered with vLLM's JSON (true/false).
  3. SGLang metric names are mapped onto the keys the harness expects:
       hits/queries      <- sglang:cached_tokens_total / sglang:prompt_tokens_total (tokens, as vLLM's)
       kv_usage, running <- sglang:token_usage, sglang:num_running_reqs
       preemptions       <- sglang:num_retracted_requests_total
       waiting           <- sglang:num_queue_reqs
       draft_tokens      <- spec_verify_calls_total x 4. SGLang's n-gram drafter fills every step to 4 drafts even
                            with no match, while vLLM counts only steps that found a match, so SGLang's acceptance rate
                            has a larger denominator and is not directly comparable; compare TPOT instead.
       accepted_tokens   <- generation_tokens_total - spec_verify_calls_total - num_requests_total
                            (each verify step emits accepted + 1 tokens; the first token comes from prefill)
Run from the team code root (~/optlm on the VM), in the vLLM venv (it holds the harness; SGLang runs as a subprocess):
  python run_l4_sglang.py --pilot --rates 1 --out ablations/results-sglang-l4
  python run_l4_sglang.py --repeats 0 1 2 --out ablations/results-sglang-l4
"""
import argparse
import asyncio
from contextlib import ExitStack
import json
import logging
import math
import os
from pathlib import Path
import re
import subprocess

import httpx

from ablations import run as ar
from contbatching import benchmark as cb
from prefixcaching import benchmark as pc
from traffic import bundle

CONFIG = "1111"
HOURLY_PRICE = 0.71
DRAFTS_PER_STEP = 4
# SGLang treats --max-total-tokens only as an upper bound on what its memory profile allows. On the L4 (22 GiB usable)
# 0.85 leaves room for 26,112 tokens (weights 15.0 GiB + KV 3.2 GiB) and ~3 GiB for activations and CUDA graphs.
# Override with SGL_MEM_FRACTION if the pilot shows fewer tokens or runs out of memory; it is recorded in the protocol.
MEM_FRACTION_STATIC = float(os.environ.get("SGL_MEM_FRACTION", "0.85"))
PORT_WAIT_S = 180
SGL_PYTHON = Path(os.environ.get("SGL_PYTHON", Path.home() / "sgl-venv/bin/python"))


def server_command(manifest, port, kv_tokens):
    return [str(SGL_PYTHON), "-m", "sglang.launch_server", "--model-path", manifest["model"],
            "--revision", manifest["tokenizer_commit"], "--host", "127.0.0.1", "--port", str(port),
            "--dtype", "bfloat16", "--context-length", str(manifest["max_context"]), "--random-seed", "0",
            "--mem-fraction-static", str(MEM_FRACTION_STATIC), "--max-total-tokens", str(kv_tokens),
            "--max-running-requests", "256", "--enable-metrics",
            "--speculative-algorithm", "NGRAM", "--speculative-num-draft-tokens", str(DRAFTS_PER_STEP + 1),
            "--speculative-ngram-min-bfs-breadth", "1", "--speculative-ngram-max-bfs-breadth", "1"]


def sglang_version():
    out = subprocess.run([str(SGL_PYTHON), "-c", "import sglang, torch; print(sglang.__version__, torch.__version__)"],
                         check=True, capture_output=True, text=True).stdout.split()
    return {"sglang": out[0], "sglang_torch": out[1]}


def _metric(text, name, reduce=sum):
    values = [float(v) for v in re.findall(r"^" + re.escape(name) + r"(?:\{[^\n]*\})?\s+([0-9.eE+-]+)\s*$",
                                            text, re.MULTILINE)]
    if any(not math.isfinite(v) or v < 0 for v in values):
        raise ValueError(f"invalid metric: {name}")
    return reduce(values) if values else None


def parse_metrics(text):
    m = {"kv_usage": _metric(text, "sglang:token_usage", max), "running": _metric(text, "sglang:num_running_reqs"),
         "preemptions": _metric(text, "sglang:num_retracted_requests_total"),
         "waiting": _metric(text, "sglang:num_queue_reqs"),
         "hits": _metric(text, "sglang:cached_tokens_total"), "queries": _metric(text, "sglang:prompt_tokens_total")}
    # Counters only appear after their first increment; before any request they are 0.
    for key in ("preemptions", "hits", "queries"):
        if m[key] is None:
            m[key] = 0.0
    if m["kv_usage"] is None or m["running"] is None:
        raise ValueError("required SGLang metrics missing; was --enable-metrics passed?")
    gen = _metric(text, "sglang:generation_tokens_total") or 0.0
    verify = _metric(text, "sglang:spec_verify_calls_total") or 0.0
    finished = _metric(text, "sglang:num_requests_total") or 0.0
    m["draft_tokens"] = verify * DRAFTS_PER_STEP
    m["accepted_tokens"] = max(0.0, gen - verify - finished)
    return {k: v for k, v in m.items() if v is not None}


_post = httpx.AsyncClient.post


async def _post_with_reset(self, url, *args, **kwargs):
    """Shim 2: answer the harness's vLLM cache reset with SGLang's flush."""
    if str(url).endswith("/reset_prefix_cache"):
        response = await self.get(str(url)[:-len("/reset_prefix_cache")] + "/flush_cache", timeout=30)
        return httpx.Response(200, json=response.status_code == 200, request=response.request)
    return await _post(self, url, *args, **kwargs)


def tokenize_units(units, workload, tokenizer):
    """Shim 1: replace each text prompt with its token ids (no added special tokens)."""
    def row(r):
        return {**r, "prompt": tokenizer(r["prompt"], add_special_tokens=False)["input_ids"]}
    return [row(u) for u in units] if workload == "chat" else [[row(r) for r in u] for u in units]


def wait_for_ports(*ports):
    """After SGLang stops, its listening port can stay unbindable for a while (pilot 1: the next trial failed with
    EADDRINUSE). The team's server() refuses a busy port, so wait here until both ports can be bound."""
    import socket, time
    deadline = time.monotonic() + PORT_WAIT_S
    for port in ports:
        while True:
            with socket.socket() as probe:
                try:
                    probe.bind(("127.0.0.1", port))
                    break
                except OSError:
                    if time.monotonic() > deadline:
                        raise
            time.sleep(2)


def kv_cache_tokens(server_log):
    found = re.findall(r"max_total_num_tokens=(\d+)", server_log.read_text(errors="replace"))
    return int(found[-1]) if found else None


def run(args):
    manifest = bundle.verify(args.bundle)
    if manifest["max_context"] != 8192 or any(r not in manifest["rates"] for r in args.rates):
        raise ValueError("requires 8192 context and frozen schedules for every selected rate")
    repeats = args.repeats if args.repeats is not None else ([0] if args.pilot else [0, 1, 2])
    if args.dry_run:
        for config, workload, rate, repeat in ar.jobs([CONFIG], args.workloads, args.rates, repeats):
            print(f"CPKS={config} {workload} rate={rate:g} repeat={repeat} engine=sglang gate=passthrough\n"
                  + " ".join(server_command(manifest, args.port, args.kv_tokens)))
        return
    env = {**cb.environment(), **sglang_version()}
    if not env["gpu"] or len(env["gpu"].splitlines()) != 1 or "L4" not in env["gpu"]:
        raise ValueError("requires exactly one NVIDIA L4")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(manifest["model"], revision=manifest["tokenizer_commit"])
    protocol = {"engine": "sglang", "bundle_id": manifest["bundle_id"], "model": manifest["model"],
                "model_revision": manifest["tokenizer_commit"], "max_context": 8192,
                "kv_cache_tokens": args.kv_tokens, "hourly_price": HOURLY_PRICE, "batch_size": 16,
                "max_running_requests": 256,
                "speculation": {"method": "sglang-ngram", "drafts_per_step": DRAFTS_PER_STEP, "bfs_breadth": 1,
                                "acceptance_denominator": "every verify step x 4 (SGLang pads steps with no match; "
                                                          "vLLM counts only real proposals)"},
                "mem_fraction_static": MEM_FRACTION_STATIC,
                "prompts": "token ids, add_special_tokens=False",
                "warmup_requests": 20, "slo_ttft_s": 2, "slo_tpot_s": 0.1, "pilot": args.pilot,
                "environment": env, "runner_sha256": bundle.digest(Path(__file__)),
                "team_runner_sha256": bundle.digest(Path(ar.__file__)),
                "bundle_loader_sha256": bundle.digest(Path(bundle.__file__))}
    protocol_id = bundle.identity(protocol)
    httpx.AsyncClient.post = _post_with_reset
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
        command = server_command(manifest, args.port, args.kv_tokens)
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
            units = tokenize_units(units, workload, tokenizer)
            wait_for_ports(args.port, args.gate_port)
            with ExitStack() as stack:
                # pc.server logs "vLLM" in its messages; the process it starts is SGLang (see server_command).
                upstream = stack.enter_context(pc.server(command, attempt / "server.log", args.port))
                target = stack.enter_context(cb.gate_process(upstream, args.gate_port, "passthrough", 16,
                                                             attempt / "gate.log"))
                trial = asyncio.run(ar.measure(target, manifest, units, starts, workload, True, HOURLY_PRICE,
                                               early_stop=False, metrics_parser=parse_metrics))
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
    parser.add_argument("--kv-tokens", type=int, default=26112, help="KV pool size; default = vLLM's on the L4")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--port", type=int, default=8012)
    parser.add_argument("--gate-port", type=int, default=8013)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    run(args)


if __name__ == "__main__":
    main()
