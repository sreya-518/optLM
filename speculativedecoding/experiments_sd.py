"""Speculative decoding experiments for OptLM (Joshita's workstream, H3).

  python experiments_sd.py session   --run sd-r2 --session s1 --config draft1b --rates 0.5 1 2 4 8 --reps 3
  python experiments_sd.py draft-fit --run sd-r2 --configs draft1b

`session` = one vLLM server, both workloads, a rate grid and repeats:
  rep 1: every rate in --rates, both workloads (locates the crossover)
  reps 2..N: only the rates that met the SLO in rep 1, per workload (error bars on cost)
Everything is logged at once, so later analysis (speedup, crossover, acceptance, goodput,
greedy-match, noise floor) needs no rerun:
  per request : ids, send / first-token / last-token timestamps, prompt + output token counts,
                output text, tokens with top-2 logprobs, TTFT, TPOT, SLO pass
  per trial   : vLLM /metrics before and after (spec-decode acceptance, preemptions, prefix hits),
                the 0.5 s KV-use / running / waiting series, goodput, offered output rate
Layout (one folder per session; never overwritten):
  results/<run>/run.json
  results/<run>/<session>-<config>/{session.json, session.log, vllm.log}
  results/<run>/<session>-<config>/rep<N>/{trials.jsonl, requests.jsonl, metrics_series.jsonl}

Reuses Mikul's client.py, server.py, experiments.py (unchanged copies in this folder).
KV: configs without a draft model use the team's fixed 26,112-token budget; draft-model configs
can't fit in it on the L4 (sd-r1 draft-fit), so by default they get all remaining memory
(--kv-mode auto). Output length is fixed per request (max_tokens + min_tokens + ignore_eos),
temperature 0. TPOT uses the server's generated-token count (one streamed chunk can hold
several tokens under speculation).
"""
import argparse, asyncio, hashlib, json, os, platform, subprocess, sys, time
from importlib import metadata

HERE = os.path.dirname(os.path.abspath(__file__))
# client.py, server.py, experiments.py sit next to this file: unchanged copies of Mikul's
# pagedattention/ modules (origin/pagedattention @ 4c24bba).
sys.path.insert(0, HERE)
import re  # noqa: E402
import httpx  # noqa: E402
import client  # noqa: E402
import experiments as pa  # noqa: E402  (Mikul's: load_workload, trial_size, frozen arrivals, prefix-cache reset)
from server import VLLMServer, parse_kv_tokens  # noqa: E402

GPU_PRICE = {"L4": 0.71, "A100-40GB": 3.67}
KV_BYTES_SHARED = 3_422_552_064  # 26,112 BF16 Llama 3.1 8B tokens; same as pagedattention r5/r6 and prefixcaching
DRAFT = "unsloth/Llama-3.2-1B-Instruct"  # ungated re-upload of meta-llama/Llama-3.2-1B-Instruct
SLO_TTFT, SLO_TPOT = 2.0, 0.100
LOGPROBS = 2  # top-k logprobs requested per output token; set to 0 by the preflight if unsupported


def _ngram(k):  # prompt lookup: proposes tokens copied from earlier in the prompt; no extra weights or KV
    return {"method": "ngram", "num_speculative_tokens": k, "prompt_lookup_min": 2, "prompt_lookup_max": 4}


def _draft(k):  # separate 1B draft model: its own weights + KV cache (the H3 memory-competition case)
    return {"model": DRAFT, "num_speculative_tokens": k}


SPEC = {"none": None, "ngram": _ngram(4), "draft1b": _draft(4),
        # fallback if the 1B draft does not fit: a small EAGLE-3 head trained for Llama 3.1 8B
        "eagle3": {"method": "eagle3", "model": "yuhuili/EAGLE3-LLaMA3.1-Instruct-8B", "num_speculative_tokens": 4}}
for _k in (3, 4, 5):
    SPEC[f"ngram-k{_k}"] = _ngram(_k)
    SPEC[f"draft1b-k{_k}"] = _draft(_k)


def has_draft_model(config):
    return bool(SPEC[config]) and "model" in SPEC[config]


# ---------- one request: timings, token counts, text, top-2 logprobs ----------

async def one_request(http, base_url, model, prompt, out_len, timeout=600):
    body = {"model": model, "prompt": prompt, "max_tokens": out_len, "min_tokens": out_len,
            "ignore_eos": True, "temperature": 0, "stream": True,
            "stream_options": {"include_usage": True}}
    if LOGPROBS:
        body["logprobs"] = LOGPROBS
    if prompt.startswith("<|begin_of_text|>"):
        body["add_special_tokens"] = False
    t0 = time.perf_counter()
    first, usage, chunks, err = None, None, 0, None
    text, tokens, top = [], [], []
    try:
        async with http.stream("POST", f"{base_url}/v1/completions", json=body, timeout=timeout) as r:
            if r.status_code != 200:
                err = f"http {r.status_code}: {(await r.aread())[:300]!r}"
            else:
                async for line in r.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    chunk = json.loads(data)
                    if chunk.get("usage"):
                        usage = chunk["usage"]
                    ch = chunk.get("choices") or []
                    if not ch:
                        continue
                    if ch[0].get("text"):
                        chunks += 1
                        text.append(ch[0]["text"])
                        if first is None:
                            first = time.perf_counter()
                    lp = ch[0].get("logprobs") or {}
                    tokens += lp.get("tokens") or []
                    top += lp.get("top_logprobs") or []
    except Exception as e:  # noqa: BLE001
        err = repr(e)
    t1 = time.perf_counter()
    n = (usage or {}).get("completion_tokens") or out_len
    return {"start": t0, "first": first, "end": t1, "ttft": (first - t0) if first else None,
            "tpot": ((t1 - first) / (n - 1)) if (first and n > 1) else None,
            "latency": t1 - t0, "out_chunks": chunks, "out_tokens": n,
            "prompt_tokens": (usage or {}).get("prompt_tokens"), "out_len": out_len, "error": err,
            "text": "".join(text), "tokens": tokens or None, "top_logprobs": top or None}


client._one_request = one_request  # client.run_open / run_closed now use this


# ---------- spec-decode counters ----------

SPEC_METRICS = {"drafts": "vllm:spec_decode_num_drafts_total",
                "draft_tokens": "vllm:spec_decode_num_draft_tokens_total",
                "accepted": "vllm:spec_decode_num_accepted_tokens_total"}


async def scrape_spec(base_url):
    try:
        async with httpx.AsyncClient() as http:
            text = (await http.get(f"{base_url}/metrics", timeout=10)).text
    except Exception:  # noqa: BLE001
        return {}
    out = {}
    for key, name in SPEC_METRICS.items():
        hits = re.findall(r"^" + re.escape(name) + r"(\{[^}]*\})?\s+([0-9.eE+-]+)$", text, re.M)
        if hits:
            out[key] = sum(float(v) for _, v in hits)
    return out


def spec_stats(before, after):
    d = {k: after.get(k, 0) - before.get(k, 0) for k in SPEC_METRICS}
    return {"spec_drafts": d["drafts"], "spec_draft_tokens": d["draft_tokens"], "spec_accepted": d["accepted"],
            "acceptance_rate": d["accepted"] / d["draft_tokens"] if d["draft_tokens"] else None,
            # tokens produced per target-model step: 1 verified token + accepted drafts
            "mean_accepted_len": 1 + d["accepted"] / d["drafts"] if d["drafts"] else None}


# ---------- server ----------

def kv_bytes_for(args, config):
    if args.kv_mode == "shared" or (args.kv_mode == "auto" and not has_draft_model(config)):
        return KV_BYTES_SHARED
    return None  # max-free: vLLM sizes the KV cache from --gpu-memory-utilization


def server_for(args, config, log_path, kv_bytes="auto"):
    class _Existing:
        def __init__(self, url):
            self.base_url = url
        def __enter__(self):
            return self
        def __exit__(self, *e):
            pass
        def kv_tokens(self):
            return None
    if args.base_url:
        return _Existing(args.base_url)
    if kv_bytes == "auto":
        kv_bytes = kv_bytes_for(args, config)
    extra = ["--seed", "0"]
    if kv_bytes:
        extra += ["--kv-cache-memory-bytes", str(kv_bytes)]
    if SPEC[config]:
        extra += ["--speculative-config", json.dumps(SPEC[config])]
    if args.fp8:
        extra += ["--quantization", "fp8"]  # fallback: apply to BOTH arms so the comparison stays fair
    extra += args.vllm_arg
    return VLLMServer(args.model, max_model_len=args.max_model_len, gpu_mem=args.gpu_mem,
                      prefix_caching=not args.no_prefix_caching, extra_args=extra, log_path=log_path)


# ---------- logging helpers ----------

class Log:
    """Print progress and also append it to the session's session.log."""
    def __init__(self, path):
        self.f = open(path, "a")
    def __call__(self, *a):
        msg = " ".join(str(x) for x in a)
        print(msg, flush=True)
        self.f.write(f"{time.strftime('%H:%M:%S')} {msg}\n")
        self.f.flush()


def append(path, row):
    with open(path, "a") as f:
        f.write(json.dumps(row) + "\n")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def gce_metadata(key):
    try:
        return httpx.get(f"http://metadata.google.internal/computeMetadata/v1/instance/{key}",
                         headers={"Metadata-Flavor": "Google"}, timeout=1).text
    except Exception:  # noqa: BLE001
        return None


def write_run_json(run_dir, args):
    path = os.path.join(run_dir, "run.json")
    if os.path.exists(path):
        return
    try:
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:  # noqa: BLE001
        gpu = None
    files = {f: sha256(os.path.join(args.data_dir, f)) for f in ("chat.jsonl", "agent.jsonl", "arrivals.json")
             if os.path.exists(os.path.join(args.data_dir, f))}
    with open(path, "w") as f:
        json.dump({"run": args.run, "created": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "host": platform.node(),
                   "zone": (gce_metadata("zone") or "").split("/")[-1] or None, "gpu": gpu,
                   "vllm": _version("vllm"), "torch": _version("torch"), "model": args.model,
                   "bundle_files_sha256": files, "bundle_id_expected": "0f0d868b26c7c5a1c5aebc73dcf68bb5ba78fbcdd3af8fb01fde3b40e82a43da",
                   "slo": {"ttft_p99_s": SLO_TTFT, "tpot_p99_s": SLO_TPOT}}, f, indent=1)


def _version(pkg):
    try:
        return metadata.version(pkg)
    except Exception:  # noqa: BLE001
        return None


def request_ids(workload, units, results):
    """Stable ids so the same request can be matched across sessions and repeats."""
    if workload == "chat":  # run_open returns results in request order
        return [{"id": u.get("source_id"), "unit": i} for i, u in enumerate(units)]
    return [{"id": f"{units[r['session']][0].get('session_id')}:{r['step']}", "unit": r["session"],
             "session_id": units[r["session"]][0].get("session_id")} for r in results]


def meets_slo(r):
    return (not r["error"] and r["ttft"] is not None and r["ttft"] <= SLO_TTFT
            and (r["tpot"] is None or r["tpot"] <= SLO_TPOT))


# ---------- one trial (same logic as Mikul's experiments.trial, plus full logging) ----------

async def trial(base_url, args, workload, data, rate, rep_dir, tags):
    cap = args.max_chat if workload == "chat" else args.max_agent
    n = min(pa.trial_size(rate, args.n_chat if workload == "chat" else args.n_agent, args.trial_seconds, len(data)), cap)
    units, starts = data[:n], pa.frozen_schedule(workload, rate)[:n]
    cache_reset = await pa.reset_prefix_cache(base_url)
    spec_before = await scrape_spec(base_url)
    stop = asyncio.Event()
    before = await client.scrape(base_url)
    sampler = asyncio.create_task(client.sample_kv(base_url, stop))
    t_wall0 = time.time()
    if workload == "chat":
        res, wall = await client.run_open(base_url, args.model, units, starts)
    else:
        res, wall = await client.run_closed(base_url, args.model, units, starts)
    stop.set()
    series = await sampler
    after = await client.scrape(base_url)
    spec_after = await scrape_spec(base_url)

    s = {**tags, "workload": workload, "rate": rate, "n_units": n, "n_requests": len(res),
         "t_wall_start": t_wall0, **client.summarize(res, wall)}
    per_unit = (sum(r["out_len"] for r in units) if workload == "chat"
                else sum(st["out_len"] for sess in units for st in sess)) / len(units)
    span = max(starts) if starts else 0
    s["realized_rate"] = (len(units) / span) if span else rate
    s["offered_out_tok_per_s"] = s["realized_rate"] * per_unit
    s["cache_reset"] = cache_reset
    s["metrics_before"], s["metrics_after"] = before, after
    s["spec_before"], s["spec_after"] = spec_before, spec_after
    s["preemptions"] = after.get("preemptions", 0) - before.get("preemptions", 0)
    q = after.get("prefix_queries", 0) - before.get("prefix_queries", 0)
    h = after.get("prefix_hits", 0) - before.get("prefix_hits", 0)
    s["prefix_hit_rate"] = (h / q) if q else None
    kv = [x[1] for x in series if x[1] is not None]
    run = [x[2] for x in series if x[2] is not None]
    wait = [x[3] for x in series if x[3] is not None]
    s["kv_usage_peak"] = max(kv) if kv else None
    s["kv_usage_mean"] = sum(kv) / len(kv) if kv else None
    s["running_peak"] = max(run) if run else None
    s["running_mean"] = sum(run) / len(run) if run else None
    s["waiting_peak"] = max(wait) if wait else None
    ok = [r for r in res if meets_slo(r)]
    s["goodput_req_per_s"] = len(ok) / wall if wall else 0
    s["goodput_out_tok_per_s"] = sum(r["out_len"] for r in ok) / wall if wall else 0
    s["frac_requests_meeting_slo"] = len(ok) / len(res) if res else None
    s.update(spec_stats(spec_before, spec_after))
    append(os.path.join(rep_dir, "trials.jsonl"), s)

    t0 = min((r["start"] for r in res), default=0)
    with open(os.path.join(rep_dir, "requests.jsonl"), "a") as f:
        for r, ids in zip(res, request_ids(workload, units, res)):
            row = {**tags, "workload": workload, "rate": rate, **ids,
                   **{k: v for k, v in r.items() if k not in ("start", "first", "end")},
                   "t_send": r["start"] - t0, "t_first": (r["first"] - t0) if r["first"] else None,
                   "t_end": r["end"] - t0, "meets_slo": meets_slo(r)}
            f.write(json.dumps(row) + "\n")
    append(os.path.join(rep_dir, "metrics_series.jsonl"),
           {**tags, "workload": workload, "rate": rate, "t0_perf": series[0][0] if series else None,
            "series": [[round(x[0] - series[0][0], 2), x[1], x[2], x[3]] for x in series]})
    return s


async def preflight(base_url, args, data_chat, log):
    """One request with logprobs; if this server can't return them, continue without (recorded)."""
    global LOGPROBS
    async with httpx.AsyncClient(timeout=600) as http:
        r = await one_request(http, base_url, args.model, data_chat[-1]["prompt"], 16)
    ok = not r["error"] and bool(r["tokens"]) and bool(r["top_logprobs"])
    if not ok:
        log(f"preflight: logprobs not returned ({r['error']}); continuing WITHOUT logprobs")
        LOGPROBS = 0
    else:
        log(f"preflight: logprobs ok ({len(r['tokens'])} tokens, top-{len(r['top_logprobs'][0])})")
    return ok


async def warmup(base_url, args, data, log):
    """A few sequential requests per workload before measuring (taken from the END of each file;
    trials replay the start), so the first trial isn't paying for warm-up."""
    if not args.warmup:
        return
    async with httpx.AsyncClient(timeout=600) as http:
        for wl in args.workloads:
            flat = data[wl] if wl == "chat" else [st for sess in data[wl] for st in sess]
            for r in flat[-args.warmup:]:
                await one_request(http, base_url, args.model, r["prompt"], min(r["out_len"], 64))
    log(f"warm-up: {args.warmup} requests per workload")


async def run_session(base_url, args, data, sess_dir, log):
    info = {"preflight_logprobs_ok": await preflight(base_url, args, data["chat"], log)}
    await warmup(base_url, args, data, log)
    passing = {}
    for rep in range(1, args.reps + 1):
        rep_dir = os.path.join(sess_dir, f"rep{rep}")
        os.makedirs(rep_dir, exist_ok=True)
        for wl in args.workloads:
            rates = args.rates if rep == 1 else passing.get(wl, [])
            if rep > 1 and not rates:
                log(f"rep {rep} {wl}: no rate passed in rep 1; skipped")
            for rate in rates:
                tags = {"run": args.run, "session": args.session, "config": args.config, "repeat": rep}
                t = await trial(base_url, args, wl, data[wl], rate, rep_dir, tags)
                log(f"rep {rep} {wl} rate {rate}: slo={t['meets_slo']} ttft_p99={t['ttft_p99']} tpot_p99={t['tpot_p99']} "
                    f"accept={t['acceptance_rate']} goodput={t['goodput_req_per_s']:.3f}/s n={t['n_requests']} "
                    f"errors={t['errors']}")
                if rep == 1 and t["meets_slo"]:
                    passing.setdefault(wl, []).append(rate)
        if rep == 1:
            log(f"rates passing in rep 1 (get reps 2..{args.reps}): {passing}")
    info["passing_rates_rep1"] = passing
    return info


def cmd_session(args):
    run_dir = os.path.join("results", args.run)
    sess_dir = os.path.join(run_dir, f"{args.session}-{args.config}")
    if os.path.exists(sess_dir):
        sys.exit(f"{sess_dir} already exists; refusing to overwrite (use a new --session or --run)")
    os.makedirs(sess_dir)
    write_run_json(run_dir, args)
    log = Log(os.path.join(sess_dir, "session.log"))
    data = {wl: pa.load_workload(wl, args.data_dir) for wl in ("chat", "agent")}
    meta = {"run": args.run, "session": args.session, "config": args.config, "spec": SPEC[args.config],
            "kv_mode": args.kv_mode, "kv_bytes": kv_bytes_for(args, args.config), "prefix_caching": not args.no_prefix_caching,
            "fp8": args.fp8, "max_model_len": args.max_model_len, "workloads": args.workloads, "rates": args.rates,
            "reps": args.reps, "trial_seconds": args.trial_seconds, "n_chat": args.n_chat, "n_agent": args.n_agent,
            "max_chat": args.max_chat, "max_agent": args.max_agent, "warmup": args.warmup, "logprobs": LOGPROBS,
            "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    with open(os.path.join(sess_dir, "session.json"), "w") as f:
        json.dump(meta, f, indent=1)
    log(f"=== session {args.session} config={args.config} spec={SPEC[args.config]} kv_bytes={meta['kv_bytes']}")
    with server_for(args, args.config, os.path.join(sess_dir, "vllm.log")) as srv:
        meta["kv_tokens"] = srv.kv_tokens()
        log(f"server up: KV cache {meta['kv_tokens']} tokens")
        meta.update(asyncio.run(run_session(srv.base_url, args, data, sess_dir, log)))
    meta["logprobs"] = LOGPROBS
    meta["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(os.path.join(sess_dir, "session.json"), "w") as f:
        json.dump(meta, f, indent=1)
    log(f"=== session {args.session} done")


# ---------- draft-fit: does the 1B draft fit beside the 8B model on the L4? ----------

def cmd_draft_fit(args):
    out_dir = os.path.join("results", args.run, "draft-fit")
    os.makedirs(out_dir, exist_ok=True)
    for cfg in args.configs:
        for label, kv_bytes in (("shared_kv_budget", KV_BYTES_SHARED), ("max_free_memory", None)):
            srv = server_for(args, cfg, os.path.join(out_dir, f"vllm_{cfg}_{label}.log"), kv_bytes=kv_bytes)
            row = {"run": args.run, "config": cfg, "spec": SPEC[cfg], "mode": label, "fp8": args.fp8,
                   "max_model_len": args.max_model_len}
            try:
                with srv:
                    row["kv_tokens"] = srv.kv_tokens()
                row["fits"] = True
            except Exception as e:  # noqa: BLE001
                row["fits"] = False
                row["error"] = repr(e)
                try:
                    with open(srv.log_path) as f:
                        log = f.read()
                    row["kv_tokens"] = parse_kv_tokens(log)
                    row["log_tail"] = log[-1500:]
                except OSError:
                    pass
            if row.get("kv_tokens"):
                row["full_length_requests_that_fit"] = row["kv_tokens"] // args.max_model_len
            append(os.path.join(out_dir, "draft-fit.jsonl"), row)
            print(json.dumps({k: v for k, v in row.items() if k != "log_tail"}), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["session", "draft-fit"])
    p.add_argument("--run", required=True, help="run name, e.g. sd-r2; results go to results/<run>/")
    p.add_argument("--session", default="s1", help="session label, e.g. s1; folder is <session>-<config>")
    p.add_argument("--config", default="none", choices=list(SPEC), help="session: speculation config")
    p.add_argument("--configs", nargs="+", default=["draft1b"], choices=list(SPEC), help="draft-fit: configs to try")
    p.add_argument("--model", default="unsloth/Llama-3.1-8B-Instruct")
    p.add_argument("--workloads", nargs="+", default=["chat", "agent"], choices=["chat", "agent"])
    p.add_argument("--rates", type=float, nargs="+", default=[0.5, 1, 2, 4, 8], help="the abstract's 5 rates")
    p.add_argument("--reps", type=int, default=3, help="rep 1 at every rate; reps 2..N only at rates passing in rep 1")
    p.add_argument("--data-dir", default=None, help="default: ./data (VM bundle) or ../traffic/data/shared-v1")
    p.add_argument("--arrivals", default=None, help="shared bundle arrivals.json (default: <data-dir>/arrivals.json)")
    p.add_argument("--trial-seconds", type=float, default=120, help="trials cover ~this many seconds of arrivals")
    p.add_argument("--n-chat", type=int, default=60, help="min requests per chat trial (sd-r1: 60)")
    p.add_argument("--n-agent", type=int, default=30, help="min sessions per agent trial (sd-r1: 30)")
    p.add_argument("--max-chat", type=int, default=480, help="cap on requests per chat trial (bounds rate 8)")
    p.add_argument("--max-agent", type=int, default=60, help="cap on sessions per agent trial (bounds rates >= 1)")
    p.add_argument("--warmup", type=int, default=20,
                   help="sequential warm-up requests per workload, excluded from results (abstract: 20; 0 = off)")
    p.add_argument("--kv-mode", default="auto", choices=["auto", "shared", "max-free"],
                   help="auto: shared 26,112-token budget, except draft-model configs get all remaining memory")
    p.add_argument("--gpu", default="L4", choices=list(GPU_PRICE))
    p.add_argument("--max-model-len", type=int, default=8192)
    p.add_argument("--gpu-mem", type=float, default=0.90)
    p.add_argument("--fp8", action="store_true", help="FP8 weights (fallback); use for every arm being compared")
    p.add_argument("--no-prefix-caching", action="store_true", help="default is the full vLLM setup (cache on)")
    p.add_argument("--base-url", default=None, help="use a running server instead of launching vLLM")
    p.add_argument("--vllm-arg", action="append", default=[], help="extra vllm serve flag, repeatable")
    args = p.parse_args()
    if args.data_dir is None:
        args.data_dir = "data" if os.path.isdir("data") else os.path.join(HERE, "..", "traffic", "data", "shared-v1")
    args.rates = sorted(args.rates)
    with open(args.arrivals or os.path.join(args.data_dir, "arrivals.json")) as f:
        pa.ARRIVALS = json.load(f)
    os.makedirs(os.path.join("results", args.run), exist_ok=True)
    {"session": cmd_session, "draft-fit": cmd_draft_fit}[args.cmd](args)


if __name__ == "__main__":
    main()
