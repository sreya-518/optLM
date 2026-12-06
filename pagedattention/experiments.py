"""PagedAttention experiments for the OptLM project (Mikul's workstream).

  python experiments.py kv-budget   --model M
  python experiments.py paged-vs-static --model M --workload chat|agent
  python experiments.py agent-concurrency --model M
  python experiments.py block-size  --model M --workload chat|agent
  python experiments.py trace-stats --model M          (no GPU: prompt/prefix statistics of the bundle)

Every run appends one JSON line per configuration to results/<experiment>.jsonl.
Use --base-url to test against an already running server (e.g. mock_server.py);
the script then skips launching vLLM.
"""
import argparse, asyncio, json, os, random, time
import client
from server import VLLMServer, kv_bytes_per_token, static_max_seqs

GPU_PRICE = {"L4": 0.71, "A100-40GB": 3.67, "T4": 0.35}
RATES = [0.5, 1, 2, 4, 8]


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def load_workload(name, data_dir):
    rows = load_jsonl(os.path.join(data_dir, f"{name}.jsonl"))
    if name == "chat":
        return rows
    sessions = {}
    for r in rows:
        sessions.setdefault(r["session_id"], []).append(r)
    return [sorted(s, key=lambda x: x["step"]) for s in sessions.values()]


def save(exp, row):
    os.makedirs("results", exist_ok=True)
    row["ts"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(f"results/{exp}.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")
    print(json.dumps(row, indent=1))


async def reset_prefix_cache(base_url):
    """vLLM exposes POST /reset_prefix_cache (dev mode: VLLM_SERVER_DEV_MODE=1).
    If it is not available, fresh prompt samples per trial still limit reuse."""
    try:
        async with client.httpx.AsyncClient() as http:
            r = await http.post(f"{base_url}/reset_prefix_cache", timeout=10)
            return r.status_code == 200
    except Exception:  # noqa: BLE001
        return False


def trial_size(rate, n, trial_seconds, available):
    """Requests (or sessions) for one trial. With trial_seconds set, arrivals span
    about that long at every rate, so fast rates get a real steady-state window
    instead of a burst that is mostly ramp-up and drain."""
    if trial_seconds:
        n = max(n, int(rate * trial_seconds))
    return min(n, available)


ARRIVALS = None  # frozen schedules from the shared bundle (arrivals.json), set by --arrivals


def frozen_schedule(workload, rate):
    """Arrival times for this rate from the shared bundle. The bundle's schedules are
    one BurstGPT window rescaled per rate, so rates without their own entry (the
    bisection step) are rescaled from the 1.0 schedule the same way."""
    key = str(float(rate))
    if key in ARRIVALS:
        return ARRIVALS[key][workload]
    return [t / rate for t in ARRIVALS["1.0"][workload]]


def window(workload, data, rate, n, offset):
    """n units starting at position `offset` of the bundle (wrapping around), with their
    arrival times taken from the same stretch of the frozen schedule, shifted to start at 0.
    Repeat k uses offset k*n, so repeats see different traffic instead of the same window."""
    sched = frozen_schedule(workload, rate)
    L = min(len(sched), len(data))
    idx = [(offset + i) % L for i in range(min(n, L))]
    starts, t = [], 0.0
    for i, j in enumerate(idx):
        if i:
            t += (sched[j] - sched[j - 1]) if j > 0 else (sched[1] - sched[0])
        starts.append(t)
    return [data[j] for j in idx], starts


async def trial(base_url, model, workload, data, rate, n, seed, offset=0, deadline_extra=None,
                keep_raw=False):
    """One load test at a given rate. Chat: n requests. Agent: n sessions.
    With --arrivals, replays the first n units of the shared bundle in file order on
    its frozen bursty schedule (same inputs as the rest of the team). Otherwise each
    trial draws a fresh random sample with Poisson arrivals."""
    if ARRIVALS is not None:
        units, starts = window(workload, data, rate, n, offset)
    else:
        rng = random.Random(f"{seed}-{rate}")
        units = rng.sample(data, min(n, len(data)))
        starts = client.poisson_arrivals(len(units), rate, seed)
    data = units
    await client.wait_idle(base_url)
    cache_reset = await reset_prefix_cache(base_url)
    deadline = (max(starts) + deadline_extra) if (deadline_extra is not None and starts) else None
    stop = asyncio.Event()
    before = await client.scrape(base_url)
    sampler = asyncio.create_task(client.sample_kv(base_url, stop))
    if workload == "chat":
        res, wall = await client.run_open(base_url, model, units, starts, deadline=deadline)
    else:
        res, wall = await client.run_closed(base_url, model, units, starts, deadline=deadline)
    stop.set()
    series = await sampler
    after = await client.scrape(base_url)
    s = client.summarize(res, wall, keep_raw=keep_raw)
    s["rate"] = rate
    s["offset"] = offset
    # Output tokens per second the server was offered. When the trial meets the SLO
    # the server kept up, so this is the sustained throughput used for $/M tokens.
    # (out_tok_per_s above divides by wall time, which includes ramp-up and drain.)
    if workload == "chat":
        per_unit = sum(r["out_len"] for r in units) / len(units)
    else:
        per_unit = sum(st["out_len"] for sess in units for st in sess) / len(units)
    # Realized arrival rate of the replayed window (bursty schedules don't hit the
    # nominal rate exactly over a short prefix).
    span = max(starts) if starts else 0
    s["realized_rate"] = (len(units) / span) if span else rate
    s["offered_out_tok_per_s"] = s["realized_rate"] * per_unit
    s["cache_reset"] = cache_reset
    s["preemptions"] = after.get("preemptions", 0) - before.get("preemptions", 0)
    q = after.get("prefix_queries", 0) - before.get("prefix_queries", 0)
    h = after.get("prefix_hits", 0) - before.get("prefix_hits", 0)
    s["prefix_hit_rate"] = (h / q) if q else None
    kv = [x[1] for x in series if x[1] is not None]
    run = [x[2] for x in series if x[2] is not None]
    s["kv_usage_peak"] = max(kv) if kv else None
    s["running_peak"] = max(run) if run else None
    return s


async def capacity(base_url, model, workload, data, n, seed=0, trial_seconds=0):
    """Highest rate in RATES that meets the SLO, refined by one bisection step."""
    trials, best, first_fail = [], None, None
    size = lambda r: trial_size(r, n, trial_seconds, len(data))
    for r in RATES:
        t = await trial(base_url, model, workload, data, r, size(r), seed)
        trials.append(t)
        if t["meets_slo"]:
            best = t
        else:
            first_fail = r
            break
    if best and first_fail:
        mid = (best["rate"] + first_fail) / 2
        t = await trial(base_url, model, workload, data, mid, size(mid), seed)
        trials.append(t)
        if t["meets_slo"]:
            best = t
    return best, trials


async def grid_capacity(base_url, model, workload, data, n, repeats, trial_seconds, stop_after_fails,
                        deadline_extra):
    """Every rate in RATES (ascending), `repeats` trials each on different windows of the
    bundle. The decision at each rate uses the pooled samples of all its repeats (p99 over
    ~repeats x n requests, with a bootstrap CI). Stops after `stop_after_fails` consecutive
    failing rates, since latency only gets worse at higher load.
    Capacity = highest rate whose pooled p99s meet the SLO."""
    per_rate, best, fails = [], None, 0
    for r in RATES:
        size = trial_size(r, n, trial_seconds, len(data))
        ts = []
        for k in range(repeats):
            t = await trial(base_url, model, workload, data, r, size, seed=k, offset=k * size,
                            deadline_extra=deadline_extra, keep_raw=True)
            t["repeat"] = k
            print(f"rate {r} repeat {k}: n={t['n']} ok={t['meets_slo']} ttft_p99={t['ttft_p99']} "
                  f"tpot_p99={t['tpot_p99']} cut={t['cut_at_deadline']}", flush=True)
            ts.append(t)
        pooled = client.pool(ts)
        pooled["rate"] = r
        per_rate.append({"rate": r, "pooled": pooled, "trials": ts})
        if pooled["meets_slo"]:
            best, fails = pooled, 0
        else:
            fails += 1
            if fails >= stop_after_fails:
                break
    return best, per_rate


def with_server(args, **server_kw):
    """Context manager: real vLLM unless --base-url points at a running server."""
    class _Existing:
        def __init__(self, url):
            self.base_url = url
        def __enter__(self):
            return self
        def __exit__(self, *e):
            pass
        def kv_tokens(self):
            return args.kv_tokens
    if args.base_url:
        return _Existing(args.base_url)
    return VLLMServer(args.model, max_model_len=args.max_model_len, gpu_mem=args.gpu_mem,
                      log_path=f"results/vllm_{int(time.time())}.log",
                      extra_args=args.vllm_arg, **server_kw)


def run_config(args, label, server_kw):
    data = load_workload(args.workload, args.data_dir)
    if args.prefix_caching:
        server_kw = {**server_kw, "prefix_caching": True}
    with with_server(args, **server_kw) as srv:
        if args.repeats:
            best, trials = asyncio.run(grid_capacity(
                srv.base_url, args.model, args.workload, data, args.n, args.repeats,
                args.trial_seconds, args.stop_after_fails, args.deadline_extra))
        else:
            best, trials = asyncio.run(capacity(srv.base_url, args.model, args.workload, data, args.n,
                                                trial_seconds=args.trial_seconds))
        kv_tokens = srv.kv_tokens()
    price = GPU_PRICE[args.gpu]
    row = {
        "config": label, "workload": args.workload, "gpu": args.gpu, "model": args.model,
        "max_model_len": args.max_model_len, "kv_tokens": kv_tokens, "server": server_kw,
        "repeats": args.repeats, "rates": RATES, "trial_seconds": args.trial_seconds, "n_min": args.n,
        "capacity_rate": best["rate"] if best else None,
        # Highest passing rate whose bootstrap CI upper bounds are also inside the SLO.
        "capacity_rate_conservative": max([pr["rate"] for pr in trials if isinstance(pr, dict)
                                           and pr.get("pooled", {}).get("meets_slo_ci_upper")],
                                          default=None) if args.repeats else None,
        "out_tok_per_s_at_capacity": best["offered_out_tok_per_s"] if best else None,
        "usd_per_M_out_tokens": client.cost_per_million(price, best["offered_out_tok_per_s"]) if best else None,
        "usd_per_1k_requests": (price / 3600 * 1000 / best.get("realized_rate", best["rate"])) if best else None,
        "usd_per_M_out_tokens_wall": client.cost_per_million(price, best["out_tok_per_s"]) if best else None,
        "trials": trials,
    }
    save(args.cmd, row)
    return row


def cmd_kv_budget(args):
    os.makedirs("results", exist_ok=True)
    per_tok = kv_bytes_per_token(None if args.model == "mock" else args.model)
    with with_server(args) as srv:
        kv = srv.kv_tokens()
    save("kv-budget", {
        "model": args.model, "gpu": args.gpu, "max_model_len": args.max_model_len,
        "kv_tokens_measured": kv,
        "kv_gib_measured": kv * per_tok / 2**30 if kv else None,
        "kv_bytes_per_token": per_tok,
        "static_max_seqs": static_max_seqs(kv, args.max_model_len) if kv else None,
    })


def cmd_trace_stats(args):
    """Is the agent replay interpretable? Token-level statistics of the shared bundle with the
    serving model's tokenizer: prompt and output lengths, how much of each agent step is a
    prefix of the previous step (sequential reuse), how much of each first step is shared with
    other sessions (system-prompt reuse), and the resulting upper bound on the prefix-cache hit
    rate (block-granular, infinite cache), to compare with the measured hit rate."""
    if args.model == "mock":  # testing without transformers: bytes stand in for tokens
        enc = lambda p: list(p.encode())
    else:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.model)
        enc = lambda p: tok(p, add_special_tokens=not p.startswith("<|begin_of_text|>"))["input_ids"]
    q = lambda xs: {k: client.pct(xs, p) for k, p in
                    (("p10", 10), ("p50", 50), ("p90", 90), ("p99", 99))} | {"max": max(xs), "mean": sum(xs) / len(xs)}

    def lcp(a, b):
        n = min(len(a), len(b))
        i = 0
        while i < n and a[i] == b[i]:
            i += 1
        return i

    blk = 16
    out = {"model": args.model, "block_size": blk}
    chat = load_workload("chat", args.data_dir)
    ct = [enc(r["prompt"]) for r in chat]
    out["chat"] = {"requests": len(chat), "prompt_tokens": q([len(t) for t in ct]),
                   "out_tokens": q([r["out_len"] for r in chat])}
    sessions = load_workload("agent", args.data_dir)
    toks = [[enc(st["prompt"]) for st in sess] for sess in sessions]
    firsts = [s[0] for s in toks]
    prev_share, extends, cross_first, total, reusable = [], 0, [], 0, 0
    for si, s in enumerate(toks):
        # step 0: longest prefix shared with any other session's first step (system prompt etc.)
        c = max((lcp(s[0], f) for fi, f in enumerate(firsts) if fi != si), default=0)
        cross_first.append(c)
        total += len(s[0])
        reusable += (c // blk) * blk
        for k in range(1, len(s)):
            l = lcp(s[k], s[k - 1])
            prev_share.append(l / len(s[k]))
            extends += int(l == len(s[k - 1]))
            best = max(l, c if lcp(s[k], s[0]) >= c else 0)
            total += len(s[k])
            reusable += (best // blk) * blk
    later = sum(len(s) - 1 for s in toks)
    out["agent"] = {
        "sessions": len(sessions), "steps": sum(len(s) for s in toks),
        "steps_per_session": q([len(s) for s in toks]),
        "prompt_tokens": q([len(t) for s in toks for t in s]),
        "out_tokens": q([st["out_len"] for sess in sessions for st in sess]),
        "tool_delay_s": q([st.get("tool_delay_s") or 0 for sess in sessions for st in sess]),
        "first_step_shared_prefix_tokens": q(cross_first),
        "later_step_fraction_shared_with_previous_step": q(prev_share) if prev_share else None,
        "later_steps_that_extend_previous_prompt": (extends / later) if later else None,
        "prefix_hit_rate_upper_bound": reusable / total if total else None,
    }
    save("trace-stats", out)


def cmd_paged_vs_static(args):
    os.makedirs("results", exist_ok=True)
    kv = args.kv_tokens
    if kv is None:
        with with_server(args) as srv:
            kv = srv.kv_tokens()
    cap = static_max_seqs(kv, args.max_model_len)
    print(f"KV budget {kv} tokens -> static reservation allows {cap} concurrent requests", flush=True)
    if "paged" in args.configs:
        run_config(args, "paged", {})
    if "static-emulated" in args.configs:
        run_config(args, "static-emulated", {"max_num_seqs": cap})


def cmd_block_size(args):
    os.makedirs("results", exist_ok=True)
    for bs in args.block_sizes:
        try:
            run_config(args, f"paged-bs{bs}", {"block_size": bs})
        except Exception as e:  # unsupported block size for the attention backend
            save(args.cmd, {"config": f"paged-bs{bs}", "error": repr(e)})


def cmd_agent_concurrency(args):
    """Closed-loop agent sessions at fixed concurrency, prefix caching on.
    Finds where the prefix-cache hit rate collapses (H2)."""
    os.makedirs("results", exist_ok=True)
    data = load_workload("agent", args.data_dir)
    with with_server(args, prefix_caching=True) as srv:
        for c in args.concurrency:
            asyncio.run(reset_prefix_cache(srv.base_url))
            before = asyncio.run(client.scrape(srv.base_url))
            res, wall = asyncio.run(client.run_closed(srv.base_url, args.model, data[: args.n],
                                                      max_concurrent=c))
            after = asyncio.run(client.scrape(srv.base_url))
            s = client.summarize(res, wall)
            q = after.get("prefix_queries", 0) - before.get("prefix_queries", 0)
            h = after.get("prefix_hits", 0) - before.get("prefix_hits", 0)
            save("agent-concurrency", {
                "concurrency": c, "gpu": args.gpu, "model": args.model,
                "prefix_hit_rate": (h / q) if q else None,
                "preemptions": after.get("preemptions", 0) - before.get("preemptions", 0),
                **s,
            })


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["kv-budget", "paged-vs-static", "block-size", "agent-concurrency",
                                   "trace-stats"])
    p.add_argument("--model", default="unsloth/Llama-3.1-8B-Instruct",
                   help="ungated re-upload of meta-llama/Llama-3.1-8B-Instruct (same weights and tokenizer)")
    p.add_argument("--arrivals", default=None,
                   help="frozen arrival schedules (shared bundle arrivals.json); replays them instead of Poisson")
    p.add_argument("--gpu", default="L4", choices=list(GPU_PRICE))
    p.add_argument("--workload", default="chat", choices=["chat", "agent"])
    p.add_argument("--data-dir", default="data")
    p.add_argument("--n", type=int, default=200, help="requests (chat) or sessions (agent) per trial; "
                   "the minimum per trial when --trial-seconds is set")
    p.add_argument("--trial-seconds", type=float, default=0,
                   help="size each trial so arrivals span about this many seconds")
    p.add_argument("--max-model-len", type=int, default=8192)
    p.add_argument("--gpu-mem", type=float, default=0.90)
    p.add_argument("--kv-tokens", type=int, default=None, help="skip measuring; use this KV budget")
    p.add_argument("--rates", type=float, nargs="+", default=None,
                   help="offered rates to search, ascending (default 0.5 1 2 4 8)")
    p.add_argument("--configs", nargs="+", default=["paged", "static-emulated"],
                   choices=["paged", "static-emulated"], help="paged-vs-static: which configs to run")
    p.add_argument("--repeats", type=int, default=0,
                   help="grid mode: run every rate this many times on different windows of the bundle "
                        "and decide on the pooled samples (0 = old search: stop at first fail, bisect)")
    p.add_argument("--stop-after-fails", type=int, default=2,
                   help="grid mode: stop after this many consecutive failing rates")
    p.add_argument("--deadline-extra", type=float, default=120,
                   help="cut a trial off this many seconds after its last arrival; unfinished requests "
                        "count as errors (overload handling)")
    p.add_argument("--prefix-caching", action="store_true",
                   help="paged-vs-static / block-size: enable prefix caching for every config")
    p.add_argument("--block-sizes", type=int, nargs="+", default=[16, 32])
    p.add_argument("--concurrency", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    p.add_argument("--base-url", default=None, help="use a running server instead of launching vLLM")
    p.add_argument("--vllm-arg", action="append", default=[],
                   help="extra vllm serve flag, repeatable, e.g. --vllm-arg=--dtype --vllm-arg=half")
    args = p.parse_args()
    global RATES
    if args.rates:
        RATES = sorted(args.rates)
    if args.arrivals:
        global ARRIVALS
        with open(args.arrivals) as f:
            ARRIVALS = json.load(f)
    {"kv-budget": cmd_kv_budget, "paged-vs-static": cmd_paged_vs_static,
     "block-size": cmd_block_size, "agent-concurrency": cmd_agent_concurrency,
     "trace-stats": cmd_trace_stats}[args.cmd](args)


if __name__ == "__main__":
    main()
