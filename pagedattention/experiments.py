"""PagedAttention experiments for the OptLM project (Mikul's workstream).

  python experiments.py kv-budget   --model M
  python experiments.py paged-vs-static --model M --workload chat|agent
  python experiments.py agent-concurrency --model M
  python experiments.py block-size  --model M --workload chat|agent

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


async def trial(base_url, model, workload, data, rate, n, seed):
    """One load test at a given rate. Chat: n requests. Agent: n sessions.
    Each trial draws a different random sample, so repeated prompts from an
    earlier trial don't inflate the prefix-cache hit rate."""
    rng = random.Random(f"{seed}-{rate}")
    data = rng.sample(data, min(n, len(data)))
    cache_reset = await reset_prefix_cache(base_url)
    stop = asyncio.Event()
    before = await client.scrape(base_url)
    sampler = asyncio.create_task(client.sample_kv(base_url, stop))
    if workload == "chat":
        reqs = data[:n]
        res, wall = await client.run_open(base_url, model, reqs, client.poisson_arrivals(len(reqs), rate, seed))
    else:
        sess = data[:n]
        res, wall = await client.run_closed(base_url, model, sess, client.poisson_arrivals(len(sess), rate, seed))
    stop.set()
    series = await sampler
    after = await client.scrape(base_url)
    s = client.summarize(res, wall)
    s["rate"] = rate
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


async def capacity(base_url, model, workload, data, n, seed=0):
    """Highest rate in RATES that meets the SLO, refined by one bisection step."""
    trials, best, first_fail = [], None, None
    for r in RATES:
        t = await trial(base_url, model, workload, data, r, n, seed)
        trials.append(t)
        if t["meets_slo"]:
            best = t
        else:
            first_fail = r
            break
    if best and first_fail:
        mid = (best["rate"] + first_fail) / 2
        t = await trial(base_url, model, workload, data, mid, n, seed)
        trials.append(t)
        if t["meets_slo"]:
            best = t
    return best, trials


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
    with with_server(args, **server_kw) as srv:
        best, trials = asyncio.run(capacity(srv.base_url, args.model, args.workload, data, args.n))
        kv_tokens = srv.kv_tokens()
    price = GPU_PRICE[args.gpu]
    row = {
        "config": label, "workload": args.workload, "gpu": args.gpu, "model": args.model,
        "max_model_len": args.max_model_len, "kv_tokens": kv_tokens, "server": server_kw,
        "capacity_rate": best["rate"] if best else None,
        "out_tok_per_s_at_capacity": best["out_tok_per_s"] if best else None,
        "usd_per_M_out_tokens": client.cost_per_million(price, best["out_tok_per_s"]) if best else None,
        "usd_per_1k_requests": (price / 3600 * 1000 / best["req_per_s"]) if best and best["req_per_s"] else None,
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


def cmd_paged_vs_static(args):
    os.makedirs("results", exist_ok=True)
    kv = args.kv_tokens
    if kv is None:
        with with_server(args) as srv:
            kv = srv.kv_tokens()
    cap = static_max_seqs(kv, args.max_model_len)
    print(f"KV budget {kv} tokens -> static reservation allows {cap} concurrent requests")
    run_config(args, "paged", {})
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
    p.add_argument("cmd", choices=["kv-budget", "paged-vs-static", "block-size", "agent-concurrency"])
    p.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--gpu", default="L4", choices=list(GPU_PRICE))
    p.add_argument("--workload", default="chat", choices=["chat", "agent"])
    p.add_argument("--data-dir", default="data")
    p.add_argument("--n", type=int, default=200, help="requests (chat) or sessions (agent) per trial")
    p.add_argument("--max-model-len", type=int, default=8192)
    p.add_argument("--gpu-mem", type=float, default=0.90)
    p.add_argument("--kv-tokens", type=int, default=None, help="skip measuring; use this KV budget")
    p.add_argument("--block-sizes", type=int, nargs="+", default=[16, 32])
    p.add_argument("--concurrency", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    p.add_argument("--base-url", default=None, help="use a running server instead of launching vLLM")
    p.add_argument("--vllm-arg", action="append", default=[],
                   help="extra vllm serve flag, repeatable, e.g. --vllm-arg=--dtype --vllm-arg=half")
    args = p.parse_args()
    {"kv-budget": cmd_kv_budget, "paged-vs-static": cmd_paged_vs_static,
     "block-size": cmd_block_size, "agent-concurrency": cmd_agent_concurrency}[args.cmd](args)


if __name__ == "__main__":
    main()
