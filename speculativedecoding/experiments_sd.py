"""Speculative decoding experiments for OptLM (Joshita's workstream, H3).

  python experiments_sd.py sweep        --workload chat|agent --configs none ngram [--repeats 3]
  python experiments_sd.py greedy-match --configs ngram
  python experiments_sd.py draft-fit    --configs draft1b

Reuses Mikul's client.py, server.py and experiments.py (unchanged copies in this folder).
Two differences that speculation needs, applied here only:
  * TPOT divides by the generated token count (from the server's usage report),
    not by streamed chunks: with speculation one chunk can carry several tokens,
    so chunk counting would make spec-on look slower than it is.
  * Every trial also records vLLM's spec-decode counters (draft acceptance rate,
    mean accepted length per step).
Every config runs with the same fixed KV budget as the team (--kv-cache-memory-bytes,
26,112 Llama tokens), the shared-v1 traffic on its frozen arrivals, and the same SLO.
Output length is fixed per request (max_tokens + min_tokens + ignore_eos) and
temperature is 0, so speed differences come only from the technique.

Results: one JSON line per (config, workload, repeat) in results/<cmd>.jsonl.
Local test without a GPU: run Mikul's pagedattention/mock_server.py (on his branch), then add
--base-url http://localhost:8011 --model mock.
"""
import argparse, asyncio, json, os, re, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
# client.py, server.py, experiments.py sit next to this file: unchanged copies of Mikul's
# pagedattention/ modules (origin/pagedattention @ 4c24bba).
sys.path.insert(0, HERE)
import httpx  # noqa: E402
import client  # noqa: E402
import experiments as pa  # noqa: E402  (Mikul's: load_workload, trial, trial_size, frozen arrivals)
from server import VLLMServer, parse_kv_tokens  # noqa: E402

GPU_PRICE = {"L4": 0.71, "A100-40GB": 3.67}
KV_BYTES_SHARED = 3_422_552_064  # 26,112 BF16 Llama 3.1 8B tokens; same as pagedattention r5/r6 and prefixcaching
DRAFT = "unsloth/Llama-3.2-1B-Instruct"  # ungated re-upload of meta-llama/Llama-3.2-1B-Instruct

SPEC = {
    "none": None,
    # Prompt lookup: proposes tokens copied from earlier in the prompt. Needs no extra weights or KV.
    "ngram": {"method": "ngram", "num_speculative_tokens": 4, "prompt_lookup_min": 2, "prompt_lookup_max": 4},
    # Separate 1B draft model: needs its own weights + KV cache (the H3 memory-competition case).
    "draft1b": {"model": DRAFT, "num_speculative_tokens": 4},
    # Fallback if the 1B draft does not fit: a small EAGLE-3 head trained for Llama 3.1 8B.
    "eagle3": {"method": "eagle3", "model": "yuhuili/EAGLE3-LLaMA3.1-Instruct-8B", "num_speculative_tokens": 4},
}


# ---------- request with correct TPOT under speculation ----------

async def one_request(http, base_url, model, prompt, out_len, timeout=600):
    body = {"model": model, "prompt": prompt, "max_tokens": out_len, "min_tokens": out_len,
            "ignore_eos": True, "temperature": 0, "stream": True,
            "stream_options": {"include_usage": True}}
    if prompt.startswith("<|begin_of_text|>"):
        body["add_special_tokens"] = False
    t0 = time.perf_counter()
    first, usage, chunks, err = None, None, 0, None
    try:
        async with http.stream("POST", f"{base_url}/v1/completions", json=body, timeout=timeout) as r:
            if r.status_code != 200:
                err = f"http {r.status_code}"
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
                    if ch and ch[0].get("text"):
                        chunks += 1
                        if first is None:
                            first = time.perf_counter()
    except Exception as e:  # noqa: BLE001
        err = repr(e)
    t1 = time.perf_counter()
    n = (usage or {}).get("completion_tokens") or out_len
    return {"start": t0, "end": t1, "ttft": (first - t0) if first else None,
            "tpot": ((t1 - first) / (n - 1)) if (first and n > 1) else None,
            "latency": t1 - t0, "out_chunks": chunks, "out_tokens": n, "out_len": out_len, "error": err}


client._one_request = one_request  # run_open / run_closed (and Mikul's trial) now use this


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

def server_for(args, config, kv_bytes=KV_BYTES_SHARED, tag=""):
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
    extra = ["--seed", "0"]
    if kv_bytes:
        extra += ["--kv-cache-memory-bytes", str(kv_bytes)]
    if SPEC[config]:
        extra += ["--speculative-config", json.dumps(SPEC[config])]
    if args.fp8:
        extra += ["--quantization", "fp8"]  # fallback: apply to BOTH arms so the comparison stays fair
    extra += args.vllm_arg
    os.makedirs("results", exist_ok=True)
    return VLLMServer(args.model, max_model_len=args.max_model_len, gpu_mem=args.gpu_mem,
                      prefix_caching=not args.no_prefix_caching, extra_args=extra,
                      log_path=f"results/vllm_{config}{tag}_{int(time.time())}.log")


def save(exp, row):
    os.makedirs("results", exist_ok=True)
    row["ts"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(f"results/{exp}.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")
    print(json.dumps({k: v for k, v in row.items() if k != "trials"}, indent=1), flush=True)


# ---------- sweep: rate grid per config, for TTFT/TPOT/acceptance and the crossover ----------

async def run_grid(base_url, args, data):
    """Every rate in --rates (not a capacity search that stops at the first failure), so
    spec-on and spec-off TPOT can be compared at each rate to find the crossover.
    Stops after --stop-after-fails consecutive SLO failures to save GPU time."""
    trials, fails = [], 0
    for rate in args.rates:
        n = pa.trial_size(rate, args.n, args.trial_seconds, len(data))
        before = await scrape_spec(base_url)
        t = await pa.trial(base_url, args.model, args.workload, data, rate, n, seed=0)
        t.update(spec_stats(before, await scrape_spec(base_url)))
        trials.append(t)
        print(f"  rate {rate}: slo={t['meets_slo']} ttft_p99={t['ttft_p99']} tpot_p99={t['tpot_p99']} "
              f"accept={t['acceptance_rate']}", flush=True)
        fails = 0 if t["meets_slo"] else fails + 1
        if fails >= args.stop_after_fails:
            break
    return trials


def capacity_of(trials):
    """Same rule as Mikul's: highest rate passing the SLO before the first failure."""
    best = None
    for t in trials:
        if not t["meets_slo"]:
            break
        best = t
    return best


def cmd_sweep(args):
    data = pa.load_workload(args.workload, args.data_dir)
    price = GPU_PRICE[args.gpu]
    for rep in range(args.repeats):
        for cfg in args.configs:
            print(f"=== sweep {args.workload} {cfg} repeat {rep}", flush=True)
            with server_for(args, cfg, tag=f"_r{rep}") as srv:
                trials = asyncio.run(run_grid(srv.base_url, args, data))
                kv = srv.kv_tokens()
            best = capacity_of(trials)
            tps = best["offered_out_tok_per_s"] if best else None
            save("sweep", {
                "config": cfg, "spec": SPEC[cfg], "workload": args.workload, "repeat": rep,
                "gpu": args.gpu, "model": args.model, "fp8": args.fp8,
                "prefix_caching": not args.no_prefix_caching, "kv_tokens": kv,
                "capacity_rate": best["rate"] if best else None,
                "out_tok_per_s_at_capacity": tps,
                "usd_per_M_out_tokens": client.cost_per_million(price, tps) if best else None,
                "usd_per_1k_units": (price / 3600 * 1000 / best["realized_rate"]) if best else None,
                "trials": trials,
            })


# ---------- greedy-match: spec decoding must not change temperature-0 outputs ----------

def match_prompts(args):
    chat = pa.load_jsonl(os.path.join(args.data_dir, "chat.jsonl"))[: args.n]
    agent = pa.load_jsonl(os.path.join(args.data_dir, "agent.jsonl"))[: args.n]
    return [("chat", r) for r in chat] + [("agent", r) for r in agent]


async def generate_all(base_url, model, prompts, max_tokens):
    """One request at a time, so batching can't change the numerics between runs."""
    outs = []
    async with httpx.AsyncClient(timeout=600) as http:
        for _, r in prompts:
            body = {"model": model, "prompt": r["prompt"], "max_tokens": min(r["out_len"], max_tokens),
                    "temperature": 0, "ignore_eos": True}
            if r["prompt"].startswith("<|begin_of_text|>"):
                body["add_special_tokens"] = False
            resp = await http.post(f"{base_url}/v1/completions", json=body)
            outs.append(resp.json()["choices"][0]["text"] if resp.status_code == 200 else None)
    return outs


def compare(a, b):
    exact = sum(1 for x, y in zip(a, b) if x is not None and x == y)
    prefix = [len(os.path.commonprefix([x, y])) / max(len(x), 1) for x, y in zip(a, b) if x and y]
    return {"n": len(a), "exact_match": exact / len(a) if a else None,
            "mean_common_prefix_frac": sum(prefix) / len(prefix) if prefix else None}


def cmd_greedy_match(args):
    prompts = match_prompts(args)
    with server_for(args, "none", tag="_match") as srv:
        base = asyncio.run(generate_all(srv.base_url, args.model, prompts, args.match_tokens))
        base2 = asyncio.run(generate_all(srv.base_url, args.model, prompts, args.match_tokens))
    # spec-off vs spec-off is the noise floor: GPU kernels are not always bit-identical.
    rows = {"none_vs_none": compare(base, base2)}
    for cfg in args.configs:
        with server_for(args, cfg, tag="_match") as srv:
            out = asyncio.run(generate_all(srv.base_url, args.model, prompts, args.match_tokens))
        rows[f"{cfg}_vs_none"] = compare(base, out)
        rows[f"{cfg}_vs_none_by_workload"] = {
            w: compare([b for (k, _), b in zip(prompts, base) if k == w],
                       [o for (k, _), o in zip(prompts, out) if k == w]) for w in ("chat", "agent")}
    save("greedy-match", {"model": args.model, "max_tokens": args.match_tokens, "fp8": args.fp8, **rows})


# ---------- draft-fit: does the 1B draft fit beside the 8B model on the L4? ----------

def cmd_draft_fit(args):
    for cfg in args.configs:
        for label, kv_bytes in (("shared_kv_budget", KV_BYTES_SHARED), ("max_free_memory", None)):
            srv = server_for(args, cfg, kv_bytes=kv_bytes, tag=f"_{label}")
            row = {"config": cfg, "spec": SPEC[cfg], "mode": label, "gpu": args.gpu, "fp8": args.fp8,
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
            save("draft-fit", row)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["sweep", "greedy-match", "draft-fit"])
    p.add_argument("--model", default="unsloth/Llama-3.1-8B-Instruct")
    p.add_argument("--configs", nargs="+", default=["none", "ngram"], choices=list(SPEC))
    p.add_argument("--workload", default="chat", choices=["chat", "agent"])
    p.add_argument("--data-dir", default=None, help="default: ./data (VM bundle) or ../traffic/data/shared-v1")
    p.add_argument("--arrivals", default=None, help="shared bundle arrivals.json (frozen bursty schedules)")
    p.add_argument("--rates", type=float, nargs="+", default=[0.5, 1, 2, 4, 8])
    p.add_argument("--n", type=int, default=60, help="sweep: min units per trial; greedy-match: prompts per workload")
    p.add_argument("--trial-seconds", type=float, default=120)
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--stop-after-fails", type=int, default=2)
    p.add_argument("--match-tokens", type=int, default=128, help="greedy-match: max output tokens compared")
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
    if args.arrivals:
        with open(args.arrivals) as f:
            pa.ARRIVALS = json.load(f)
    {"sweep": cmd_sweep, "greedy-match": cmd_greedy_match, "draft-fit": cmd_draft_fit}[args.cmd](args)


if __name__ == "__main__":
    main()
