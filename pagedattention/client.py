"""Load generator for OpenAI-compatible servers (vLLM, SGLang).

Two modes:
  open   - independent requests (chat) sent at given arrival times
  closed - agent sessions; each session sends its steps in order, waiting
           for the previous answer plus the recorded tool delay

Output length is fixed per request (max_tokens + ignore_eos) so every
engine and config generates the same number of tokens.
"""
import asyncio, json, random, re, time
import httpx


async def _one_request(http, base_url, model, prompt, out_len, timeout=600):
    body = {
        "model": model,
        "prompt": prompt,
        "max_tokens": out_len,
        "min_tokens": out_len,
        "ignore_eos": True,
        "temperature": 0,
        "stream": True,
    }
    # Prompts in the shared bundle are already rendered with Llama's chat template
    # (they start with <|begin_of_text|>), so don't let vLLM add a second BOS token.
    if prompt.startswith("<|begin_of_text|>"):
        body["add_special_tokens"] = False
    t0 = time.perf_counter()
    first = None
    n = 0
    err = None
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
                    ch = chunk.get("choices") or []
                    if ch and ch[0].get("text"):
                        if first is None:
                            first = time.perf_counter()
                        n += 1  # one streamed chunk is roughly one token
    except Exception as e:  # noqa: BLE001
        err = repr(e)
    t1 = time.perf_counter()
    ttft = (first - t0) if first else None
    tpot = ((t1 - first) / (n - 1)) if (first and n > 1) else None
    return {"start": t0, "end": t1, "ttft": ttft, "tpot": tpot,
            "latency": t1 - t0, "out_chunks": n, "out_len": out_len, "error": err}


async def run_open(base_url, model, requests, arrivals):
    """requests: list of {prompt, out_len}; arrivals: seconds from start."""
    limits = httpx.Limits(max_connections=None, max_keepalive_connections=None)
    async with httpx.AsyncClient(limits=limits, timeout=None) as http:
        t_start = time.perf_counter()

        async def fire(req, at):
            delay = at - (time.perf_counter() - t_start)
            if delay > 0:
                await asyncio.sleep(delay)
            res = await _one_request(http, base_url, model, req["prompt"], req["out_len"])
            res["kind"] = "chat"
            return res

        results = await asyncio.gather(*(fire(r, a) for r, a in zip(requests, arrivals)))
        wall = time.perf_counter() - t_start
    return results, wall


async def run_closed(base_url, model, sessions, session_starts=None, max_concurrent=None):
    """sessions: list of lists of steps {prompt, out_len, tool_delay_s}.
    session_starts: seconds from start for each session (None = all at 0).
    max_concurrent: cap on active sessions (None = no cap)."""
    limits = httpx.Limits(max_connections=None, max_keepalive_connections=None)
    sem = asyncio.Semaphore(max_concurrent) if max_concurrent else None
    async with httpx.AsyncClient(limits=limits, timeout=None) as http:
        t_start = time.perf_counter()

        async def run_session(i, steps):
            if session_starts:
                delay = session_starts[i] - (time.perf_counter() - t_start)
                if delay > 0:
                    await asyncio.sleep(delay)
            out = []
            async def body():
                for s_i, st in enumerate(steps):
                    res = await _one_request(http, base_url, model, st["prompt"], st["out_len"])
                    res.update(kind="agent", session=i, step=s_i)
                    out.append(res)
                    if st.get("tool_delay_s"):
                        await asyncio.sleep(st["tool_delay_s"])
            if sem:
                async with sem:
                    await body()
            else:
                await body()
            return out

        nested = await asyncio.gather(*(run_session(i, s) for i, s in enumerate(sessions)))
        wall = time.perf_counter() - t_start
    return [r for sess in nested for r in sess], wall


# ---------- arrivals ----------

def poisson_arrivals(n, rate, seed=0):
    rng = random.Random(seed)
    t, out = 0.0, []
    for _ in range(n):
        t += rng.expovariate(rate)
        out.append(t)
    return out


def trace_arrivals(trace_times, n, rate):
    """Rescale a real trace (e.g. BurstGPT timestamps, seconds) to a target
    mean rate, keeping its burst shape. Uses the first n gaps."""
    ts = sorted(trace_times)[: n + 1]
    gaps = [b - a for a, b in zip(ts, ts[1:])]
    mean_gap = sum(gaps) / len(gaps)
    scale = (1.0 / rate) / mean_gap
    t, out = 0.0, []
    for g in gaps[:n]:
        t += g * scale
        out.append(t)
    return out


# ---------- server metrics (Prometheus text) ----------

_METRIC_KEYS = {
    "preemptions": ["vllm:num_preemptions_total", "vllm:num_preemptions"],
    "prefix_hits": ["vllm:prefix_cache_hits_total", "vllm:gpu_prefix_cache_hits_total"],
    "prefix_queries": ["vllm:prefix_cache_queries_total", "vllm:gpu_prefix_cache_queries_total"],
    "kv_usage": ["vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc"],
    "running": ["vllm:num_requests_running"],
    "waiting": ["vllm:num_requests_waiting"],
}


def parse_metrics(text):
    vals = {}
    for key, names in _METRIC_KEYS.items():
        for name in names:
            pat = re.compile(r"^" + re.escape(name) + r"(\{[^}]*\})?\s+([0-9.eE+-]+)$", re.M)
            hits = pat.findall(text)
            if hits:
                vals[key] = sum(float(v) for _, v in hits)
                break
    return vals


async def scrape(base_url):
    async with httpx.AsyncClient() as http:
        r = await http.get(f"{base_url}/metrics", timeout=10)
        return parse_metrics(r.text)


async def sample_kv(base_url, stop, interval=0.5):
    """Poll KV usage and running count until stop is set; return the series."""
    series = []
    async with httpx.AsyncClient() as http:
        while not stop.is_set():
            try:
                r = await http.get(f"{base_url}/metrics", timeout=5)
                m = parse_metrics(r.text)
                series.append((time.perf_counter(), m.get("kv_usage"), m.get("running"), m.get("waiting")))
            except Exception:  # noqa: BLE001
                pass
            await asyncio.sleep(interval)
    return series


# ---------- summary ----------

def pct(xs, p):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    k = (len(xs) - 1) * p / 100
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def summarize(results, wall, slo_ttft=2.0, slo_tpot=0.100):
    ok = [r for r in results if not r["error"]]
    out_tokens = sum(r["out_len"] for r in ok)
    s = {
        "n": len(results),
        "errors": len(results) - len(ok),
        "wall_s": wall,
        "out_tok_per_s": out_tokens / wall if wall else 0,
        "req_per_s": len(ok) / wall if wall else 0,
        "ttft_p50": pct([r["ttft"] for r in ok], 50),
        "ttft_p99": pct([r["ttft"] for r in ok], 99),
        "tpot_p50": pct([r["tpot"] for r in ok], 50),
        "tpot_p99": pct([r["tpot"] for r in ok], 99),
    }
    s["meets_slo"] = (
        s["errors"] == 0
        and s["ttft_p99"] is not None and s["ttft_p99"] <= slo_ttft
        and (s["tpot_p99"] is None or s["tpot_p99"] <= slo_tpot)
    )
    return s


def cost_per_million(price_per_hour, out_tok_per_s):
    return price_per_hour / (out_tok_per_s * 3600) * 1_000_000 if out_tok_per_s else None
