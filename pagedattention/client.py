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


async def run_open(base_url, model, requests, arrivals, deadline=None):
    """requests: list of {prompt, out_len}; arrivals: seconds from start.
    deadline: seconds after start at which the trial is cut off (overload handling).
    Requests still unfinished at the deadline are cancelled and recorded with
    error="deadline", so an overloaded trial fails the SLO instead of running for hours."""
    limits = httpx.Limits(max_connections=None, max_keepalive_connections=None)
    results = [None] * len(requests)
    async with httpx.AsyncClient(limits=limits, timeout=None) as http:
        t_start = time.perf_counter()

        async def fire(i, req, at):
            delay = at - (time.perf_counter() - t_start)
            if delay > 0:
                await asyncio.sleep(delay)
            res = await _one_request(http, base_url, model, req["prompt"], req["out_len"])
            res["kind"] = "chat"
            results[i] = res

        tasks = [asyncio.create_task(fire(i, r, a)) for i, (r, a) in enumerate(zip(requests, arrivals))]
        await _wait_with_deadline(tasks, deadline)
        wall = time.perf_counter() - t_start
    for i, r in enumerate(results):
        if r is None:
            results[i] = _cut(requests[i]["out_len"], "chat")
    return results, wall


def _cut(out_len, kind, **kw):
    return {"start": None, "end": None, "ttft": None, "tpot": None, "latency": None,
            "out_chunks": 0, "out_len": out_len, "error": "deadline", "kind": kind, **kw}


async def _wait_with_deadline(tasks, deadline):
    if not tasks:
        return
    done, pending = await asyncio.wait(tasks, timeout=deadline)
    for t in pending:
        t.cancel()
    if pending:
        await asyncio.gather(*pending, return_exceptions=True)


async def run_closed(base_url, model, sessions, session_starts=None, max_concurrent=None, deadline=None):
    """sessions: list of lists of steps {prompt, out_len, tool_delay_s}.
    session_starts: seconds from start for each session (None = all at 0).
    max_concurrent: cap on active sessions (None = no cap).
    deadline: cut-off in seconds; steps not finished by then count as errors."""
    limits = httpx.Limits(max_connections=None, max_keepalive_connections=None)
    sem = asyncio.Semaphore(max_concurrent) if max_concurrent else None
    outs = [[] for _ in sessions]
    async with httpx.AsyncClient(limits=limits, timeout=None) as http:
        t_start = time.perf_counter()

        async def run_session(i, steps):
            if session_starts:
                delay = session_starts[i] - (time.perf_counter() - t_start)
                if delay > 0:
                    await asyncio.sleep(delay)
            async def body():
                for s_i, st in enumerate(steps):
                    res = await _one_request(http, base_url, model, st["prompt"], st["out_len"])
                    res.update(kind="agent", session=i, step=s_i)
                    outs[i].append(res)
                    if st.get("tool_delay_s"):
                        await asyncio.sleep(st["tool_delay_s"])
            if sem:
                async with sem:
                    await body()
            else:
                await body()

        tasks = [asyncio.create_task(run_session(i, s)) for i, s in enumerate(sessions)]
        await _wait_with_deadline(tasks, deadline)
        wall = time.perf_counter() - t_start
    flat = []
    for i, steps in enumerate(sessions):
        flat += outs[i]
        for s_i in range(len(outs[i]), len(steps)):
            flat.append(_cut(steps[s_i]["out_len"], "agent", session=i, step=s_i))
    return flat, wall


async def wait_idle(base_url, timeout=180):
    """Wait until the server has no running or waiting requests (after a cut-off trial)."""
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout:
        try:
            m = await scrape(base_url)
            if not m.get("running") and not m.get("waiting"):
                return True
        except Exception:  # noqa: BLE001
            pass
        await asyncio.sleep(2)
    return False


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


def boot_ci(xs, p, n_boot=1000, seed=0, alpha=0.05):
    """Percentile-bootstrap 95% CI for the p-th percentile of xs."""
    xs = [x for x in xs if x is not None]
    if len(xs) < 2:
        return None
    rng = random.Random(seed)
    est = sorted(pct([rng.choice(xs) for _ in xs], p) for _ in range(n_boot))
    return [est[int(alpha / 2 * n_boot)], est[int((1 - alpha / 2) * n_boot) - 1]]


def summarize(results, wall, slo_ttft=2.0, slo_tpot=0.100, keep_raw=False):
    ok = [r for r in results if not r["error"]]
    out_tokens = sum(r["out_len"] for r in ok)
    ttft = [r["ttft"] for r in ok]
    tpot = [r["tpot"] for r in ok]
    s = {
        "n": len(results),
        "errors": len(results) - len(ok),
        "cut_at_deadline": sum(1 for r in results if r["error"] == "deadline"),
        "wall_s": wall,
        "out_tok_per_s": out_tokens / wall if wall else 0,
        "req_per_s": len(ok) / wall if wall else 0,
        "ttft_p50": pct(ttft, 50), "ttft_p95": pct(ttft, 95), "ttft_p99": pct(ttft, 99),
        "tpot_p50": pct(tpot, 50), "tpot_p95": pct(tpot, 95), "tpot_p99": pct(tpot, 99),
        "ttft_p99_ci": boot_ci(ttft, 99), "tpot_p99_ci": boot_ci(tpot, 99),
    }
    s["meets_slo"] = meets(s, slo_ttft, slo_tpot)
    if keep_raw:
        s["raw"] = {"ttft": [round(x, 4) if x is not None else None for x in ttft],
                    "tpot": [round(x, 5) if x is not None else None for x in tpot],
                    "errors": s["errors"]}
    return s


def meets(s, slo_ttft=2.0, slo_tpot=0.100):
    return (s["errors"] == 0
            and s["ttft_p99"] is not None and s["ttft_p99"] <= slo_ttft
            and (s["tpot_p99"] is None or s["tpot_p99"] <= slo_tpot))


def pool(trials, slo_ttft=2.0, slo_tpot=0.100):
    """Pool raw samples across repeated trials at one rate: p99 over all requests,
    bootstrap CIs, and how many single repeats passed on their own."""
    ttft = [x for t in trials for x in t["raw"]["ttft"]]
    tpot = [x for t in trials for x in t["raw"]["tpot"]]
    errors = sum(t["raw"]["errors"] for t in trials)
    s = {
        "repeats": len(trials), "n": sum(t["n"] for t in trials), "errors": errors,
        "ttft_p50": pct(ttft, 50), "ttft_p95": pct(ttft, 95), "ttft_p99": pct(ttft, 99),
        "tpot_p50": pct(tpot, 50), "tpot_p95": pct(tpot, 95), "tpot_p99": pct(tpot, 99),
        "ttft_p99_ci": boot_ci(ttft, 99), "tpot_p99_ci": boot_ci(tpot, 99),
        "repeats_meeting_slo": sum(1 for t in trials if t["meets_slo"]),
    }
    s["meets_slo"] = meets(s, slo_ttft, slo_tpot)
    # Conservative call: the upper end of both CIs is inside the SLO.
    tc, pc = s["ttft_p99_ci"], s["tpot_p99_ci"]
    s["meets_slo_ci_upper"] = bool(s["meets_slo"] and tc and tc[1] <= slo_ttft
                                   and (pc is None or pc[1] <= slo_tpot))
    for k in ("realized_rate", "offered_out_tok_per_s", "out_tok_per_s", "kv_usage_peak",
              "running_peak", "preemptions", "prefix_hit_rate"):
        vals = [t.get(k) for t in trials if t.get(k) is not None]
        s[k] = (sum(vals) / len(vals)) if vals else None
    return s


def cost_per_million(price_per_hour, out_tok_per_s):
    return price_per_hour / (out_tok_per_s * 3600) * 1_000_000 if out_tok_per_s else None
