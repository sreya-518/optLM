"""Speculative decoding experiments for OptLM (Joshita's workstream, H3).

  python experiments_sd.py session   --run sd-r2 --session s1 --config draft1b --partner s2-none --reps 1
  python experiments_sd.py draft-fit --run sd-r2 --configs draft1b

`session` = one vLLM server, both workloads, a rate walk per workload per repeat.

Rate rule (team checklist, post-alignment):
  * Rates: fixed grid 0.5, 1, 2, 4, 6, 8 (req/s for chat, sessions/s for agent), ascending.
    No halving below the grid, no midpoint steps. 6 has no bundle entry; it rescales the 1.0
    schedule (recorded as derived_schedule).
  * Stop going up at the first rate that fails BOTH configs (spec on and spec off), so both
    have data at every rate up to there. The two configs run on separate servers, so each
    session reads its --partner's trials for the same repeat: it stops at a rate where it fails
    and the partner failed (at that rate, or at a lower one: load only goes up) or the partner
    hasn't run yet. The plan reruns the first session afterwards as a catch-up; it starts a
    server only if the partner went higher and rates are missing.
  * Trial size: the whole workload (1,000 chat requests / 200 agent sessions).
  * Early stop: a trial ends once enough requests have waited > 2 s for a first token that
    its p99 TTFT must exceed 2 s (same verdict as a full run; stops paying for overload).
  * Pass = measured p99 TTFT <= 2 s and p99 TPOT <= 100 ms (--pass-rule point); 95% bootstrap
    intervals and the ci-upper verdict are recorded too. 3 repeats, each its own walk.
Resumable: trials are kept per (repeat, workload, rate); rerunning a session skips finished
trials and reruns an interrupted one, so a VM that stops at its 4 h limit can be restarted and
the same plan run again.

Logged per trial, so later analysis (speedup, crossover, acceptance, goodput, greedy-match,
noise floor) needs no rerun:
  requests.jsonl : ids, send / first-token / last-token times, prompt + output token counts,
                   TTFT, TPOT, SLO pass (timing and token data only; safe to push)
  outputs.jsonl  : output text + tokens with top-2 logprobs, ONLY at --text-rates (0.5), for the
                   greedy-match check (LMSYS-derived; stays local, never pushed)
  trials.jsonl   : vLLM /metrics before and after (spec-decode acceptance, preemptions, prefix
                   hits), prefix-cache reset status, KV size, goodput, offered output rate,
                   bootstrap p99 intervals, early-stop status, $/M output tokens
  metrics_series.jsonl : the 0.5 s KV-use / running / waiting series
Layout:
  results/<run>/run.json
  results/<run>/<session>-<config>/{session.json, session.log, vllm-<time>.log}
  results/<run>/<session>-<config>/rep<N>/{trials.jsonl, requests.jsonl, outputs.jsonl, metrics_series.jsonl}
Push with export_logs.py (copies everything except outputs.jsonl, checks no text is included).

Reuses Mikul's client.py, server.py, experiments.py (unchanged copies in this folder).
KV: configs without a draft model use the team's fixed 26,112-token budget; draft-model configs
can't fit in it on the L4 (sd-r1 draft-fit), so by default (--kv-mode auto) they get a fixed
10,496 tokens (KV_BYTES_DRAFT, what sd-r1 draft-fit got with all remaining memory). Output length is fixed per request (max_tokens + min_tokens + ignore_eos),
temperature 0. TPOT uses the server's generated-token count (one streamed chunk can hold
several tokens under speculation).
"""
import argparse, asyncio, hashlib, json, math, os, platform, random, subprocess, sys, time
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
# Draft-model configs: fixed 10,496 tokens x 160 KiB (8B 128 KiB + 1B draft 32 KiB per token), the size
# sd-r1 draft-fit got with all remaining memory. Fixed rather than profiled: on a fresh VM (no compile
# cache) vLLM's profile left only 0.79 GiB, under one 8k request, and it could vary across repeats.
KV_BYTES_DRAFT = 1_719_664_640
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

async def one_request(http, base_url, model, prompt, out_len, timeout=600, on_first=None, logprobs=None):
    body = {"model": model, "prompt": prompt, "max_tokens": out_len, "min_tokens": out_len,
            "ignore_eos": True, "temperature": 0, "stream": True,
            "stream_options": {"include_usage": True}}
    k = LOGPROBS if logprobs is None else logprobs
    if k:
        body["logprobs"] = k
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
                            if on_first:
                                on_first(first - t0)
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


# ---------- rate rule (team checklist) and early stop (same as contbatching/benchmark.py) ----------

STOPPED = "stopped early: p99 TTFT above the target was already certain"


def guaranteed_fail_count(n, p=99):
    """Fewest of n TTFTs above the target that force the (linearly interpolated) p99 above it:
    with k of n values above T, the sorted value at floor((n-1)p/100) exceeds T once
    k >= n - floor((n-1)p/100). Same as contbatching.benchmark.guaranteed_fail_count."""
    return n - math.floor((n - 1) * p / 100)


def bootstrap_p99(values, resamples=1000, seed=0):
    """95% bootstrap interval for p99, resampling requests. Same as contbatching/report.py."""
    values = [v for v in values if v is not None]
    if len(values) < 2:
        return None
    rng = random.Random(seed)
    est = sorted(client.pct([rng.choice(values) for _ in values], 99) for _ in range(resamples))
    return [est[int(0.025 * resamples)], est[int(0.975 * resamples) - 1]]


def trial_units(workload, data, rate, max_units=None):
    """The whole workload on the frozen schedule for this rate."""
    n = len(data)
    if max_units:  # smoke tests only
        n = min(n, max_units)
    return data[:n], pa.frozen_schedule(workload, rate)[:n]


class EarlyStop:
    """Counts requests whose first token is (or already was) later than the TTFT target and sets
    `abort` once that count makes a p99 TTFT above the target certain."""
    def __init__(self, planned, enabled):
        self.threshold = guaranteed_fail_count(planned) if (enabled and planned) else None
        self.waiting, self.late, self.n = {}, 0, 0
        self.abort, self.at, self.late_at_abort = asyncio.Event(), None, None

    def sent(self):
        self.n += 1
        self.waiting[self.n] = time.perf_counter()
        return self.n

    def first_token(self, key, ttft):
        self.waiting.pop(key, None)
        self.late += ttft > SLO_TTFT

    def finished(self, key):  # never got a first token (error or cancelled): it cannot meet the target
        if self.waiting.pop(key, None) is not None:
            self.late += 1

    async def watch(self, t_start):
        if self.threshold is None:
            return
        while not self.abort.is_set():
            now = time.perf_counter()
            late = self.late + sum(1 for t in self.waiting.values() if now - t > SLO_TTFT)
            if late >= self.threshold:
                self.at, self.late_at_abort = now - t_start, late
                self.abort.set()
                return
            await asyncio.sleep(0.05)


async def replay(base_url, model, workload, units, starts, es, logprobs=0):
    """Replay units on their arrival times: chat open loop; agent closed loop (each step waits for
    the previous response and its recorded tool delay). Same as the PagedAttention client's
    run_open / run_closed, plus the early stop: once es.abort is set, unsent requests are dropped
    and in-flight ones are cancelled and recorded with error STOPPED."""
    results = []
    limits = httpx.Limits(max_connections=None, max_keepalive_connections=None)
    async with httpx.AsyncClient(limits=limits, timeout=None) as http:
        t_start = time.perf_counter()

        async def sleep_until(at):
            delay = at - (time.perf_counter() - t_start)
            if delay > 0:
                await asyncio.sleep(delay)

        async def send(req, tags):
            key = es.sent()
            row = {**tags, "start": time.perf_counter(), "first": None, "end": None, "ttft": None,
                   "tpot": None, "latency": None, "out_chunks": 0, "out_tokens": None, "prompt_tokens": None,
                   "out_len": req["out_len"], "error": STOPPED, "text": "", "tokens": None, "top_logprobs": None}
            try:
                row.update(await one_request(http, base_url, model, req["prompt"], req["out_len"],
                                             on_first=lambda ttft: es.first_token(key, ttft),
                                             logprobs=logprobs))
            finally:
                if row["end"] is None:
                    row["end"] = time.perf_counter()
                es.finished(key)
                results.append(row)

        async def chat(i, req, at):
            await sleep_until(at)
            await send(req, {"kind": "chat", "unit": i})

        async def agent(i, steps, at):
            await sleep_until(at)
            for s_i, st in enumerate(steps):
                await send(st, {"kind": "agent", "unit": i, "session": i, "step": s_i})
                if st.get("tool_delay_s"):
                    await asyncio.sleep(st["tool_delay_s"])

        make = chat if workload == "chat" else agent
        tasks = [asyncio.create_task(make(i, u, at)) for i, (u, at) in enumerate(zip(units, starts))]
        watcher = asyncio.create_task(es.watch(t_start))
        aborter = asyncio.create_task(es.abort.wait())
        everything = asyncio.gather(*tasks)
        everything.add_done_callback(lambda f: f.cancelled() or f.exception())  # mark retrieved
        await asyncio.wait([everything, aborter], return_when=asyncio.FIRST_COMPLETED)
        if es.abort.is_set():
            for t in tasks:
                t.cancel()
        outs = await asyncio.gather(*tasks, return_exceptions=True)
        wall = time.perf_counter() - t_start
        for t in (watcher, aborter):
            t.cancel()
        await asyncio.gather(watcher, aborter, return_exceptions=True)
    bad = [o for o in outs if isinstance(o, BaseException) and not isinstance(o, asyncio.CancelledError)]
    if bad:
        raise bad[0]
    results.sort(key=lambda r: (r["unit"], r.get("step", 0)))
    return results, wall


def load_verdicts(rep_dir):
    """{(workload, rate): passes} for the finished trials in a repeat folder ({} if none)."""
    out = {}
    path = os.path.join(rep_dir, "trials.jsonl")
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                t = json.loads(line)
                out[(t["workload"], float(t["rate"]))] = bool(t["passes"])
    return out


def partner_fails_at(partner, wl, rate):
    """True/False if the partner config failed/passed at `rate`; a failure at a lower rate counts
    as failing here (load only goes up). None if the partner has no verdict (not run yet)."""
    if (wl, rate) in partner:
        return not partner[(wl, rate)]
    if any(w == wl and r < rate and not ok for (w, r), ok in partner.items()):
        return True
    return None


def next_rate(grid, mine, partner, wl):
    """Next grid rate this config still has to run for `wl`, or None once its walk is complete:
    go up until a rate fails for this config AND for the partner (or the partner hasn't run;
    the catch-up rerun extends this walk once the partner's verdicts exist)."""
    for rate in grid:
        if (wl, rate) not in mine:
            return rate
        if not mine[(wl, rate)] and partner_fails_at(partner, wl, rate) is not False:
            return None
    return None


def drop_unfinished(rep_dir):
    """Remove request/output/series rows of a trial that was interrupted before its trials.jsonl
    row was written (trials.jsonl is written last), so the rerun doesn't duplicate them."""
    done = set(load_verdicts(rep_dir))
    for name in ("requests.jsonl", "outputs.jsonl", "metrics_series.jsonl"):
        path = os.path.join(rep_dir, name)
        if not os.path.exists(path):
            continue
        with open(path) as f:
            rows = [line for line in f if (json.loads(line)["workload"], float(json.loads(line)["rate"])) in done]
        with open(path + ".tmp", "w") as f:
            f.writelines(rows)
        os.replace(path + ".tmp", path)


# ---------- server ----------

def kv_bytes_for(args, config):
    if args.kv_mode == "shared" or (args.kv_mode == "auto" and not has_draft_model(config)):
        return KV_BYTES_SHARED
    if args.kv_mode == "auto":
        return KV_BYTES_DRAFT  # draft model: can't fit the shared budget; fixed 10,496 tokens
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


def request_ids(workload, units, r):
    """Stable ids so the same request can be matched across sessions and repeats."""
    if workload == "chat":
        return {"id": units[r["unit"]].get("source_id"), "unit": r["unit"]}
    sid = units[r["unit"]][0].get("session_id")
    return {"id": f"{sid}:{r['step']}", "unit": r["unit"], "session_id": sid}


def meets_slo(r):
    return (not r["error"] and r["ttft"] is not None and r["ttft"] <= SLO_TTFT
            and (r["tpot"] is None or r["tpot"] <= SLO_TPOT))


# ---------- one trial (the PagedAttention trial, with the shared capacity rule and full logging) ----------

async def trial(base_url, args, workload, data, rate, rep_dir, tags):
    units, starts = trial_units(workload, data, rate, args.max_units)
    planned = len(units) if workload == "chat" else sum(len(sess) for sess in units)
    keep_text = any(abs(rate - r) < 1e-9 for r in args.text_rates)
    cache_reset = await pa.reset_prefix_cache(base_url)
    if not cache_reset:
        raise RuntimeError("prefix cache reset failed (is VLLM_SERVER_DEV_MODE=1 set?); refusing to run the trial")
    spec_before = await scrape_spec(base_url)
    stop = asyncio.Event()
    before = await client.scrape(base_url)
    sampler = asyncio.create_task(client.sample_kv(base_url, stop))
    es = EarlyStop(planned, not args.no_early_stop)
    t_wall0 = time.time()
    res, wall = await replay(base_url, args.model, workload, units, starts, es,
                             logprobs=LOGPROBS if keep_text else 0)
    stop.set()
    series = await sampler
    after = await client.scrape(base_url)
    spec_after = await scrape_spec(base_url)

    s = {**tags, "workload": workload, "rate": rate, "text_and_logprobs_saved": keep_text,
         "derived_schedule": str(float(rate)) not in pa.ARRIVALS, "n_units": len(units),
         "n_planned": planned, "n_requests": len(res), "t_wall_start": t_wall0, **client.summarize(res, wall)}
    s["aborted"], s["aborted_at_s"] = es.abort.is_set(), es.at
    s["abort_threshold"], s["late_at_abort"] = es.threshold, es.late_at_abort
    s["not_sent_or_cut_off"] = (planned - len(res)) + sum(1 for r in res if r["error"] == STOPPED)
    s["meets_slo"] = bool(s["meets_slo"]) and not s["aborted"]  # point p99 verdict (continuous-batching rule)
    ok = [r for r in res if not r["error"]]
    ci_ttft = bootstrap_p99([r["ttft"] for r in ok])
    ci_tpot = bootstrap_p99([r["tpot"] for r in ok])
    s["ttft_p99_ci95"], s["tpot_p99_ci95"] = ci_ttft, ci_tpot
    s["meets_slo_ci_upper"] = (s["meets_slo"] and ci_ttft is not None and ci_ttft[1] <= SLO_TTFT
                               and (ci_tpot is None or ci_tpot[1] <= SLO_TPOT))
    s["pass_rule"] = args.pass_rule
    s["passes"] = s["meets_slo_ci_upper"] if args.pass_rule == "ci-upper" else s["meets_slo"]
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
    good = [r for r in res if meets_slo(r)]
    s["goodput_req_per_s"] = len(good) / wall if wall else 0
    s["goodput_out_tok_per_s"] = sum(r["out_len"] for r in good) / wall if wall else 0
    s["frac_requests_meeting_slo"] = len(good) / len(res) if res else None
    s["usd_per_M_out_measured"] = client.cost_per_million(GPU_PRICE[args.gpu], s["out_tok_per_s"])
    s["usd_per_M_out_offered"] = client.cost_per_million(GPU_PRICE[args.gpu], s["offered_out_tok_per_s"])
    s.update(spec_stats(spec_before, spec_after))

    # Per-request rows first, the trial row last: a trial counts as done only once trials.jsonl has it.
    text_keys = ("text", "tokens", "top_logprobs")
    t0 = min((r["start"] for r in res), default=0)
    with open(os.path.join(rep_dir, "requests.jsonl"), "a") as f:
        for r in res:
            ids = request_ids(workload, units, r)
            row = {**tags, "workload": workload, "rate": rate, **ids,
                   **{k: v for k, v in r.items() if k not in ("start", "first", "end") + text_keys},
                   "t_send": r["start"] - t0, "t_first": (r["first"] - t0) if r["first"] else None,
                   "t_end": r["end"] - t0, "meets_slo": meets_slo(r)}
            f.write(json.dumps(row) + "\n")
    if keep_text:
        with open(os.path.join(rep_dir, "outputs.jsonl"), "a") as f:
            for r in res:
                f.write(json.dumps({**tags, "workload": workload, "rate": rate, **request_ids(workload, units, r),
                                    "error": r["error"], **{k: r[k] for k in text_keys}}) + "\n")
    append(os.path.join(rep_dir, "metrics_series.jsonl"),
           {**tags, "workload": workload, "rate": rate, "t0_perf": series[0][0] if series else None,
            "series": [[round(x[0] - series[0][0], 2), x[1], x[2], x[3]] for x in series]})
    append(os.path.join(rep_dir, "trials.jsonl"), s)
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


def rep_dirs(args, sess_dir, rep):
    partner = os.path.join("results", args.run, args.partner, f"rep{rep}") if args.partner else None
    return os.path.join(sess_dir, f"rep{rep}"), partner


def work_left(args, sess_dir):
    """[(rep, workload, next rate)] still to run, from what is already on disk."""
    todo = []
    for rep in args.reps:
        mine_dir, partner_dir = rep_dirs(args, sess_dir, rep)
        mine, partner = load_verdicts(mine_dir), (load_verdicts(partner_dir) if partner_dir else {})
        for wl in args.workloads:
            rate = next_rate(args.rates, mine, partner, wl)
            if rate is not None:
                todo.append((rep, wl, rate))
    return todo


async def run_session(base_url, args, data, sess_dir, kv_tokens, log):
    info = {"preflight_logprobs_ok": await preflight(base_url, args, data["chat"], log)}
    if not await pa.reset_prefix_cache(base_url):
        raise RuntimeError("POST /reset_prefix_cache failed; set VLLM_SERVER_DEV_MODE=1 before starting")
    await warmup(base_url, args, data, log)
    for rep in args.reps:
        rep_dir, partner_dir = rep_dirs(args, sess_dir, rep)
        os.makedirs(rep_dir, exist_ok=True)
        drop_unfinished(rep_dir)
        partner = load_verdicts(partner_dir) if partner_dir else {}
        tags = {"run": args.run, "session": args.session, "config": args.config, "repeat": rep, "kv_tokens": kv_tokens}
        for wl in args.workloads:
            mine = load_verdicts(rep_dir)
            while (rate := next_rate(args.rates, mine, partner, wl)) is not None:
                t = await trial(base_url, args, wl, data[wl], rate, rep_dir, tags)
                mine[(wl, rate)] = bool(t["passes"])
                log(f"rep {rep} {wl} rate {rate}: pass={t['passes']} (point={t['meets_slo']} ci_upper={t['meets_slo_ci_upper']}) "
                    f"ttft_p99={t['ttft_p99']} tpot_p99={t['tpot_p99']} tpot_ci={t['tpot_p99_ci95']} "
                    f"accept={t['acceptance_rate']} n={t['n_requests']}/{t['n_planned']} errors={t['errors']}"
                    + (" EARLY STOP" if t["aborted"] else "") + (" (text+logprobs saved)" if t["text_and_logprobs_saved"] else ""))
            passed = sorted(r for (w, r), ok in mine.items() if w == wl and ok)
            log(f"rep {rep} {wl}: walk done; rates run {sorted(r for (w, r) in mine if w == wl)}, "
                f"highest pass {passed[-1] if passed else None}, partner verdicts {len([k for k in partner if k[0] == wl])}")
    return info


def cmd_session(args):
    run_dir = os.path.join("results", args.run)
    sess_dir = os.path.join(run_dir, f"{args.session}-{args.config}")
    os.makedirs(sess_dir, exist_ok=True)
    write_run_json(run_dir, args)
    log = Log(os.path.join(sess_dir, "session.log"))
    todo = work_left(args, sess_dir)
    if not todo:
        log(f"=== session {args.session} config={args.config} repeats {args.reps}: nothing left to run "
            f"(partner {args.partner}); no server started")
        return
    data = {wl: pa.load_workload(wl, args.data_dir) for wl in ("chat", "agent")}
    meta = {"run": args.run, "session": args.session, "config": args.config, "spec": SPEC[args.config],
            "partner": args.partner, "kv_mode": args.kv_mode, "kv_bytes": kv_bytes_for(args, args.config),
            "prefix_caching": not args.no_prefix_caching, "prefix_cache_reset": "before every trial",
            "fp8": args.fp8, "max_model_len": args.max_model_len, "workloads": args.workloads,
            "rate_rule": {"grid": args.rates, "stop": "first rate failing both this config and the partner",
                          "early_stop": not args.no_early_stop, "pass_rule": args.pass_rule,
                          "max_units": args.max_units},
            "text_rates": args.text_rates, "reps": args.reps, "warmup": args.warmup, "logprobs": LOGPROBS,
            "gpu": args.gpu, "usd_per_hour": GPU_PRICE[args.gpu], "vllm": _version("vllm"),
            "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    log(f"=== session {args.session} config={args.config} spec={SPEC[args.config]} kv_bytes={meta['kv_bytes']} "
        f"partner={args.partner}; next trials: {todo}")
    vllm_log = os.path.join(sess_dir, f"vllm-{time.strftime('%Y%m%d-%H%M%S')}.log")
    with server_for(args, args.config, vllm_log) as srv:
        meta["kv_tokens"] = srv.kv_tokens()
        log(f"server up: KV cache {meta['kv_tokens']} tokens")
        with open(os.path.join(sess_dir, "session.json"), "w") as f:
            json.dump(meta, f, indent=1)
        meta.update(asyncio.run(run_session(srv.base_url, args, data, sess_dir, meta["kv_tokens"], log)))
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
    p.add_argument("--rates", type=float, nargs="+", default=[0.5, 1, 2, 4, 6, 8],
                   help="rate grid (team checklist: 0.5 1 2 4 6 8)")
    p.add_argument("--reps", type=int, nargs="+", default=[1, 2, 3], help="which repeats to run (each its own walk)")
    p.add_argument("--partner", default=None,
                   help="the other config's session folder, e.g. s2-none: stop at the first rate failing both")
    p.add_argument("--text-rates", type=float, nargs="*", default=[0.5],
                   help="rates where output text + top-2 logprobs are saved to outputs.jsonl (greedy-match)")
    p.add_argument("--no-early-stop", action="store_true", help="always replay the whole trial")
    p.add_argument("--pass-rule", default="point", choices=["point", "ci-upper"],
                   help="point: measured p99 meets the target (continuous-batching rule); "
                        "ci-upper: the bootstrap 95%% upper bound must. Both verdicts are recorded either way")
    p.add_argument("--max-units", type=int, default=None, help="smoke tests only: cap units per trial at every rate")
    p.add_argument("--data-dir", default=None, help="default: ./data (VM bundle) or ../traffic/data/shared-v1")
    p.add_argument("--arrivals", default=None, help="shared bundle arrivals.json (default: <data-dir>/arrivals.json)")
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
