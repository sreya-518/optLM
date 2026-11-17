"""Fake OpenAI-compatible server for testing the harness without a GPU.

It streams max_tokens chunks at a fixed per-token delay that grows with the
number of running requests, caps concurrency at --max-seqs, and exposes
vLLM-style /metrics (preemptions stay 0; prefix hits are faked from repeated
prompt prefixes). Numbers are not meaningful; only the plumbing is tested.
"""
import argparse, asyncio, hashlib, json
from aiohttp import web

state = {"running": 0, "waiting": 0, "hits": 0, "queries": 0, "seen": set()}


async def completions(request):
    body = await request.json()
    n = int(body.get("max_tokens", 16))
    prompt = body.get("prompt", "")
    blocks = [prompt[i:i + 256] for i in range(0, len(prompt), 256)]
    for i in range(len(blocks)):
        key = hashlib.md5("".join(blocks[: i + 1]).encode()).hexdigest()
        state["queries"] += 1
        if key in state["seen"]:
            state["hits"] += 1
        state["seen"].add(key)
    state["waiting"] += 1
    async with request.app["sem"]:
        state["waiting"] -= 1
        state["running"] += 1
        resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        await asyncio.sleep(0.02 + 0.00002 * len(prompt))  # "prefill"
        for _ in range(n):
            await asyncio.sleep(0.004 * (1 + 0.15 * state["running"]))
            await resp.write(f"data: {json.dumps({'choices': [{'text': ' x'}]})}\n\n".encode())
        await resp.write(b"data: [DONE]\n\n")
        state["running"] -= 1
        return resp


async def metrics(request):
    cap = request.app["max_seqs"]
    lines = [
        "vllm:num_preemptions_total 0",
        f"vllm:prefix_cache_hits_total {state['hits']}",
        f"vllm:prefix_cache_queries_total {state['queries']}",
        f"vllm:kv_cache_usage_perc {state['running'] / cap:.3f}",
        f"vllm:num_requests_running {state['running']}",
        f"vllm:num_requests_waiting {state['waiting']}",
    ]
    return web.Response(text="\n".join(lines) + "\n")


async def health(request):
    return web.Response(text="ok")


async def reset_prefix_cache(request):
    state["seen"].clear()
    return web.Response(text="ok")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8011)
    p.add_argument("--max-seqs", type=int, default=32)
    a = p.parse_args()
    app = web.Application()
    app["sem"] = asyncio.Semaphore(a.max_seqs)
    app["max_seqs"] = a.max_seqs
    app.add_routes([web.post("/v1/completions", completions),
                    web.get("/metrics", metrics), web.get("/health", health),
                    web.post("/reset_prefix_cache", reset_prefix_cache)])
    web.run_app(app, port=a.port, print=None)


if __name__ == "__main__":
    main()
