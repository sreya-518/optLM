"""Simulated vLLM server for testing this workstream without a GPU.

It mimics the parts of vLLM's OpenAI-compatible server that the benchmark uses:
streamed /v1/completions with usage, /metrics, /health, /reset_prefix_cache and
/v1/models. Requests share iteration-level (continuous) decode steps, up to
--max-num-seqs at once, and a step takes longer when more requests share it.
Timings are illustrative only; real numbers come from vLLM on the L4.

    python -m contbatching.mock_vllm --port 8012
"""
import argparse
import asyncio
import collections
import json
import time

import uvicorn


class Request:
    def __init__(self, prompt_tokens, max_tokens):
        self.prompt_tokens = prompt_tokens
        self.max_tokens = max_tokens
        self.generated = 0
        self.prefilled = False
        self.tokens = asyncio.Queue()


class Engine:
    def __init__(self, max_num_seqs, step_ms, per_seq_ms, prefill_us_per_token):
        self.max_num_seqs = max_num_seqs
        self.step_s, self.per_seq_s = step_ms / 1000, per_seq_ms / 1000
        self.prefill_s_per_token = prefill_us_per_token / 1e6
        self.waiting = collections.deque()
        self.running = []
        self.wakeup = None
        self.prefix_queries = self.prefix_hits = 0
        self.seen_prefixes = set()

    def submit(self, request, prompt):
        blocks = [prompt[i:i + 64] for i in range(0, len(prompt), 64)]
        for i in range(len(blocks)):
            key = hash("".join(blocks[:i + 1]))
            self.prefix_queries += 1
            self.prefix_hits += key in self.seen_prefixes
            self.seen_prefixes.add(key)
        self.waiting.append(request)
        self.wakeup.set()

    async def loop(self):
        while True:
            while self.waiting and len(self.running) < self.max_num_seqs:
                self.running.append(self.waiting.popleft())
            if not self.running:
                self.wakeup.clear()
                await self.wakeup.wait()
                continue
            new = [r for r in self.running if not r.prefilled]
            await asyncio.sleep(self.step_s + self.per_seq_s * len(self.running)
                                + self.prefill_s_per_token * sum(r.prompt_tokens for r in new))
            for request in list(self.running):
                request.prefilled = True
                request.generated += 1
                request.tokens.put_nowait(" tok")
                if request.generated >= request.max_tokens:
                    request.tokens.put_nowait(None)
                    self.running.remove(request)

    def metrics(self):
        name = 'model_name="mock"'
        return "\n".join([
            f"vllm:num_requests_running{{{name}}} {len(self.running)}",
            f"vllm:num_requests_waiting{{{name}}} {len(self.waiting)}",
            f"vllm:kv_cache_usage_perc{{{name}}} {len(self.running) / self.max_num_seqs:.4f}",
            f"vllm:num_preemptions_total{{{name}}} 0",
            f"vllm:prefix_cache_queries_total{{{name}}} {self.prefix_queries}",
            f"vllm:prefix_cache_hits_total{{{name}}} {self.prefix_hits}",
        ]) + "\n"


class App:
    def __init__(self, engine):
        self.engine = engine
        self.task = None

    async def __call__(self, scope, receive, send):
        if scope["type"] == "lifespan":
            while True:
                message = await receive()
                if message["type"] == "lifespan.startup":
                    self.engine.wakeup = asyncio.Event()
                    self.task = asyncio.create_task(self.engine.loop())
                    await send({"type": "lifespan.startup.complete"})
                elif message["type"] == "lifespan.shutdown":
                    self.task.cancel()
                    await send({"type": "lifespan.shutdown.complete"})
                    return
        if scope["type"] != "http":
            return
        body = bytearray()
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            body += message.get("body", b"")
            if not message.get("more_body", False):
                break
        path = scope["path"]
        if path == "/v1/completions":
            await self.completion(json.loads(body), send)
        elif path == "/metrics":
            await plain(send, 200, self.engine.metrics().encode(), b"text/plain")
        elif path == "/health":
            await plain(send, 200, b"", b"text/plain")
        elif path == "/reset_prefix_cache":
            self.engine.seen_prefixes.clear()
            await plain(send, 200, b"", b"text/plain")
        elif path == "/v1/models":
            await plain(send, 200, b'{"data": [{"id": "mock"}]}', b"application/json")
        else:
            await plain(send, 404, b"not found", b"text/plain")

    async def completion(self, body, send):
        prompt = body.get("prompt", "")
        request = Request(max(1, len(prompt) // 4), int(body.get("max_tokens", 16)))
        self.engine.submit(request, prompt)
        await send({"type": "http.response.start", "status": 200,
                    "headers": [(b"content-type", b"text/event-stream")]})
        created, count = int(time.time()), 0
        while (text := await request.tokens.get()) is not None:
            count += 1
            chunk = {"id": "cmpl-mock", "object": "text_completion", "created": created, "model": body.get("model"),
                     "choices": [{"index": 0, "text": text, "finish_reason": None}]}
            await send({"type": "http.response.body", "body": f"data: {json.dumps(chunk)}\n\n".encode(),
                        "more_body": True})
        if (body.get("stream_options") or {}).get("include_usage"):
            usage = {"id": "cmpl-mock", "object": "text_completion", "created": created, "model": body.get("model"),
                     "choices": [], "usage": {"prompt_tokens": request.prompt_tokens, "completion_tokens": count,
                                              "total_tokens": request.prompt_tokens + count}}
            await send({"type": "http.response.body", "body": f"data: {json.dumps(usage)}\n\n".encode(),
                        "more_body": True})
        await send({"type": "http.response.body", "body": b"data: [DONE]\n\n", "more_body": False})


async def plain(send, status, body, content_type):
    await send({"type": "http.response.start", "status": status,
                "headers": [(b"content-type", content_type), (b"content-length", str(len(body)).encode())]})
    await send({"type": "http.response.body", "body": body, "more_body": False})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=8012)
    parser.add_argument("--max-num-seqs", type=int, default=64)
    parser.add_argument("--step-ms", type=float, default=2.0)
    parser.add_argument("--per-seq-ms", type=float, default=0.1)
    parser.add_argument("--prefill-us-per-token", type=float, default=2.0)
    args = parser.parse_args()
    engine = Engine(args.max_num_seqs, args.step_ms, args.per_seq_ms, args.prefill_us_per_token)
    uvicorn.run(App(engine), host="127.0.0.1", port=args.port, log_level="warning", access_log=False,
                lifespan="on")


if __name__ == "__main__":
    main()
