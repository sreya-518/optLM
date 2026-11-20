"""Hugging Face Transformers baseline: a real static-batching inference server.

It serves the same OpenAI-style streamed /v1/completions API as vLLM, so the
benchmark and the team's replay run against it unchanged. How it serves:

  * Static batches: when the GPU is idle, up to B queued requests are
    left-padded into one batch. No request joins until every request in the
    batch has produced all of its tokens.
  * Padding waste: a request that needs fewer tokens finishes streaming early,
    but its row keeps decoding until the longest request in the batch is done.
  * Contiguous KV cache per batch, sized by the longest sequence (no
    PagedAttention), plain PyTorch eager decoding (no CUDA graphs) and no
    prefix caching.

This is the end-to-end starting point the vLLM numbers are compared against.
Decoding is greedy (temperature 0) and ignores end-of-sequence, so every
request produces exactly max_tokens tokens, as in the vLLM runs.

    python -m contbatching.hf_server --batch-size 8 --port 8020

/metrics reports running and waiting requests, and KV usage as cached tokens
divided by the team's vLLM KV budget (26,112 tokens), so the two are comparable;
a value above 1 means the padded cache is larger than vLLM's whole budget.
"""
import argparse
import asyncio
import collections
import json
from pathlib import Path
import threading
import time

import uvicorn

VLLM_KV_BUDGET_TOKENS = 26112


class FakeBackend:
    """Stand-in model for tests without a GPU: fixed delays, no real tokens."""

    def __init__(self, prefill_s_per_token=2e-6, step_s=0.004, step_s_per_row=0.0002):
        self.prefill_s_per_token = prefill_s_per_token
        self.step_s, self.step_s_per_row = step_s, step_s_per_row

    def tokenize(self, prompt):
        return list(range(max(1, len(prompt) // 4)))

    def prefill(self, prompts):
        rows, width = len(prompts), max(map(len, prompts))
        time.sleep(self.prefill_s_per_token * rows * width)
        return {"rows": rows, "length": width + 1}, [1] * rows

    def decode(self, state, last):
        time.sleep(self.step_s + self.step_s_per_row * state["rows"])
        state["length"] += 1
        return state, [2] * state["rows"]

    def token_text(self, token_id):
        return " tok"

    def cached_tokens(self, state):
        return state["rows"] * state["length"]

    def release(self, state):
        state.clear()


class TransformersBackend:
    """Llama in BF16 with Hugging Face Transformers, greedy decoding with a KV cache."""

    def __init__(self, model, revision):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model, revision=revision)
        import transformers
        major, minor = (int(part) for part in transformers.__version__.split(".")[:2])
        # Transformers 4.56 renamed torch_dtype to dtype; an unknown name would load FP32 (32 GB) and fail.
        dtype_arg = "dtype" if (major, minor) >= (4, 56) else "torch_dtype"
        self.model = AutoModelForCausalLM.from_pretrained(model, revision=revision, **{dtype_arg: torch.bfloat16})
        self.model.to("cuda").eval()
        self.pad_id = self.tokenizer.pad_token_id
        if self.pad_id is None:
            self.pad_id = self.tokenizer.eos_token_id

    def tokenize(self, prompt):
        return self.tokenizer(prompt, add_special_tokens=False)["input_ids"]

    def forward(self, input_ids, mask, positions, past):
        # Run the decoder, then the vocabulary projection for the last position only,
        # so prefill never materializes logits for every prompt token.
        output = self.model.model(input_ids=input_ids, attention_mask=mask, position_ids=positions,
                                  past_key_values=past, use_cache=True)
        logits = self.model.lm_head(output.last_hidden_state[:, -1, :])
        return output.past_key_values, logits.argmax(dim=-1).tolist()

    def prefill(self, prompts):
        torch = self.torch
        with torch.inference_mode():
            rows, width = len(prompts), max(map(len, prompts))
            ids = torch.full((rows, width), self.pad_id, dtype=torch.long, device="cuda")
            mask = torch.zeros((rows, width), dtype=torch.long, device="cuda")
            for row, prompt in enumerate(prompts):
                ids[row, width - len(prompt):] = torch.tensor(prompt, dtype=torch.long, device="cuda")
                mask[row, width - len(prompt):] = 1
            positions = (mask.cumsum(dim=-1) - 1).clamp(min=0)
            past, tokens = self.forward(ids, mask, positions, None)
            return {"past": past, "mask": mask, "position": positions[:, -1:]}, tokens

    def decode(self, state, last):
        torch = self.torch
        with torch.inference_mode():
            ids = torch.tensor(last, dtype=torch.long, device="cuda").unsqueeze(1)
            mask = torch.cat([state["mask"], torch.ones((len(last), 1), dtype=torch.long, device="cuda")], dim=1)
            position = state["position"] + 1
            past, tokens = self.forward(ids, mask, position, state["past"])
            state.update(past=past, mask=mask, position=position)
            return state, tokens

    def token_text(self, token_id):
        # Token strings, not detokenized text: the benchmark measures timing, and a raw token
        # string is never empty, so the first token is always visible to the client.
        return self.tokenizer.convert_ids_to_tokens(token_id) or "?"

    def decode_text(self, token_ids):
        return self.tokenizer.decode(token_ids)

    def cached_tokens(self, state):
        return state["mask"].shape[0] * state["mask"].shape[1]

    def release(self, state):
        state.clear()


def self_test(backend, bundle_dir, batch_size, steps=32):
    """Batched, left-padded decoding must give the tokens each prompt gives alone.

    A padding or position bug produces different (usually garbage) tokens. BF16 batching
    can flip a near-tie late in a sequence, so the check is on the first 8 tokens of
    every prompt, and the overall match rate is printed. Also prints step timings."""
    from traffic import bundle
    rows = bundle.read_jsonl(bundle_dir / "chat.jsonl")
    rows = sorted(rows[:200], key=lambda row: row["prompt_len"])
    picks = [rows[round(i * (len(rows) - 1) / (batch_size - 1))] for i in range(batch_size)] if batch_size > 1 else rows[:1]
    prompts = [backend.tokenize(row["prompt"]) for row in picks]

    def run(batch):
        state, tokens = backend.prefill(batch)
        out = [[t] for t in tokens]
        began = time.perf_counter()
        for _ in range(steps - 1):
            state, tokens = backend.decode(state, tokens)
            for row, token in enumerate(tokens):
                out[row].append(token)
        step = (time.perf_counter() - began) / (steps - 1)
        backend.release(state)
        return out, step

    run(prompts[:1])  # warm-up
    batched, step = run(prompts)
    alone = [run([prompt])[0][0] for prompt in prompts]
    match = sum(a == b for x, y in zip(batched, alone) for a, b in zip(x, y)) / (len(prompts) * steps)
    heads_ok = all(x[:8] == y[:8] for x, y in zip(batched, alone))
    print(f"prompt lengths {[len(p) for p in prompts]}; batch {len(prompts)}: {1000 * step:.1f} ms per decode step")
    print(f"tokens matching single-prompt decoding: {100 * match:.1f}%; first 8 tokens all match: {heads_ok}")
    print("sample:", repr(backend.decode_text(batched[0])) if hasattr(backend, "decode_text") else batched[0][:8])
    print("SELF-TEST", "OK" if heads_ok and match >= 0.8 else "FAILED")
    return heads_ok and match >= 0.8


class Request:
    def __init__(self, ids, max_tokens, loop):
        self.ids, self.max_tokens, self.loop = ids, max_tokens, loop
        self.events = asyncio.Queue()

    def emit(self, kind, value):
        self.loop.call_soon_threadsafe(self.events.put_nowait, (kind, value))


class Engine:
    """One GPU thread serving static batches from a FIFO queue."""

    def __init__(self, backend, batch_size):
        self.backend, self.batch_size = backend, batch_size
        self.waiting = collections.deque()
        self.condition = threading.Condition()
        self.running = 0
        self.cached = 0
        threading.Thread(target=self.loop, daemon=True).start()

    def submit(self, request):
        with self.condition:
            self.waiting.append(request)
            self.condition.notify()

    def loop(self):
        while True:
            with self.condition:
                while not self.waiting:
                    self.condition.wait()
                batch = [self.waiting.popleft() for _ in range(min(self.batch_size, len(self.waiting)))]
                self.running = len(batch)
            try:
                self.serve(batch)
            except Exception as error:  # e.g. CUDA out of memory: fail this batch, keep serving
                for request in batch:
                    request.emit("error", f"{type(error).__name__}: {error}")
            finally:
                self.running = 0
                self.cached = 0

    def serve(self, batch):
        state, tokens = self.backend.prefill([request.ids for request in batch])
        self.cached = self.backend.cached_tokens(state)
        for row, request in enumerate(batch):
            request.emit("token", self.backend.token_text(tokens[row]))
            if request.max_tokens == 1:
                request.emit("done", 1)
        for step in range(1, max(request.max_tokens for request in batch)):
            state, tokens = self.backend.decode(state, tokens)  # every row decodes, finished or not
            self.cached = self.backend.cached_tokens(state)
            for row, request in enumerate(batch):
                if step < request.max_tokens:
                    request.emit("token", self.backend.token_text(tokens[row]))
                    if step == request.max_tokens - 1:
                        request.emit("done", request.max_tokens)
        self.backend.release(state)


class App:
    def __init__(self, engine, backend, model, max_context):
        self.engine, self.backend, self.model, self.max_context = engine, backend, model, max_context

    async def __call__(self, scope, receive, send):
        if scope["type"] == "lifespan":
            while True:
                message = await receive()
                if message["type"] == "lifespan.startup":
                    await send({"type": "lifespan.startup.complete"})
                elif message["type"] == "lifespan.shutdown":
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
        if path == "/v1/completions" and scope["method"] == "POST":
            await self.completion(bytes(body), send)
        elif path == "/metrics":
            await respond(send, 200, self.metrics().encode(), b"text/plain")
        elif path == "/health":
            await respond(send, 200, b"", b"text/plain")
        elif path == "/v1/models":
            await respond(send, 200, json.dumps({"object": "list", "data": [{"id": self.model}]}).encode(),
                          b"application/json")
        else:
            await respond(send, 404, b'{"error": "not supported by the Hugging Face baseline"}', b"application/json")

    def metrics(self):
        labels = f'model_name="{self.model}"'
        return "\n".join([
            f"vllm:num_requests_running{{{labels}}} {self.engine.running}",
            f"vllm:num_requests_waiting{{{labels}}} {len(self.engine.waiting)}",
            f"vllm:kv_cache_usage_perc{{{labels}}} {self.engine.cached / VLLM_KV_BUDGET_TOKENS:.6f}",
            f"vllm:num_preemptions_total{{{labels}}} 0",
            f"vllm:prefix_cache_queries_total{{{labels}}} 0",
            f"vllm:prefix_cache_hits_total{{{labels}}} 0",
        ]) + "\n"

    async def completion(self, raw, send):
        try:
            body = json.loads(raw)
            prompt, max_tokens = body["prompt"], int(body["max_tokens"])
            if not isinstance(prompt, str) or max_tokens < 1:
                raise ValueError("prompt must be a string and max_tokens at least 1")
            if body.get("temperature", 0) not in (0, 0.0):
                raise ValueError("only greedy decoding (temperature 0) is supported")
            if not body.get("stream"):
                raise ValueError("only streamed completions are supported")
            if body.get("model") not in (None, self.model):
                raise ValueError(f"this server only serves {self.model}")
            loop = asyncio.get_running_loop()
            ids = await loop.run_in_executor(None, self.backend.tokenize, prompt)
            if not ids or len(ids) + max_tokens > self.max_context:
                raise ValueError(f"prompt plus output exceeds {self.max_context} tokens")
        except (KeyError, TypeError, ValueError) as error:
            await respond(send, 400, json.dumps({"error": str(error)}).encode(), b"application/json")
            return
        request = Request(ids, max_tokens, loop)
        self.engine.submit(request)
        await send({"type": "http.response.start", "status": 200,
                    "headers": [(b"content-type", b"text/event-stream")]})
        created, produced = int(time.time()), 0
        try:
            while True:
                kind, value = await request.events.get()
                if kind == "token":
                    produced += 1
                    chunk = {"id": "cmpl-hf", "object": "text_completion", "created": created, "model": self.model,
                             "choices": [{"index": 0, "text": value, "finish_reason": None}]}
                elif kind == "done":
                    if (body.get("stream_options") or {}).get("include_usage"):
                        chunk = {"id": "cmpl-hf", "object": "text_completion", "created": created,
                                 "model": self.model, "choices": [],
                                 "usage": {"prompt_tokens": len(ids), "completion_tokens": produced,
                                           "total_tokens": len(ids) + produced}}
                        await sse(send, chunk)
                    break
                else:
                    chunk = {"error": value}
                    await sse(send, chunk)
                    break
                await sse(send, chunk)
            await send({"type": "http.response.body", "body": b"data: [DONE]\n\n", "more_body": False})
        except OSError:
            pass  # client went away; a static engine keeps computing the row anyway


async def sse(send, chunk):
    await send({"type": "http.response.body", "body": f"data: {json.dumps(chunk)}\n\n".encode(), "more_body": True})


async def respond(send, status, body, content_type):
    await send({"type": "http.response.start", "status": status,
                "headers": [(b"content-type", content_type), (b"content-length", str(len(body)).encode())]})
    await send({"type": "http.response.body", "body": body, "more_body": False})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bundle", type=Path, default=Path("traffic/data/shared-v1"),
                        help="the model and revision are read from the bundle manifest")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--port", type=int, default=8020)
    parser.add_argument("--fake", action="store_true", help="test backend without a GPU")
    parser.add_argument("--fake-step-ms", type=float, default=4.0, help="decode step time of the fake backend")
    parser.add_argument("--self-test", action="store_true",
                        help="check batched decoding against single-prompt decoding, print timings, and exit")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    from traffic import bundle
    manifest = bundle.verify(args.bundle)
    model = manifest["model"]
    backend = (FakeBackend(step_s=args.fake_step_ms / 1000) if args.fake
               else TransformersBackend(model, manifest["tokenizer_commit"]))
    if args.self_test:
        raise SystemExit(0 if self_test(backend, args.bundle, args.batch_size) else 1)
    engine = Engine(backend, args.batch_size)
    app = App(engine, backend, model, manifest["max_context"])
    print(f"Hugging Face baseline ready: {model}, static batch size {args.batch_size}, port {args.port}", flush=True)
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning", access_log=False, lifespan="on",
                timeout_keep_alive=600)


if __name__ == "__main__":
    main()
