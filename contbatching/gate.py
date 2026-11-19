"""Admission gate for the continuous-batching ablation.

The gate sits between the traffic replay client and vLLM. Every configuration
receives the identical offered workload (the frozen prompts, output lengths and
arrival times); only the gate's admission rule changes:

  passthrough  Forward each request as soon as it arrives. vLLM's own
               continuous (iteration-level) batching decides what runs.
  static       Request-level (static) batching. When the server is idle, the
               gate dispatches up to B queued requests together and admits
               nothing new until every request in that batch has finished.

vLLM runs with identical settings in both modes (kernels, PagedAttention, KV
budget, prefix cache), so the comparison isolates scheduling granularity. It
does not reproduce the padding or memory reservation of a real static engine;
the Hugging Face baseline covers that. Queueing delay inside the gate is part
of the measured time to first token, because it is the cost static batching
imposes on users.

Run:
    python -m contbatching.gate --upstream http://127.0.0.1:8012 --port 8013 \
        --policy static --batch-size 16
"""
import argparse
import asyncio
import collections
import json
import sys
import time

import httpx
import uvicorn

POLICIES = ("passthrough", "static")
# vLLM's HTTP server closes idle keep-alive connections after 5 s, which is also httpx's
# default expiry. Reusing a connection at that moment loses the request, so the gate
# drops idle connections well before the server does.
KEEPALIVE_EXPIRY_S = 1.0


class Ticket:
    """One request waiting in, or passing through, the gate."""

    def __init__(self, index, enqueued_s):
        self.index = index
        self.enqueued_s = enqueued_s
        self.dispatched_s = None
        self.finished_s = None
        self.batch = None
        self.cancelled = False
        self.go = asyncio.Event()
        self.done = asyncio.Event()

    def record(self):
        return {"index": self.index, "batch": self.batch, "enqueued_s": self.enqueued_s,
                "dispatched_s": self.dispatched_s, "finished_s": self.finished_s,
                "cancelled": self.cancelled}


class Gate:
    def __init__(self, upstream, policy, batch_size):
        if policy not in POLICIES:
            raise ValueError(f"policy must be one of {POLICIES}")
        if policy == "static" and batch_size < 1:
            raise ValueError("static batching needs a positive batch size")
        self.upstream = upstream.rstrip("/")
        self.policy = policy
        self.batch_size = batch_size
        self.origin = time.monotonic()
        self.queue = collections.deque()
        self.tickets = []
        self.batches = []
        self.active = 0
        self.upstream_retries = 0
        self.http = None
        self.wakeup = None
        self.dispatcher = None

    def now(self):
        return time.monotonic() - self.origin

    # ----------------------------------------------------------------- lifecycle
    async def startup(self):
        limits = httpx.Limits(max_connections=None, max_keepalive_connections=None,
                              keepalive_expiry=KEEPALIVE_EXPIRY_S)
        self.http = httpx.AsyncClient(limits=limits, timeout=None, trust_env=False)
        self.wakeup = asyncio.Event()
        if self.policy == "static":
            self.dispatcher = asyncio.create_task(self.dispatch_loop())

    async def shutdown(self):
        if self.dispatcher is not None:
            self.dispatcher.cancel()
            await asyncio.gather(self.dispatcher, return_exceptions=True)
        await self.http.aclose()

    # ---------------------------------------------------------- static batching
    async def dispatch_loop(self):
        """Dispatch up to B queued requests, then wait for all of them to finish."""
        while True:
            while not self.queue:
                self.wakeup.clear()
                await self.wakeup.wait()
            batch = [self.queue.popleft() for _ in range(min(self.batch_size, len(self.queue)))]
            record = {"index": len(self.batches), "size": len(batch), "dispatched_s": self.now(),
                      "finished_s": None, "queued_after": len(self.queue)}
            self.batches.append(record)
            for ticket in batch:
                ticket.batch = record["index"]
                ticket.dispatched_s = record["dispatched_s"]
                ticket.go.set()
            await asyncio.gather(*(ticket.done.wait() for ticket in batch))
            record["finished_s"] = self.now()

    # ------------------------------------------------------------------- ASGI
    async def __call__(self, scope, receive, send):
        if scope["type"] == "lifespan":
            while True:
                message = await receive()
                if message["type"] == "lifespan.startup":
                    await self.startup()
                    await send({"type": "lifespan.startup.complete"})
                elif message["type"] == "lifespan.shutdown":
                    await self.shutdown()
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
        path, method = scope["path"], scope["method"]
        if path == "/gate/stats" and method == "GET":
            await respond(send, 200, json.dumps(self.stats()).encode(), b"application/json")
        elif path == "/gate/reset" and method == "POST":
            if self.queue or self.active:
                await respond(send, 409, b'{"error": "gate is busy"}', b"application/json")
            else:
                self.tickets.clear()
                self.batches.clear()
                self.upstream_retries = 0
                self.origin = time.monotonic()
                await respond(send, 200, b"true", b"application/json")
        elif path == "/v1/completions" and method == "POST":
            await self.completion(receive, send, bytes(body))
        else:
            await self.forward(scope, send, bytes(body))

    def stats(self):
        return {"policy": self.policy, "batch_size": self.batch_size if self.policy == "static" else None,
                "queued": len(self.queue), "active": self.active, "upstream_retries": self.upstream_retries,
                "batches": self.batches, "requests": [t.record() for t in self.tickets]}

    async def completion(self, receive, send, body):
        ticket = Ticket(len(self.tickets), self.now())
        self.tickets.append(ticket)
        self.active += 1
        disconnected = asyncio.Event()

        async def watch():
            while True:
                message = await receive()
                if message["type"] == "http.disconnect":
                    disconnected.set()
                    return

        watcher = asyncio.create_task(watch())
        try:
            if self.policy == "passthrough":
                ticket.dispatched_s = ticket.enqueued_s
                ticket.go.set()
            else:
                self.queue.append(ticket)
                self.wakeup.set()
            if not await first_of(ticket.go.wait(), disconnected.wait()):
                ticket.cancelled = True  # client left while queued
                try:
                    self.queue.remove(ticket)
                except ValueError:
                    pass
                return
            if not await first_of(self.stream(ticket, body, send), disconnected.wait()):
                ticket.cancelled = True  # client left mid-stream; upstream request is closed
        finally:
            watcher.cancel()
            ticket.finished_s = self.now()
            self.active -= 1
            ticket.done.set()

    async def stream(self, ticket, body, send):
        started = False
        for attempt in (1, 2):
            try:
                async with self.http.stream("POST", self.upstream + "/v1/completions", content=body,
                                            headers={"content-type": "application/json"}) as upstream:
                    content_type = upstream.headers.get("content-type", "text/event-stream").encode()
                    await send({"type": "http.response.start", "status": upstream.status_code,
                                "headers": [(b"content-type", content_type)]})
                    started = True
                    async for chunk in upstream.aiter_raw():
                        if chunk:
                            await send({"type": "http.response.body", "body": chunk, "more_body": True})
                    await send({"type": "http.response.body", "body": b"", "more_body": False})
                return
            except httpx.HTTPError as error:
                print(f"{time.strftime('%H:%M:%S')} request {ticket.index} attempt {attempt}: "
                      f"{type(error).__name__}: {error}", file=sys.stderr, flush=True)
                if started:
                    raise
                # Nothing reached the client yet, so one retry on a fresh connection is safe;
                # a connection that broke before any response means vLLM never served it.
                if attempt == 1 and isinstance(error, httpx.TransportError):
                    self.upstream_retries += 1
                    continue
                message = json.dumps({"error": f"gate could not reach upstream: {error}"}).encode()
                await respond(send, 502, message, b"application/json")
                return

    async def forward(self, scope, send, body):
        """Pass any other route (metrics, health, cache reset, models) straight through."""
        url = self.upstream + scope["path"]
        if scope.get("query_string"):
            url += "?" + scope["query_string"].decode()
        headers = {k.decode(): v.decode() for k, v in scope["headers"] if k.lower() == b"content-type"}
        try:
            response = await self.http.request(scope["method"], url, content=body or None,
                                               headers=headers, timeout=60)
        except httpx.HTTPError as error:
            await respond(send, 502, json.dumps({"error": str(error)}).encode(), b"application/json")
            return
        content_type = response.headers.get("content-type", "application/octet-stream").encode()
        await respond(send, response.status_code, response.content, content_type)


async def first_of(main, other):
    """Await `main` unless `other` finishes first. Returns True if `main` finished."""
    main_task, other_task = asyncio.ensure_future(main), asyncio.ensure_future(other)
    try:
        done, _ = await asyncio.wait({main_task, other_task}, return_when=asyncio.FIRST_COMPLETED)
        if main_task in done:
            main_task.result()
            return True
        return False
    finally:
        for task in (main_task, other_task):
            if not task.done():
                task.cancel()
        await asyncio.gather(main_task, other_task, return_exceptions=True)


async def respond(send, status, body, content_type):
    await send({"type": "http.response.start", "status": status,
                "headers": [(b"content-type", content_type), (b"content-length", str(len(body)).encode())]})
    await send({"type": "http.response.body", "body": body, "more_body": False})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--upstream", required=True, help="vLLM (or other) server base URL")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8013)
    parser.add_argument("--policy", choices=POLICIES, required=True)
    parser.add_argument("--batch-size", type=int, default=16, help="static batch size B")
    args = parser.parse_args()
    gate = Gate(args.upstream, args.policy, args.batch_size)
    uvicorn.run(gate, host=args.host, port=args.port, log_level="warning", access_log=False,
                lifespan="on", timeout_keep_alive=600)


if __name__ == "__main__":
    main()
