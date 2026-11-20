"""Checks that run without a GPU: python -m unittest contbatching.test_contbatching -v"""
import asyncio
import json
import math
from pathlib import Path
import random
import socket
import subprocess
import sys
import time
import unittest

import httpx
from contbatching import benchmark
from prefixcaching.benchmark import percentile

BUNDLE = Path(__file__).resolve().parent.parent / "traffic" / "data" / "shared-v1"


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def start(module, *args):
    port = free_port()
    process = subprocess.Popen([sys.executable, "-m", module, "--port", str(port), *args],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    url = f"http://127.0.0.1:{port}"
    for _ in range(100):
        try:
            if httpx.get(url + ("/gate/stats" if "gate" in module else "/health"), timeout=1,
                         trust_env=False).status_code == 200:
                return process, url
        except httpx.HTTPError:
            time.sleep(0.1)
    process.kill()
    raise RuntimeError(f"{module} did not start")


class EarlyStopRule(unittest.TestCase):
    def test_known_sizes(self):
        self.assertEqual(benchmark.guaranteed_fail_count(1000), 11)
        self.assertEqual(benchmark.guaranteed_fail_count(1002), 12)
        self.assertEqual(benchmark.guaranteed_fail_count(200), 3)

    def test_threshold_forces_failure_and_one_less_does_not(self):
        rng = random.Random(0)
        for n in (30, 200, 1000, 1002):
            k = benchmark.guaranteed_fail_count(n)
            for _ in range(200):
                fast = [rng.uniform(0, 2) for _ in range(n - k)]
                slow = [2 + rng.uniform(1e-6, 50) for _ in range(k)]
                self.assertGreater(percentile(fast + slow, 99), 2)
            # With one fewer slow request the trial can still pass, so stopping earlier would be wrong.
            values = [0.1] * (n - k + 1) + [2.001] * (k - 1)
            self.assertLessEqual(percentile(values, 99), 2)


class Schedules(unittest.TestCase):
    def test_rescaled_schedule_matches_frozen_rates(self):
        for workload in ("chat", "agent"):
            for rate in (0.5, 2, 4, 8):
                _, _, frozen, derived = benchmark.load_schedule(BUNDLE, workload, rate)
                self.assertFalse(derived)
                _, _, base, _ = benchmark.load_schedule(BUNDLE, workload, 1.0)
                rescaled = [t / rate for t in base]
                self.assertEqual(len(frozen), len(rescaled))
                self.assertLess(max(abs(a - b) for a, b in zip(frozen, rescaled)), 1e-6)

    def test_off_grid_rate_and_subset(self):
        _, units, starts, derived = benchmark.load_schedule(BUNDLE, "chat", 0.25, max_units=200)
        self.assertTrue(derived)
        self.assertEqual((len(units), len(starts)), (200, 200))


class ReplayEquivalence(unittest.TestCase):
    """replay_with_stop must schedule exactly like the team's traffic.replay.replay."""

    def run_both(self, workload, units, starts):
        from traffic import replay as team

        async def send(row):
            await asyncio.sleep(0.002 * (1 + row["out_len"] % 3))
            return {"ok": True}

        async def both():
            a, _ = await team.replay(units, starts, workload, send)
            b, _ = await benchmark.replay_with_stop(units, starts, workload, send, asyncio.Event())
            return a, b
        return asyncio.run(both())

    def check(self, a, b):
        self.assertEqual([r["request_id"] for r in a], [r["request_id"] for r in b])
        self.assertEqual([r["error"] for r in a], [r["error"] for r in b])
        self.assertEqual(set(a[0]), set(b[0]))
        for x, y in zip(a, b):
            self.assertAlmostEqual(x["scheduled_s"], y["scheduled_s"], delta=0.03)

    def test_chat(self):
        _, units, starts, _ = benchmark.load_schedule(BUNDLE, "chat", 8.0, max_units=40)
        self.check(*self.run_both("chat", units, [s / 10 for s in starts]))

    def test_agent(self):
        _, units, starts, _ = benchmark.load_schedule(BUNDLE, "agent", 8.0, max_units=6)
        units = [[{**row, "tool_delay_s": row["tool_delay_s"] / 10} for row in session] for session in units]
        self.check(*self.run_both("agent", units, [s / 10 for s in starts]))

    def test_stop_ends_waiting_sessions_at_once(self):
        _, units, starts, _ = benchmark.load_schedule(BUNDLE, "chat", 0.5, max_units=20)

        async def run():
            stop = asyncio.Event()

            async def send(row):
                if stop.is_set():
                    raise benchmark.TrialAborted("not sent")
                return {}
            asyncio.get_running_loop().call_later(0.2, stop.set)
            return await benchmark.replay_with_stop(units, starts, "chat", send, stop)
        results, wall = asyncio.run(run())
        self.assertLess(wall, 2)  # the schedule itself spans about 40 s
        self.assertEqual(len(results), 20)
        self.assertTrue(any(r["error"] for r in results))


class GateSemantics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mock, cls.mock_url = start("contbatching.mock_vllm")

    @classmethod
    def tearDownClass(cls):
        cls.mock.kill()
        cls.mock.wait()

    def burst(self, policy, batch_size, lengths):
        gate, url = start("contbatching.gate", "--upstream", self.mock_url, "--policy", policy,
                          "--batch-size", str(batch_size))
        try:
            async def one(http, n):
                body = {"model": "mock", "prompt": "x " * 50, "max_tokens": n, "stream": True,
                        "stream_options": {"include_usage": True}}
                async with http.stream("POST", url + "/v1/completions", json=body) as r:
                    lines = [line async for line in r.aiter_lines() if '"usage"' in line]
                return json.loads(lines[0][5:])["usage"]["completion_tokens"]

            async def run():
                async with httpx.AsyncClient(timeout=60, trust_env=False) as http:
                    got = await asyncio.gather(*(one(http, n) for n in lengths))
                    return got, (await http.get(url + "/gate/stats")).json()
            return asyncio.run(run())
        finally:
            gate.kill()
            gate.wait()

    def test_static_batches_never_overlap(self):
        lengths = [5, 60, 10, 120, 20, 30, 40, 60, 5, 80, 15]
        got, stats = self.burst("static", 4, lengths)
        self.assertEqual(got, lengths)
        batches = stats["batches"]
        self.assertTrue(all(b["size"] <= 4 for b in batches))
        self.assertEqual(sum(b["size"] for b in batches), len(lengths))
        for earlier, later in zip(batches, batches[1:]):
            self.assertGreaterEqual(later["dispatched_s"], earlier["finished_s"] - 1e-6)

    def test_passthrough_forwards_immediately(self):
        lengths = [5, 60, 10, 120]
        got, stats = self.burst("passthrough", 4, lengths)
        self.assertEqual(got, lengths)
        self.assertEqual(stats["batches"], [])
        self.assertTrue(all(r["dispatched_s"] == r["enqueued_s"] for r in stats["requests"]))

    def test_dropped_upstream_connection_is_retried_once(self):
        """A connection that closes before any response (the keep-alive race) is retried once."""
        body = b'data: {"choices": [{"text": "hi"}]}\n\ndata: [DONE]\n\n'
        reply = (b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ncontent-length: "
                 + str(len(body)).encode() + b"\r\n\r\n" + body)

        def run(drops):
            upstream_port = free_port()
            gate, url = start("contbatching.gate", "--upstream", f"http://127.0.0.1:{upstream_port}",
                              "--policy", "static", "--batch-size", "4")
            seen = []

            async def handle(reader, writer):
                await reader.readuntil(b"\r\n\r\n")
                seen.append(1)
                if len(seen) > drops:
                    writer.write(reply)
                    await writer.drain()
                writer.close()

            async def main():
                server = await asyncio.start_server(handle, "127.0.0.1", upstream_port)
                async with server, httpx.AsyncClient(timeout=30, trust_env=False) as http:
                    r = await http.post(url + "/v1/completions", json={"prompt": "x", "max_tokens": 1})
                    stats = (await http.get(url + "/gate/stats")).json()
                    return r.status_code, r.content, stats["upstream_retries"]
            try:
                return asyncio.run(main()), len(seen)
            finally:
                gate.kill()
                gate.wait()

        (status, content, retries), attempts = run(drops=1)
        self.assertEqual((status, content, retries, attempts), (200, body, 1, 2))
        (status, _, retries), attempts = run(drops=5)
        self.assertEqual((status, retries, attempts), (502, 1, 2))  # one retry only, then a real error


class HuggingFaceBaseline(unittest.TestCase):
    """The static engine, its API and an hf-mode sweep, with the fake backend (no GPU)."""

    def test_engine_serves_strict_static_batches_with_padding(self):
        from contbatching import hf_server

        class Counting(hf_server.FakeBackend):
            decodes = 0

            def decode(self, state, last):
                Counting.decodes += 1
                return super().decode(state, last)

        lengths = [5, 60, 10, 120, 20, 1, 40, 60, 5]

        async def run():
            loop = asyncio.get_running_loop()
            engine = hf_server.Engine(Counting(step_s=0.001, step_s_per_row=0), batch_size=4)
            requests = [hf_server.Request([0] * 10, n, loop) for n in lengths]
            for request in requests:
                engine.submit(request)

            async def collect(request):
                times, tokens = [], 0
                while True:
                    kind, _ = await request.events.get()
                    times.append(loop.time())
                    if kind == "token":
                        tokens += 1
                    else:
                        self.assertEqual(kind, "done")
                        return tokens, times[0], times[-1]
            return await asyncio.gather(*map(collect, requests))

        results = asyncio.run(run())
        self.assertEqual([tokens for tokens, _, _ in results], lengths)
        batches = [range(0, 4), range(4, 8), range(8, 9)]
        for earlier, later in zip(batches, batches[1:]):
            batch_end = max(results[i][2] for i in earlier)
            self.assertGreaterEqual(min(results[i][1] for i in later), batch_end)
        # Every row decodes until the longest request in its batch is done.
        self.assertEqual(Counting.decodes, sum(max(lengths[i] for i in b) - 1 for b in batches))

    def test_api_matches_what_the_benchmark_expects(self):
        server, url = start("contbatching.hf_server", "--fake", "--bundle", str(BUNDLE), "--batch-size", "2")
        try:
            row = {"prompt": "hello " * 40, "out_len": 7}
            model = json.loads((BUNDLE / "manifest.json").read_text())["model"]

            async def run():
                async with httpx.AsyncClient(timeout=30, trust_env=False) as http:
                    first = []
                    got = await benchmark.completion(http, url, model, row, first.append)
                    bad = await http.post(url + "/v1/completions", json={**row, "prompt": row["prompt"],
                                          "max_tokens": 7, "temperature": 0.7, "stream": True})
                    metrics = benchmark.parse_metrics((await http.get(url + "/metrics")).text)
                    return got, first, bad.status_code, metrics
            got, first, bad_status, metrics = asyncio.run(run())
            self.assertEqual(len(first), 1)
            self.assertEqual(bad_status, 400)
            self.assertEqual(metrics["running"], 0)
            self.assertIn("kv_usage", metrics)
        finally:
            server.kill()
            server.wait()

    def test_hf_sweep_and_report(self):
        import tempfile
        server, url = start("contbatching.hf_server", "--fake", "--fake-step-ms", "0.5", "--bundle", str(BUNDLE),
                            "--batch-size", "4")
        try:
            with tempfile.TemporaryDirectory() as tmp:
                command = [sys.executable, "-m", "contbatching.benchmark", "--bundle", str(BUNDLE),
                           "--workload", "chat", "--mode", "hf", "--batch-size", "4", "--base-url", url,
                           "--prefix-cache", "off", "--hourly-price", "0.71", "--max-units", "24",
                           "--rates", "2", "--min-rate", "2", "--bisect", "0", "--no-early-stop", "--out", tmp]
                subprocess.run(command, check=True, capture_output=True, timeout=300)
                folder = Path(tmp) / "chat" / "hf-b4" / "repeat0"
                trial = json.loads((folder / "rate-2.json").read_text())
                self.assertEqual(trial["summary"]["successful_requests"], 24)
                report = subprocess.run([sys.executable, "-m", "contbatching.report", tmp, "--bundle", str(BUNDLE)],
                                        check=True, capture_output=True, text=True, timeout=120)
                stats = json.loads(report.stdout)["workloads"]["chat"]["configs"]["hf-b4"]["statistics"]
                self.assertIn("full_load", stats)
                self.assertGreater(stats["full_load"]["out_tokens_per_s"]["mean"], 0)
        finally:
            server.kill()
            server.wait()


if __name__ == "__main__":
    unittest.main()
