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


if __name__ == "__main__":
    unittest.main()
