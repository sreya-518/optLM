"""Contract checks for immutable bundles and open/closed loop burst replay."""
import asyncio
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import httpx
from traffic import bundle, replay
import test_prepare


class BundleTests(unittest.TestCase):
    def test_digest_without_python311_file_digest(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "payload"
            with patch.object(hashlib, "file_digest", side_effect=AssertionError("Python 3.11 API"), create=True):
                for payload in (b"", b"abc", b"x" * (1024 * 1024 + 1)):
                    path.write_bytes(payload)
                    self.assertEqual(bundle.digest(path), hashlib.sha256(payload).hexdigest())

    def fixture(self, directory):
        preparation = test_prepare.PipelineTests()
        preparation.setUp()
        chat, _ = __import__("prepare").chat_rows(
            [preparation.conversation("c1"), preparation.conversation("c2")],
            preparation.tokenizer, 2, 10000)
        agent = preparation.session()["rows"]
        source = directory / "source"
        source.mkdir()
        for name, rows in (("chat", chat), ("agent", agent)):
            (source / f"{name}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
            metadata = {"model": "meta-llama/Llama-3.1-8B-Instruct", "tokenizer_commit": "fixed",
                        "max_context": 10000, "requests": len(rows), "sessions": 1}
            (source / f"{name}.manifest.json").write_text(json.dumps(metadata))
        trace = directory / "trace.csv"
        trace.write_text("Timestamp,Model\n100,x\n100,x\n101,x\n104,x\n105,x\n110,x\n")
        return source, trace

    def test_gap_scaling_preserves_bursts_ties_and_mean_rate(self):
        self.assertEqual(bundle.arrivals([10, 10, 12, 18], 3, 0.5), [0, 1.5, 6])
        self.assertEqual(bundle.arrivals([10, 10, 12, 18], 3, 2), [0, 0.375, 1.5])
        for window, count, rate in [([0, 0], 1, 1), ([0, 1], 2, 1),
                                    ([0, 1], 1, 0), ([0, 1], 1, float("nan")),
                                    ([1, 0], 1, 1)]:
            with self.assertRaises(ValueError):
                bundle.arrivals(window, count, rate)

    def test_rebuild_is_byte_identical_and_tampering_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            source, trace = self.fixture(directory)
            first, second = directory / "first", directory / "second"
            one = bundle.build(source, trace, first, offset=1)
            two = bundle.build(source, trace, second, offset=1)
            self.assertEqual(one["bundle_id"], two["bundle_id"])
            for path in first.iterdir():
                self.assertEqual(path.read_bytes(), (second / path.name).read_bytes())
            manifest, sessions, starts = bundle.load(first, "agent", 0.5)
            self.assertEqual(len(sessions), len(starts))
            self.assertEqual(manifest["units"]["agent"], "sessions/s")
            with self.assertRaises(ValueError):
                bundle.load(first, "chat", 3)
            (first / "chat.jsonl").write_text("changed")
            with self.assertRaisesRegex(ValueError, "checksum"):
                bundle.verify(first)
            with self.assertRaisesRegex(ValueError, "exists"):
                bundle.build(source, trace, second)

    def test_seeded_window_and_validation(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            source, trace = self.fixture(directory)
            one = bundle.build(source, trace, directory / "a", seed=12)
            two = bundle.build(source, trace, directory / "b", seed=12)
            self.assertEqual(one, two)
            rows = bundle.read_jsonl(source / "agent.jsonl")
            rows[1]["step"] = 3
            with self.assertRaisesRegex(ValueError, "contiguous"):
                bundle.validate(rows, "agent", 10000)
            trace.write_text("Timestamp\nnan\n")
            with self.assertRaises(ValueError):
                bundle.trace_times(trace)

    def test_cli_run_uses_bursty_schedules_without_source_access(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            source, trace = self.fixture(directory)
            bundle.build(source, trace, directory / "frozen", rates=[100000], offset=1)

            def response(request):
                body = json.loads(request.content)
                self.assertFalse(body["add_special_tokens"])
                self.assertEqual(body["min_tokens"], body["max_tokens"])
                return httpx.Response(200, text='data: {"choices":[{"text":"answer"}]}\n\n'
                                      'data: [DONE]\n\n')

            original = httpx.AsyncClient
            with patch("httpx.AsyncClient", side_effect=lambda **kw: original(
                    transport=httpx.MockTransport(response), **kw)):
                for workload in ("chat", "agent"):
                    result = asyncio.run(replay.run(directory / "frozen", workload, 100000, "http://test"))
                    self.assertEqual(result["errors"], 0)
                    self.assertEqual(result["planned_requests"], result["sent_requests"])


class ReplayTests(unittest.IsolatedAsyncioTestCase):
    async def test_chat_is_open_loop_and_agent_waits_for_response_and_tool(self):
        in_flight, peak = 0, 0

        async def send(row):
            nonlocal in_flight, peak
            in_flight += 1
            peak = max(peak, in_flight)
            await asyncio.sleep(0.01)
            in_flight -= 1
            return {}

        rows = [{"source_id": f"c{i}", "out_len": 1} for i in range(3)]
        results, _ = await replay.replay(rows, [0, 0, 0.002], "chat", send)
        self.assertEqual(peak, 3)
        self.assertEqual([r["request_id"] for r in results], ["c0", "c1", "c2"])
        session = [{"session_id": "a", "step": i, "out_len": 1,
                    "tool_delay_s": 0.01 if i == 0 else 0} for i in range(2)]
        peak = 0
        results, _ = await replay.replay([session], [0], "agent", send)
        self.assertEqual(peak, 1)
        self.assertGreaterEqual(results[1]["started_s"], results[0]["ended_s"] + 0.01)

    async def test_failed_agent_does_not_send_dependent_steps(self):
        calls = []

        async def fail(row):
            calls.append(row["step"])
            raise RuntimeError("server failed")

        rows = [{"session_id": "a", "step": i, "out_len": 1, "tool_delay_s": 0} for i in range(2)]
        results, _ = await replay.replay([rows], [0], "agent", fail)
        self.assertEqual(calls, [0])
        self.assertEqual(results[0]["error"], "server failed")

    async def test_incomplete_stream_and_wrong_output_length_fail(self):
        for payload in ['data: {"choices":[{"text":"x"}]}\n\n',
                        'data: {"choices":[{"text":"x"}],"usage":{"completion_tokens":3}}\n\n'
                        'data: [DONE]\n\n']:
            async with httpx.AsyncClient(transport=httpx.MockTransport(
                    lambda request: httpx.Response(200, text=payload))) as http:
                with self.assertRaises(ValueError):
                    await replay.completion(http, "http://test", "llama", {"prompt": "test", "out_len": 2})


if __name__ == "__main__":
    unittest.main()
