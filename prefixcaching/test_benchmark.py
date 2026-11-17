"""Offline checks for the real benchmark orchestration and calculations."""
import argparse
from contextlib import contextmanager
import json
import sys
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import httpx
from prefixcaching import benchmark
from traffic import bundle


def metrics(requests=0, hits=True):
    return (f'vllm:prefix_cache_hits_total{{model_name="llama"}} {requests if hits else 0}\n'
            f'vllm:prefix_cache_queries_total{{model_name="llama"}} {requests * 2}\n'
            'vllm:kv_cache_usage_perc 0.25\nvllm:num_requests_running 1\n'
            'vllm:num_preemptions_total 0\n')


class Calculations(unittest.TestCase):
    def test_cli_defaults_to_shared_kv_budget(self):
        argv = ["benchmark.py", "run", "--bundle", "unused", "--workload", "chat",
                "--rate", "1", "--hourly-price", "10", "--out", "unused"]
        with patch.object(sys, "argv", argv), patch.object(benchmark, "run") as run:
            benchmark.main()
        self.assertEqual(run.call_args.args[0].kv_cache_bytes, 26112 * 128 * 1024)

    def test_metrics_and_command_isolate_only_prefix_caching(self):
        parsed = benchmark.parse_metrics(metrics(4))
        self.assertEqual(parsed["hits"], 4)
        self.assertEqual(parsed["queries"], 8)
        self.assertEqual(parsed["kv_usage"], 0.25)
        manifest = {"model": "llama", "tokenizer_commit": "fixed", "max_context": 8192}
        on = benchmark.server_command(manifest, True, 8012, 123456)
        off = benchmark.server_command(manifest, False, 8012, 123456)
        self.assertEqual(on[:-1], off[:-1])
        self.assertEqual(on[-1], "--enable-prefix-caching")
        self.assertEqual(off[-1], "--no-enable-prefix-caching")
        self.assertIn("123456", on)
        with self.assertRaises(ValueError):
            benchmark.parse_metrics("unrelated_metric 1\n")

    def test_cost_slo_and_failed_requests(self):
        results = [{"error": None, "lateness_s": 0, "response":
                    {"ttft_s": 1, "tpot_s": 0.05, "output_tokens": 100}} for _ in range(2)]
        summary = benchmark.summarize_trial(results, 2, 2, 3.6)
        self.assertTrue(summary["meets_slo"])
        self.assertEqual(summary["out_tokens_per_s"], 100)
        self.assertEqual(summary["usd_per_million_output_tokens"], 10)
        self.assertEqual(summary["usd_per_1000_requests"], 1)
        summary = benchmark.summarize_trial(results, 2, 3, 3.6)
        self.assertFalse(summary["meets_slo"])
        self.assertIsNone(summary["usd_per_million_output_tokens"])
        results[0]["response"]["ttft_s"] = 3
        self.assertFalse(benchmark.summarize_trial(results, 2, 2, 3.6)["meets_slo"])

    def test_server_cleanup_even_if_startup_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            process = MagicMock(pid=999999)
            process.poll.return_value = 1
            with patch.object(benchmark.subprocess, "Popen", return_value=process), \
                    patch.object(benchmark.socket, "socket"), \
                    patch.object(benchmark.os, "killpg") as kill:
                with self.assertRaisesRegex(RuntimeError, "vLLM exited"):
                    with benchmark.server(["vllm"], Path(directory) / "log", 0):
                        self.fail("startup should fail")
                kill.assert_called_once()
                process.wait.assert_called_once()

    def test_report_requires_complete_sweeps_and_keeps_repeats_separate(self):
        protocol = {"rates": [1, 2]}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for repeat in range(3):
                for cache in ("off", "on"):
                    for rate in (1, 2):
                        trial = {"protocol": protocol, "protocol_id": bundle.identity(protocol),
                                 "workload": "chat", "repeat": repeat, "cache": cache, "rate": rate,
                                 "summary": {"meets_slo": cache == "on" or rate == 1,
                                             "out_tokens_per_s": 100,
                                             "usd_per_million_output_tokens": 2 if cache == "on" else 3,
                                             "usd_per_1000_requests": 1}}
                        (root / f"trial-{repeat}-{cache}-{rate}.json").write_text(json.dumps(trial))
            report = benchmark.report(root, 3)["workloads"]["chat"]
            self.assertAlmostEqual(report["cost_saving_fraction"], 1 / 3)
            self.assertTrue(report["on"]["capacity_by_repeat"][0]["at_grid_ceiling"])
            self.assertEqual(report["off"]["capacity_by_repeat"][0]["rate"], 1)
            (root / "trial-2-off-2.json").unlink()
            report = benchmark.report(root, 3)["workloads"]["chat"]
            self.assertEqual(report["off"]["missing_repeats"], [2])
            self.assertIsNone(report["cost_saving_fraction"])

    def test_run_alternates_cache_order_and_saves_protocol_and_trials(self):
        manifest = {"bundle_id": "fixed", "model": "llama", "tokenizer_commit": "commit",
                    "max_context": 8192, "rates": [1], "units": {"chat": "requests/s"}}
        commands = []

        @contextmanager
        def start(command, log_path, port):
            commands.append(command)
            yield "http://test"

        async def measure(*args):
            return {"summary": {"errors": 0, "metric_errors": []}, "requests": []}

        with tempfile.TemporaryDirectory() as directory:
            args = argparse.Namespace(bundle=Path("unused"), workload="chat", rate=1, repeat=1,
                kv_cache_bytes=2147483648, hourly_price=1, port=8012, out=Path(directory) / "results")
            gpu = MagicMock(stdout="NVIDIA L4, 23034 MiB, 580\n")
            with (patch.object(benchmark.bundle, "load", return_value=(manifest, [], [])),
                  patch.object(benchmark.subprocess, "run", return_value=gpu),
                  patch.object(benchmark, "version", return_value="pinned"),
                  patch.object(benchmark, "server", start),
                  patch.object(benchmark, "measure", measure), patch("builtins.print")):
                benchmark.run(args)
            self.assertEqual([c[-1] for c in commands], ["--enable-prefix-caching", "--no-enable-prefix-caching"])
            on = json.loads((args.out / "trial-on.json").read_text())
            off = json.loads((args.out / "trial-off.json").read_text())
            self.assertEqual(on["protocol_id"], off["protocol_id"])
            self.assertEqual(on["repeat"], 1)
            self.assertTrue((args.out / "protocol.json").exists())
            progress = (args.out / "progress.log").read_text()
            self.assertIn("Phase 1/2: prefix caching on", progress)
            self.assertIn("Phase 2/2: prefix caching off", progress)
            self.assertIn("Benchmark finished; both trial results saved", progress)


class Measurement(unittest.IsolatedAsyncioTestCase):
    async def test_warmup_reset_metrics_and_both_workloads(self):
        original = httpx.AsyncClient
        for cache in (False, True):
            for workload in ("chat", "agent"):
                state = {"requests": 0, "reset": 0, "scrapes": 0}

                def respond(request):
                    if request.url.path == "/metrics":
                        state["scrapes"] += 1
                        return httpx.Response(200, text=metrics(state["requests"], cache))
                    if request.url.path == "/reset_prefix_cache":
                        self.assertEqual(state["requests"], 20)
                        state["reset"] += 1
                        return httpx.Response(200)
                    body = json.loads(request.content)
                    self.assertFalse(body["add_special_tokens"])
                    self.assertEqual(body["max_tokens"], body["min_tokens"])
                    state["requests"] += 1
                    return httpx.Response(200, text='data: ' + json.dumps({"choices": [{"text": "hi"}],
                        "usage": {"completion_tokens": body["max_tokens"]}}) + '\n\ndata: [DONE]\n\n')

                row = {"prompt": "hello", "out_len": 2, "source_id": "c1",
                       "session_id": "a", "step": 0, "tool_delay_s": 0}
                units = [row] if workload == "chat" else [[row]]
                with (patch.object(httpx, "AsyncClient", side_effect=lambda **kw: original(
                        transport=httpx.MockTransport(respond), **kw)),
                      patch.object(benchmark, "PROGRESS_INTERVAL_S", 0.05),
                      self.assertLogs(benchmark.logger, level="INFO") as logs):
                    trial = await benchmark.measure("http://test", {"model": "llama"}, units,
                                                    [0.6], workload, cache, 1)
                self.assertEqual(state["requests"], 21)
                self.assertTrue(any("Replay progress: finished 0/1 requests; sent 0; active 0; errors 0"
                                    in message for message in logs.output))
                self.assertTrue(any("Measured replay finished: 1/1 requests; errors 0"
                                    in message for message in logs.output))
                self.assertGreaterEqual(state["scrapes"], 4)
                self.assertEqual(state["reset"], int(cache))
                self.assertEqual(trial["summary"]["successful_requests"], 1)
                self.assertTrue(trial["summary"]["meets_slo"])
                self.assertEqual(trial["summary"]["prefix_cache_hit_rate"], 0.5 if cache else 0)

    async def test_missing_usage_and_metrics_failures_cannot_pass_slo(self):
        original = httpx.AsyncClient
        state = {"scrapes": 0}

        def respond(request):
            if request.url.path == "/metrics":
                state["scrapes"] += 1
                return httpx.Response(200, text=metrics()) if state["scrapes"] == 1 else httpx.Response(500)
            return httpx.Response(200, text='data: {"choices":[{"text":"hi"}]}\n\ndata: [DONE]\n\n')

        with patch.object(httpx, "AsyncClient", side_effect=lambda **kw: original(
                transport=httpx.MockTransport(respond), **kw)):
            trial = await benchmark.measure("http://test", {"model": "llama"},
                [{"source_id": "c", "prompt": "hello", "out_len": 2}], [0], "chat", False, 1, warmup=0)
        self.assertFalse(trial["summary"]["meets_slo"])
        self.assertEqual(trial["summary"]["errors"], 1)
        self.assertTrue(trial["summary"]["metric_errors"])
        self.assertEqual(len(trial["requests"]), 1)


if __name__ == "__main__":
    unittest.main()
