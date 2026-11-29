import argparse
import asyncio
from contextlib import nullcontext
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import AsyncMock, patch

import httpx

from ablations import report, run
from traffic import bundle


def trial(config="0000", rate=1, repeat=0):
    protocol = {"pilot": False, "test": "fixture"}
    return {"config": config, "workload": "chat", "rate": rate, "repeat": repeat,
            "protocol": protocol, "protocol_id": bundle.identity(protocol),
            "requests": [{}], "metrics": {"before": {}, "after": {}},
            "summary": {"successful_requests": 1, "planned_requests": 1, "errors": 0,
                        "metric_errors": [], "aborted": False, "meets_slo": True,
                        "ttft_p99_s": 0.5, "tpot_p99_s": 0.01,
                        "out_tokens_per_s": 100, "usd_per_million_output_tokens": 2}}


class AblationTests(unittest.TestCase):
    def test_matrix_and_assignment(self):
        self.assertEqual(len(run.CONFIGS), 16)
        self.assertEqual(len(set(run.CONFIGS)), 16)
        self.assertTrue(all(len(v) == 4 for v in run.ASSIGNMENTS.values()))
        all_jobs = list(run.jobs(list(run.CONFIGS), ["chat", "agent"], run.RATES, [0, 1, 2]))
        self.assertEqual(len(all_jobs), 480)
        self.assertEqual(set(all_jobs), report.EXPECTED)
        ordered = list(run.jobs(list(run.ASSIGNMENTS["sreya"]), ["chat"], [1], [0, 1]))
        self.assertEqual(ordered[4][0], "0001")

    def test_every_server_command(self):
        manifest = {"model": "llama", "tokenizer_commit": "pinned", "max_context": 8192}
        for config in run.CONFIGS:
            command = run.server_command(manifest, config, 8012)
            self.assertEqual(command[command.index("--max-num-seqs") + 1], "256" if config[1] == "1" else "3")
            self.assertIn("--enable-prefix-caching" if config[2] == "1" else "--no-enable-prefix-caching", command)
            self.assertEqual("--speculative-config" in command, config[3] == "1")
            self.assertEqual(command[command.index("--revision") + 1], "pinned")
            self.assertEqual(command[command.index("--kv-cache-memory-bytes") + 1], "3422552064")

    def test_counters_missing_and_reset(self):
        t = trial()
        t["metrics"] = {"before": {"draft_tokens": 10, "accepted_tokens": 5},
                        "after": {"draft_tokens": 30, "accepted_tokens": 15}}
        run.add_counter_summary(t, "0001")
        self.assertEqual(t["summary"]["spec_acceptance_rate"], 0.5)
        self.assertTrue(run.check_trial(t))
        t["metrics"]["after"]["draft_tokens"] = 1
        run.add_counter_summary(t, "0001")
        self.assertFalse(run.check_trial(t))
        t = trial()
        run.add_counter_summary(t, "0011")
        self.assertEqual(len(t["summary"]["metric_errors"]), 2)
        self.assertFalse(t["summary"]["meets_slo"])

    def test_metric_parser(self):
        text = ('vllm:kv_cache_usage_perc 0.2\nvllm:num_requests_running 1\n'
                'vllm:num_preemptions_total 0\n'
                'vllm:spec_decode_num_draft_tokens_total{engine="0"} 12\n'
                'vllm:spec_decode_num_accepted_tokens_total 6\n')
        self.assertEqual(run.parse_metrics(text)["draft_tokens"], 12)
        with self.assertRaises(ValueError):
            run.parse_metrics(text.replace(' 12', ' -1'))

    def test_real_measurement_excludes_warmup_from_speculation(self):
        calls = {"completions": 0}

        def handle(request):
            if request.url.path == "/v1/completions":
                calls["completions"] += 1
                return httpx.Response(200, text='data: {"choices":[{"text":"ok"}]}\n\n'
                    'data: {"choices":[],"usage":{"completion_tokens":2}}\n\n'
                    'data: [DONE]\n\n')
            if request.url.path == "/metrics":
                n = calls["completions"]
                return httpx.Response(200, text='vllm:kv_cache_usage_perc 0.2\n'
                    'vllm:num_requests_running 0\nvllm:num_preemptions_total 0\n'
                    f'vllm:spec_decode_num_draft_tokens_total {n * 4}\n'
                    f'vllm:spec_decode_num_accepted_tokens_total {n * 2}\n')
            if request.url.path == "/gate/stats":
                return httpx.Response(200, json={"batches": [], "requests": []})
            return httpx.Response(200, json=True)

        client = httpx.AsyncClient
        with patch.object(run.cb.httpx, "AsyncClient", side_effect=lambda **kwargs:
                          client(transport=httpx.MockTransport(handle), **kwargs)), \
             patch.object(run.cb, "WARMUP_REQUESTS", 1):
            t = asyncio.run(run.measure("http://mock", {"model": "llama"},
                [{"source_id": "request", "prompt": "hi", "out_len": 2}], [0],
                "chat", False, 0.71, early_stop=False, metrics_parser=run.parse_metrics))
        run.add_counter_summary(t, "0001")
        self.assertEqual(calls["completions"], 2)
        self.assertEqual(t["metrics"]["before"]["draft_tokens"], 4)
        self.assertEqual(t["metrics"]["after"]["draft_tokens"], 8)
        self.assertEqual(t["summary"]["spec_acceptance_rate"], 0.5)
        self.assertTrue(run.check_trial(t))

    def test_report_missing_duplicates_protocols_and_pairs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = trial()
            b = trial("1000")
            b["summary"]["out_tokens_per_s"] = 120
            for name, t in (("a", a), ("b", b)):
                (root / name).mkdir()
                run.save(root / name / "trial.json", t)
            trials, invalid = report.collect([root])
            self.assertEqual(len(trials), 2)
            self.assertEqual(invalid, [])
            diff = report.comparisons(trials)
            self.assertEqual(diff[0]["out_tokens_per_s_on_minus_off"], 20)
            self.assertIsNone(report.capacity_rows(trials)[0]["capacity_mean"])
            report.report([root], root / "report")
            self.assertEqual(len(json.loads((root / "report/summary.json").read_text())["missing"]), 478)
            (root / "duplicate").mkdir()
            run.save(root / "duplicate/trial.json", a)
            with self.assertRaisesRegex(ValueError, "duplicate"):
                report.collect([root])
            a["protocol"]["test"] = "different"
            a["protocol_id"] = bundle.identity(a["protocol"])
            (root / "duplicate/trial.json").write_text(json.dumps(a))
            with self.assertRaisesRegex(ValueError, "mixed protocols"):
                report.collect([root])

    def test_capacity_no_pass_and_ceiling(self):
        trials = {}
        for repeat in range(3):
            for rate in run.RATES:
                t = trial(rate=rate, repeat=repeat)
                trials[report.key(t)] = t
        row = report.capacity_rows(trials)[0]
        self.assertEqual(row["capacity_mean"], 8)
        self.assertTrue(row["repeats"][0]["at_grid_ceiling"])
        for t in trials.values():
            t["summary"]["meets_slo"] = False
        row = report.capacity_rows(trials)[0]
        self.assertTrue(row["complete"])
        self.assertIsNone(row["capacity_mean"])

    def test_pilots_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = trial()
            t["protocol"]["pilot"] = True
            t["protocol_id"] = bundle.identity(t["protocol"])
            run.save(Path(tmp) / "trial.json", t)
            with self.assertRaisesRegex(ValueError, "pilot"):
                report.collect([Path(tmp)])

    def test_result_publication_is_complete_and_does_not_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trial.json"
            with self.assertRaises(ValueError):
                run.save(path, {"invalid": float("nan")})
            self.assertFalse(path.exists())
            self.assertTrue(path.with_suffix(".partial").exists())
            other = Path(tmp) / "completed.json"
            run.save(other, {"ok": True})
            with self.assertRaises(FileExistsError):
                run.save(other, {"ok": False})
            self.assertEqual(json.loads(other.read_text()), {"ok": True})

    def test_retry_resume_and_protocol_change(self):
        manifest = {"max_context": 8192, "rates": [1], "model": "llama",
                    "bundle_id": "bundle", "tokenizer_commit": "pinned", "units": {"chat": "requests/s"}}
        with tempfile.TemporaryDirectory() as tmp:
            args = argparse.Namespace(bundle=Path(tmp), configs=["0000"], person=None,
                workloads=["chat"], repeats=[0], rates=[1], pilot=False, dry_run=False,
                out=Path(tmp) / "results", port=8012, gate_port=8013)
            bad = trial()
            bad["summary"]["errors"] = 1
            measure = AsyncMock(side_effect=[bad, trial()])
            with patch.object(run.bundle, "verify", return_value=manifest), \
                 patch.object(run.bundle, "load", return_value=(manifest, [{}], [0])), \
                 patch.object(run.cb, "environment", return_value={"vllm": "0.31.0", "gpu": "NVIDIA L4"}), \
                 patch.object(run.pc, "server", side_effect=lambda *a: nullcontext("http://server")), \
                 patch.object(run.cb, "gate_process", side_effect=lambda *a: nullcontext("http://gate")), \
                 patch.object(run, "measure", measure), patch("sys.stdout", new_callable=io.StringIO):
                with self.assertRaisesRegex(RuntimeError, "invalid trial"):
                    run.run(args)
                run.run(args)
                run.run(args)
                self.assertEqual(measure.await_count, 2)
                self.assertEqual(len(list(args.out.rglob("trial.json"))), 2)
                manifest["tokenizer_commit"] = "changed"
                with self.assertRaisesRegex(ValueError, "protocol changed"):
                    run.run(args)


if __name__ == "__main__":
    unittest.main()
