"""Offline contract tests: real LangGraph and PA loader, fake model and source data."""
import asyncio
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import prepare
from traffic import replay

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pagedattention"))
import client
import experiments


class Tokenizer:
    """One character per token so context and length assertions are exact."""
    def encode(self, text, add_special_tokens):
        assert add_special_tokens is False
        return list(text)

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, date_string):
        assert tokenize is False and add_generation_prompt is True
        assert date_string == prepare.TEMPLATE_DATE
        return "<bos>" + "".join(f'<{m["role"]}>{m["content"]}<eot>' for m in messages) + "<assistant>"


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = Tokenizer()

    def conversation(self, source_id="c1", question="question", answer="answer"):
        return {"conversation_id": source_id, "conversation": [
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer},
            {"role": "user", "content": "second turn must not be included"}]}

    def session(self, replies=None, search=None, **limits):
        replies = iter(replies or [('{"action":"search","query":"Ada Lovelace"}', "stop"),
                                  ('{"action":"final","answer":"Ada"}', "stop")])
        return prepare.record_session("Who?", "q1", self.tokenizer, self.tokenizer,
                                      lambda prompt, **kwargs: next(replies), search or (lambda q: "Evidence"),
                                      limits.get("max_context", 10000), 512,
                                      limits.get("max_steps", 8))

    def test_chat_filters_duplicates_empty_and_oversized_without_truncation(self):
        records = [self.conversation(answer=""), self.conversation(question="x" * 1000),
                   self.conversation(), self.conversation(), self.conversation("c2")]
        rows, skipped = prepare.chat_rows(records, self.tokenizer, 2, 500)
        self.assertEqual(skipped, 3)
        self.assertEqual([r["source_id"] for r in rows], ["c1", "c2"])
        self.assertEqual(rows[0]["out_len"], len("answer"))
        self.assertIn(prepare.CHAT_SYSTEM, rows[0]["prompt"])
        self.assertNotIn("second turn", rows[0]["prompt"])
        self.assertNotIn("answer", rows[0]["prompt"])

    def test_chat_requires_requested_count(self):
        with self.assertRaisesRegex(ValueError, "requested 2"):
            prepare.chat_rows([self.conversation()], self.tokenizer, 2, 500)

    def test_agent_records_growing_history_and_delays(self):
        with patch.object(prepare.time, "perf_counter", side_effect=[10.0, 10.25]):
            session = self.session()
        first, second = session["rows"]
        self.assertEqual([r["step"] for r in session["rows"]], [0, 1])
        self.assertEqual(first["session_id"], "q1")
        self.assertEqual(first["tool_delay_s"], 0.25)
        self.assertEqual(second["tool_delay_s"], 0)
        self.assertTrue(second["prompt"].startswith(first["prompt"]))
        self.assertIn("Observation: Evidence", second["prompt"])
        self.assertGreater(second["prompt_len"], first["prompt_len"])
        self.assertEqual(second["out_len"], len(session["messages"][-1]["content"]))

    def test_agent_fails_on_truncation_invalid_output_context_or_no_tool(self):
        for answer, reason in [('{}', 'stop'), ('[]', 'stop'), ('{}', 'length'),
                               ('{"action":"final","answer":"guess"}', 'stop')]:
            with self.subTest(answer=answer, reason=reason), self.assertRaises(ValueError):
                self.session(replies=[(answer, reason)])
        with self.assertRaisesRegex(ValueError, "context exhausted"):
            self.session(max_context=20)
        with self.assertRaisesRegex(ValueError, "no final answer"):
            self.session(max_steps=1)
        with self.assertRaisesRegex(RuntimeError, "tool unavailable"):
            self.session(search=lambda q: (_ for _ in ()).throw(RuntimeError("tool unavailable")))

    def test_agent_reserves_eighth_call_for_final_answer(self):
        calls = []

        def complete(prompt, *, final_only):
            calls.append(final_only)
            if final_only:
                self.assertIn("This is your final model call.", prompt)
                return '{"action":"final","answer":"Evidence is insufficient."}', "stop"
            return '{"action":"search","query":"More evidence"}', "stop"

        search = MagicMock(return_value="Evidence")
        session = prepare.record_session("Who?", "q1", self.tokenizer, self.tokenizer,
                                         complete, search, 10000, 512, 8)
        self.assertEqual(calls, [False] * 7 + [True])
        self.assertEqual(search.call_count, 7)
        self.assertEqual(len(session["rows"]), 8)
        self.assertEqual(session["rows"][-1]["tool_delay_s"], 0)
        for previous, current in zip(session["rows"], session["rows"][1:]):
            self.assertTrue(current["prompt"].startswith(previous["prompt"]))

    def test_jsonl_loads_in_existing_harness_and_sessions_replay_in_order(self):
        rows, _ = prepare.chat_rows([self.conversation()], self.tokenizer, 1, 500)
        session = self.session()
        with tempfile.TemporaryDirectory() as directory:
            prepare.write_jsonl(Path(directory) / "chat.jsonl", rows)
            prepare.write_jsonl(Path(directory) / "agent.jsonl", session["rows"])
            self.assertEqual(experiments.load_workload("chat", directory), rows)
            sessions = experiments.load_workload("agent", directory)
        send = AsyncMock(side_effect=[{"error": None}, {"error": None}])
        with patch.object(client, "_one_request", send), patch.object(client.asyncio, "sleep", AsyncMock()):
            results, _ = asyncio.run(client.run_closed("http://unused", "model", sessions))
        self.assertEqual([r["step"] for r in results], [0, 1])
        self.assertEqual([c.args[3] for c in send.call_args_list], [r["prompt"] for r in session["rows"]])

    def test_completion_preserves_rendered_prompt_without_extra_bos(self):
        def response(request):
            body = json.loads(request.content)
            self.assertFalse(body["add_special_tokens"])
            self.assertEqual(body["prompt"], "<bos>rendered")
            self.assertEqual(body["max_tokens"], 2)
            return httpx.Response(200, text='data: {"choices":[{"text":"a"}]}\n\n'
                                  'data: {"choices":[{"text":"b"}]}\n\ndata: [DONE]\n\n')

        async def run():
            async with httpx.AsyncClient(transport=httpx.MockTransport(response)) as http:
                return await replay.completion(http, "http://test", "llama",
                                               {"prompt": "<bos>rendered", "out_len": 2})
        result = asyncio.run(run())
        self.assertIsNotNone(result["ttft_s"])
        self.assertIsNone(result["output_tokens"])

    def test_agent_resume_preserves_completed_sessions_and_changed_output_limit(self):
        original_client = httpx.Client
        calls = []

        def response(request):
            if request.url.host == "en.wikipedia.org":
                return httpx.Response(200, json={"pages": []})
            body = json.loads(request.content)
            calls.append(body)
            if len(calls) == 3:
                raise httpx.ReadError("interrupted recording", request=request)
            final = "This is your final model call." in body["prompt"]
            answer = ('{"action":"final","answer":"Unknown"}' if final
                      else '{"action":"search","query":"Evidence"}')
            return httpx.Response(200, json={"choices": [{"text": answer, "finish_reason": "stop"}]})

        with tempfile.TemporaryDirectory() as directory:
            source = MagicMock()
            source.shuffle.return_value.take.return_value = [
                {"id": "q1", "question": "Who?"}, {"id": "q2", "question": "Where?"}]
            argv = ["prepare.py", "agent", "--count", "2", "--out", directory,
                    "--max-steps", "2", "--user-agent", "OptLM (https://example.com)"]
            with (patch("datasets.load_dataset", return_value=source),
                  patch("huggingface_hub.HfApi") as hub,
                  patch("transformers.AutoTokenizer.from_pretrained", return_value=self.tokenizer),
                  patch("httpx.Client", side_effect=lambda **kw: original_client(
                      transport=httpx.MockTransport(response), **kw)), patch("builtins.print")):
                hub.return_value.model_info.return_value.sha = "model-commit"
                hub.return_value.dataset_info.return_value.sha = "dataset-commit"
                with patch.object(sys, "argv", argv), self.assertRaises(httpx.ReadError):
                    prepare.main()
                raw = Path(directory) / "agent.raw.jsonl"
                before = raw.read_bytes()
                saved_config = json.loads(before)["config"]
                prepare.load_recorded(raw, saved_config, self.tokenizer)
                with self.assertRaisesRegex(ValueError, "seed differs"):
                    prepare.load_recorded(raw, {**saved_config, "seed": 1}, self.tokenizer)
                with patch.object(sys, "argv", argv + ["--resume", "--max-output", "1024"]):
                    prepare.main()
            self.assertTrue(raw.read_bytes().startswith(before))
            self.assertEqual(len(calls), 5)
            self.assertEqual([c["max_tokens"] for c in calls[-2:]], [1024, 1024])
            manifest = json.loads((Path(directory) / "agent.manifest.json").read_text())
            self.assertEqual(manifest["sessions"], 2)
            self.assertEqual(manifest["requests"], 4)
            self.assertEqual(manifest["resumed_session_configs"][0]["max_output"], 512)

    def test_both_commands_export_files_and_revision_manifests(self):
        original_client = httpx.Client
        answers = iter(['{"action":"search","query":"Ada"}',
                        '{"action":"final","answer":"Ada Lovelace"}'])

        def response(request):
            if request.url.host == "en.wikipedia.org":
                return httpx.Response(200, json={"pages": [
                    {"title": "Ada Lovelace", "key": "Ada_Lovelace", "excerpt": "A <b>writer</b>."}]})
            body = json.loads(request.content)
            self.assertEqual(body["model"], prepare.MODEL)
            final_only = "This is your final model call." in body["prompt"]
            self.assertEqual(body["structured_outputs"]["json"],
                             prepare.ACTION_SCHEMA["oneOf"][1] if final_only else prepare.ACTION_SCHEMA)
            self.assertEqual(final_only, len(model_calls) == 1)
            model_calls.append(body)
            self.assertFalse(body["add_special_tokens"])
            return httpx.Response(200, json={"choices": [{"text": next(answers), "finish_reason": "stop"}]})

        for workload in ["chat", "agent"]:
            model_calls = []
            with self.subTest(workload=workload), tempfile.TemporaryDirectory() as directory:
                source = MagicMock()
                if workload == "chat":
                    source.shuffle.return_value = [self.conversation()]
                else:
                    source.shuffle.return_value.take.return_value = [{"id": "q1", "question": "Who?"}]
                with (patch("datasets.load_dataset", return_value=source),
                      patch("huggingface_hub.HfApi") as hub,
                      patch("transformers.AutoTokenizer.from_pretrained", return_value=self.tokenizer) as load,
                      patch("httpx.Client", side_effect=lambda **kw: original_client(
                          transport=httpx.MockTransport(response), **kw)),
                      patch.object(sys, "argv", ["prepare.py", workload, "--count", "1", "--out", directory,
                                                 "--max-steps", "2",
                                                 "--user-agent", "OptLM-test (https://example.com)"]),
                      patch("builtins.print")):
                    hub.return_value.model_info.return_value.sha = "model-commit"
                    hub.return_value.dataset_info.return_value.sha = "dataset-commit"
                    prepare.main()
                    self.assertEqual(load.call_args_list[0].args[0], prepare.MODEL)
                    self.assertEqual(load.call_args_list[0].kwargs["revision"], "model-commit")
                manifest = json.loads((Path(directory) / f"{workload}.manifest.json").read_text())
                self.assertEqual(manifest["dataset_commit"], "dataset-commit")
                self.assertEqual(manifest["requests"], 1 if workload == "chat" else 2)
                self.assertTrue(experiments.load_workload(workload, directory))
                if workload == "agent":
                    raw = json.loads((Path(directory) / "agent.raw.jsonl").read_text())
                    self.assertIn("A writer.", raw["messages"][-2]["content"])


if __name__ == "__main__":
    unittest.main()
