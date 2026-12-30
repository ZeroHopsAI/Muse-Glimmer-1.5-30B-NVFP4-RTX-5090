import io
import json
import sys
import threading
import unittest
from concurrent.futures import Future
from itertools import count
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from scripts import benchmark as bench


def response(content="437", finish="stop", cached=0, ids=(1, 2)):
    result = {
        "choices": [{"index": 0, "message": {"content": content}, "token_ids": ids, "finish_reason": finish}],
        "usage": {"prompt_tokens": 4096, "completion_tokens": 2,
                  "prompt_tokens_details": {"cached_tokens": cached}},
        "metrics": {"time_to_first_token_ms": 400, "queue_time_ms": 8, "generation_time_ms": 20},
    }
    return result, 0, 0.428


class Rendezvous(threading.Event):
    def wait(self, timeout=2):
        if not super().wait(timeout):
            raise AssertionError("timed out waiting for a benchmark request")
        return True


class BenchmarkTests(unittest.TestCase):
    def test_chat_completion_identity_and_message(self):
        args = SimpleNamespace(model=bench.MODEL, base_url="http://example.test")
        base, _, _ = response()
        base.update(id="abc", model=args.model, object="chat.completion")
        choice = base["choices"][0]
        message = choice["message"]
        message["role"] = "assistant"

        def send(body):
            with patch.object(bench, "urlopen", return_value=io.BytesIO(json.dumps(body).encode())):
                return bench.post(args, "/v1/chat/completions", "hello")[0]

        self.assertEqual(send(base)["id"], "abc")
        for field in ("object", "model", "id"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                send({k: v for k, v in base.items() if k != field})
        for change in ({"index": True}, {"index": 1}, {"message": None},
                       {"message": {"role": "user"}}, {"message": dict(message, content=42)},
                       {"message": dict(message, refusal="declined")}, {"message": dict(message, tool_calls=[{}])}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                send(dict(base, choices=[dict(choice, **change)]))

    def test_failed_warmup_writes_report_without_trials(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "report.json"
            with (patch.object(sys, "argv", ["benchmark", "--output", str(path)]),
                  patch.object(bench, "chat", side_effect=[{}, ValueError("bad warmup")]),
                  patch.object(bench, "trial") as trial, patch.object(sys, "stdout", new_callable=io.StringIO)):
                self.assertEqual(bench.main(), 1)
            report = json.loads(path.read_text())
            self.assertEqual(report["warmup_error"], {"attempt": 2, "error": "bad warmup"})
            self.assertEqual((report["failures"], report["trials"], report["summary"]), (1, [], {}))
            trial.assert_not_called()

    def test_keep_alive_comments_cannot_extend_the_request_deadline(self):
        beats = io.BytesIO(b": ping\n\n: ping\n\n")
        with (patch.object(bench.time, "perf_counter", side_effect=[2, 2, 3]),
              self.assertRaisesRegex(TimeoutError, "deadline")):
            bench.read_stream(beats, 1, deadline=3)

    def test_malformed_stream_events_fail_the_trial(self):
        for event in ([], {"choices": None}, {"choices": [None]}, {"choices": [{"delta": None}]}):
            with self.subTest(event=event), self.assertRaisesRegex(ValueError, "stream"):
                bench.read_stream([b"data: " + json.dumps(event).encode()], 1)

    def test_duplicate_keys_cannot_mask_errors_or_cache_hits(self):
        args = SimpleNamespace(model=bench.MODEL, base_url="http://example.test")
        for raw in (b'{"choices":[{"finish_reason":"error","finish_reason":"length"}]}',
                    b'{"usage":{"prompt_tokens_details":{"cached_tokens":10,"cached_tokens":0}}}'):
            with self.subTest(raw=raw):
                with self.assertRaisesRegex(ValueError, "duplicate JSON"):
                    bench.read_stream([b"data: " + raw], 1)
                with (patch.object(bench, "urlopen", return_value=io.BytesIO(raw)),
                      self.assertRaisesRegex(ValueError, "duplicate JSON")):
                    bench.post(args, "/v1/chat/completions", "hello")

    def test_overlap_requires_arrival_after_scheduling_and_before_first_token(self):
        long = {"start": 10, "end": 13, "queue_ms": 100, "ttft_ms": 2000, "generation_ms": 800}
        short = {"start": 10.3, "client_ttft_ms": 1100, "queue_ms": 900, "ttft_ms": 100}
        bench.check_overlap(short, long)
        # A long request queued for a second has not started processing at 300 ms.
        with self.assertRaises(ValueError):
            bench.check_overlap(short, dict(long, end=14, queue_ms=1100))
        # A delay before server admission could place the probe in decode.
        with self.assertRaises(ValueError):
            bench.check_overlap(dict(short, client_ttft_ms=3100), long)

    def test_exact_prompt_sizing_and_timing(self):
        def tokenize(args, endpoint, text, **kwargs):
            self.assertEqual(endpoint, "/tokenize")
            return {"count": len(text.split()) + 420}, None, None

        with patch.object(bench, "post", side_effect=tokenize):
            for size in (4096, 32768):
                prompt, code = bench.exact_needle(None, size, 1)
                self.assertEqual(len(prompt.split()) + 420, size)
                self.assertIn(code, prompt)
                self.assertTrue(prompt.endswith("number only."))
        with patch.object(bench, "exact_needle", return_value=("prompt", "437")), \
                patch.object(bench, "post", return_value=response()):
            self.assertEqual(bench.trial(None, "prefill-4096", 1)["prefill_tps"], 10240)
            with self.assertRaisesRegex(ValueError, "length"):
                bench.trial(None, "prefill-4097", 1)

    def edit_fixture(self, size, *, hits=0, fault=None):
        requests, vocab = [], {}

        def post(_args, endpoint, prompt, start=None, **options):
            ids = [0, 1] + [vocab.setdefault(word, len(vocab) + 4) for word in prompt.split()] + [2, 3]
            if endpoint == "/tokenize":
                self.assertEqual(options, {"chat_template_kwargs": {"reasoning_effort": "low"},
                                           "add_generation_prompt": True})
                tokens = ids
                if fault == "render ids" and len(ids) == size:
                    tokens = ids[:-1]
                return {"count": len(ids), "tokens": tokens}, None, None

            self.assertEqual(endpoint, "/v1/chat/completions")
            self.assertEqual(len(ids), size)
            self.assertTrue(options["return_token_ids"])
            self.assertEqual(options["reasoning_effort"], "low")
            self.assertEqual((options["temperature"], options["max_tokens"]), (0, 256))
            edited = bool(requests)
            control = edited and options["cache_salt"] != requests[0][3]
            code = prompt.split("The vault access code is ", 1)[1].split(".", 1)[0]
            requests.append((prompt, ids, code, options["cache_salt"]))
            if control:
                cached = int(fault == "control hit")
            else:
                cached = hits if edited else int(fault == "primer hit")
            if edited and cached in ("shared", "beyond shared"):
                shared = next(i for i, (a, b) in enumerate(zip(requests[0][1], ids)) if a != b)
                cached = shared + int(cached == "beyond shared")
            stale = (edited and fault == "stale") or (control and fault == "control stale")
            result, _, _ = response(
                content=requests[0][2] if stale else code,
                finish="length" if edited and fault == "length" else "stop",
                cached=cached,
                ids=(1, 3) if control and fault == "different tokens" else (1, 2),
            )
            result["id"] = "edited" if edited else "primer"
            if control and fault != "duplicate response":
                result["id"] = "control"
            result["usage"]["prompt_tokens"] = size + int(fault == "prompt count")
            if (edited and fault == "edited missing hits") or (not edited and fault == "primer missing hits"):
                del result["usage"]["prompt_tokens_details"]["cached_tokens"]
            wrong_ids = (edited and fault == "chat ids") or (control and fault == "control ids")
            result["prompt_token_ids"] = ids[:-1] + [4] if wrong_ids else ids
            if control:
                result["metrics"]["time_to_first_token_ms"] = 500
                return result, 2, 2.75
            return result, 2, 2.5

        return requests, patch.object(bench, "post", side_effect=post)

    def test_edit_reports_exact_rendered_sizes_and_reuses_one_salt(self):
        salts = []
        for size, hits in ((105000, "shared"), (1024, 0)):
            case = f"edit-{size}"
            requests, fixture = self.edit_fixture(size, hits=hits)
            with self.subTest(case=case), fixture:
                row = bench.trial(None, case, 21)
            (original, ids, old_code, salt), (edited, new_ids, new_code, edited_salt) = requests
            self.assertNotEqual(old_code, new_code)
            self.assertEqual(edited, original.replace(old_code, new_code, 1))
            self.assertTrue(salt)
            self.assertEqual(salt, edited_salt)
            salts.append(salt)
            shared = next(i for i, pair in enumerate(zip(ids, new_ids)) if pair[0] != pair[1])
            self.assertEqual(row["shared_prefix_tokens"], shared)
            self.assertAlmostEqual(shared / size, 0.9, delta=0.01)
            self.assertEqual((row["primer_prompt_tokens"], row["edited_prompt_tokens"]), (size, size))
            self.assertEqual((row["primer_cached_tokens"], row["edited_cached_tokens"]),
                             (0, shared if hits == "shared" else 0))
            self.assertEqual((row["edited_ttft_ms"], row["edited_wall_ms"]), (400, 500))
            self.assertNotIn("control_ttft_ms", row)
            self.assertEqual(bench.summary([row])[case]["shared_prefix_tokens"]["median"], shared)
        self.assertNotEqual(*salts)

    def test_edit_control_alternates_and_reports_token_identity(self):
        args = SimpleNamespace(edit_control=True)
        trials = []
        for rep, fault, match in ((0, None, 1), (1, "different tokens", 0)):
            requests, fixture = self.edit_fixture(1024, hits="shared", fault=fault)
            with self.subTest(rep=rep), fixture:
                row = bench.trial(args, "edit-1024", 21, rep=rep)
            primer, *corrected = requests
            edited, control = reversed(corrected) if rep else corrected
            self.assertEqual(edited[:3], control[:3])
            self.assertEqual(edited[3], primer[3])
            self.assertNotEqual(control[3], primer[3])
            self.assertEqual([request["request_id"] for request in row["requests"]],
                             ["primer", "edited", "control"])
            self.assertEqual([request["prompt_ids_sha256"] for request in row["requests"]],
                             [bench.token_digest(request[1]) for request in (primer, edited, control)])
            self.assertEqual(row["requests"][2]["cached"], 0)
            self.assertEqual((row["control_ttft_ms"], row["control_wall_ms"], row["edit_tokens_match"]),
                             (500, 750, match))
            trials.append(row)
        summary = bench.summary(trials)["edit-1024"]
        self.assertEqual(summary["edit_tokens_match"], {"matches": 1, "n": 2})
        self.assertEqual(summary["control_ttft_ms"]["median"], 500)

    def test_edit_control_requires_edit_case(self):
        with TemporaryDirectory() as directory:
            argv = ["benchmark", "--output", f"{directory}/report.json", "--edit-control", "--cases", "mixed"]
            with (patch.object(sys, "argv", argv), patch.object(sys, "stderr", new_callable=io.StringIO) as stderr,
                  patch.object(bench, "chat") as chat, self.assertRaises(SystemExit) as exc):
                bench.main()
            self.assertEqual(exc.exception.code, 2)
            self.assertIn("--edit-control requires an edit-N case", stderr.getvalue())
            chat.assert_not_called()

    def test_edit_control_rejects_hits_unverified_answers_and_duplicate_responses(self):
        args = SimpleNamespace(edit_control=True)
        for fault, message in (
            ("control hit", "explicit zero"),
            ("control ids", "disagree with /tokenize"),
            ("control stale", "complete, exact answer"),
            ("duplicate response", "three distinct response IDs"),
        ):
            _, fixture = self.edit_fixture(1024, fault=fault)
            with self.subTest(fault=fault), fixture, self.assertRaisesRegex(ValueError, message):
                bench.trial(args, "edit-1024", 21)

    def test_edit_rejects_unverified_tokens_hits_and_answers(self):
        for fault, hits, message, calls in (
            ("render ids", 0, "rendered prompt tokens", 0),
            ("primer hit", 0, "explicit zero", 1),
            ("primer missing hits", 0, "explicit zero", 1),
            ("prompt count", 0, "disagree with /tokenize", 1),
            ("chat ids", 0, "disagree with /tokenize", 2),
            ("edited missing hits", 0, "cached_tokens between", 2),
            (None, "beyond shared", "cached_tokens between", 2),
            (None, -1, "cached_tokens between", 2),
            (None, False, "cached_tokens between", 2),
            (None, 0.0, "cached_tokens between", 2),
            ("stale", 0, "complete, exact answer", 2),
            ("length", 0, "length limit .*cap 256", 2),
        ):
            requests, fixture = self.edit_fixture(1024, hits=hits, fault=fault)
            with self.subTest(fault=fault, hits=hits), fixture, self.assertRaisesRegex(ValueError, message):
                bench.trial(None, "edit-1024", 21)
            self.assertEqual(len(requests), calls)

    def test_exact_lookup_cli_validates_sizes_and_keeps_cases_opt_in(self):
        prefixes = ("edit-", "fanout-", "isolated-")
        self.assertFalse(any(case.startswith(prefixes) for case in bench.DEFAULT_CASES))
        with TemporaryDirectory() as directory:
            command = ["benchmark", "--output", f"{directory}/report.json"]
            argv = [*command, "--repeats", "1", "--cases"]
            for case in ("edit-", "edit-3.5", "edit-1023", "edit-²", "edit-" + "9" * 5000,
                         "fanout-1023", "isolated-1023"):
                with (self.subTest(case=case[:30]), patch.object(sys, "argv", [*argv, case]),
                      patch.object(sys, "stderr", new_callable=io.StringIO),
                      patch.object(bench, "chat") as chat, self.assertRaises(SystemExit) as exc):
                    bench.main()
                self.assertEqual(exc.exception.code, 2)
                chat.assert_not_called()
            argv = [*command, "--repeats", "2", "--edit-control", "--cases", "edit-105000"]
            with (patch.object(sys, "argv", argv), patch.object(bench, "chat") as chat,
                  patch.object(sys, "stdout", new_callable=io.StringIO),
                  patch.object(bench, "edited_lookup", return_value={"case": "edit-105000"}) as edit):
                self.assertEqual(bench.main(), 0)
            self.assertEqual(chat.call_count, 2)
            self.assertEqual(edit.call_count, 2)
            for rep, call in enumerate(edit.call_args_list):
                self.assertTrue(call.args[0].edit_control)
                self.assertEqual(call.args[1:], ("edit-105000", 105000, 4020 + 20 * rep))
                self.assertEqual(call.kwargs, {"rep": rep})

    def recall_fixture(self, fault=None, documents=1):
        requests, vocab = [], {}
        size = 2048

        def fake_open(request, *, timeout):
            body = json.loads(request.data)
            prompt = body["messages"][0]["content"]
            ids = [0, 1] + [vocab.setdefault(word, len(vocab) + 10) for word in prompt.split()] + [2, 3]
            if request.full_url.endswith("/tokenize"):
                self.assertEqual(body["chat_template_kwargs"], {"reasoning_effort": "low"})
                self.assertIs(body["add_generation_prompt"], True)
                if fault == "uneven prompts" and prompt.endswith("record B."):
                    ids.append(4)
                return io.BytesIO(json.dumps({
                    "count": len(ids), "tokens": ids[:-1] if fault == "broken tokenize" else ids,
                    "max_model_len": size + 640 - int(fault == "context"),
                }).encode())

            self.assertTrue(request.full_url.endswith("/v1/chat/completions"))
            if body.get("stream"):
                i = len(requests) - 3
                kind = ("prose", "code")[i % 2]
                self.assertEqual((body["temperature"], body["seed"], body["max_tokens"]),
                                 (1, 4020 + 20 * documents * (i // 2), 2))
                self.assertTrue(prompt.endswith("\n\n" + bench.PROMPTS[kind]))
                self.assertEqual(len(ids), size)
                shared = max(bench.common_prefix_length(previous[1], ids) for previous in requests)
                requests.append((prompt, ids, body["cache_salt"]))
                cached = {"decode miss": 0, "decode overclaim": shared + 1}.get(fault, shared)
                request_info = {"id": f"decode-{i}", "model": body["model"]}
                if fault == "decode duplicate ID":
                    request_info["id"] = "chatcmpl-A"
                prompt_ids = ids[:-1] + [4] if fault == "decode wrong IDs" else ids
                metrics = {"time_to_first_token_ms": 1, "queue_time_ms": 0, "generation_time_ms": 200,
                           "speculative_decoding": {"num_spec_steps": 1, "num_verified_draft_tokens": 1,
                                                    "num_accepted_draft_tokens": 1}}
                if fault == "decode missing spec" or (i == 1 and fault == "second decode missing spec"):
                    del metrics["speculative_decoding"]
                frames = (
                    {"prompt_token_ids": prompt_ids, "choices": [{"delta": {}, "token_ids": [8]}]},
                    {"choices": [{"delta": {}, "token_ids": [9], "finish_reason": "length"}]},
                    {"choices": [], "usage": {"completion_tokens": 2, "prompt_tokens": size,
                                              "prompt_tokens_details": {"cached_tokens": cached}}, "metrics": metrics},
                )
                return io.BytesIO(b"".join(b"data: " + json.dumps({**request_info, **frame}).encode() + b"\n"
                                           for frame in frames) + b"data: [DONE]\n")
            self.assertEqual({k: v for k, v in body.items() if k not in ("model", "messages", "cache_salt")}, {
                "temperature": 0, "max_tokens": 640, "seed": 4020,
                "return_token_ids": True, "reasoning_effort": "low",
            })
            self.assertEqual(len(ids), size)
            label = prompt[-2]
            code = prompt.split(f"Record {label}: the lookup code is ", 1)[1].split(".", 1)[0]
            shared = max((bench.common_prefix_length(previous[1], ids) for previous in requests), default=0)
            i = len(requests)
            requests.append((prompt, ids, body["cache_salt"]))
            cached = shared // 64 * 64
            if i == 0 and fault == "cold hit":
                cached = 1
            if i == 1:
                cached = {"warm cold": 0, "below 95%": 95 * size // 100,
                          "past prefix": shared + 1, "wrong counter type": True}.get(fault, cached)
            result, _, _ = response(
                content="37487671" if i == 1 and fault == "stale code" else code,
                finish="length" if i == 1 and fault == "length" else "stop",
                cached=cached,
                ids=[8] * 641 if i == 1 and fault == "over cap" else [8, 9],
            )
            result["id"] = "chatcmpl-A" if fault == "duplicate ID" else f"chatcmpl-{label}"
            result["model"] = "unrelated" if fault == "model" else body["model"]
            result["object"] = "chat.completion"
            msg = result["choices"][0]["message"]
            msg["role"] = "user" if fault == "role" else "assistant"
            if fault == "refusal":
                msg["refusal"] = "declined"
            if fault == "reasoning":
                msg.update(reasoning="a", reasoning_content="b")
            result["metrics"] = {"time_to_first_token_ms": 1, "queue_time_ms": 0, "generation_time_ms": 0}
            result["prompt_token_ids"] = ids[:-1] + [4] if i == 1 and fault == "wrong prompt IDs" else ids
            usage = result["usage"]
            usage.update(prompt_tokens=size, total_tokens=size + 2)
            if (i, fault) in ((0, "cold missing"), (1, "warm missing")):
                del usage["prompt_tokens_details"]["cached_tokens"]
            if i == 1 and fault == "wrong usage":
                usage["total_tokens"] += 1
            if i == 1 and fault == "over cap":
                usage.update(completion_tokens=641, total_tokens=size + 641)
            if i == 1 and fault == "bad output IDs":
                result["choices"][0]["token_ids"] = [True, 9]
            if i == 1 and fault == "tool call":
                result["choices"][0]["message"]["tool_calls"] = [{"id": "tool"}]
            return io.BytesIO(json.dumps(result).encode())

        return requests, patch.object(bench, "urlopen", side_effect=fake_open)

    def test_recall_cli_runs_only_the_three_serial_probes(self):
        self.assertFalse(any(case.startswith("recall-") for case in bench.DEFAULT_CASES))
        salts = []
        with TemporaryDirectory() as directory:
            for run in range(2):
                requests, fixture = self.recall_fixture()
                path = Path(directory) / f"report-{run}.json"
                argv = ["benchmark", "--output", str(path), "--max-tokens", "2",
                        "--repeats", "1", "--cases", "recall-2048"]
                with (fixture, patch.object(sys, "argv", argv),
                      patch.object(sys, "stdout", new_callable=io.StringIO)):
                    self.assertEqual(bench.main(), 0)
                data = json.loads(path.read_text())
                self.assertEqual(data["summary"]["recall-2048"]["warm_min_cached_tokens"]["median"], 1984)
                rows = data["trials"][0]["requests"]
                self.assertEqual(len(requests), 3)
                self.assertEqual([row["name"] for row in rows], ["cold", "warm-1", "warm-2"])
                self.assertEqual([row["record"] for row in rows], list("ABC"))
                self.assertEqual([row["nominal_depth_pct"] for row in rows], [10, 50, 90])
                self.assertEqual([row["expected"] for row in rows], ["37487671", "37397562", "68578100"])
                self.assertEqual([row["cached"] for row in rows], [0, 1984, 1984])
                for row, (prompt, ids, salt) in zip(rows, requests, strict=True):
                    self.assertTrue(prompt.endswith(f"record {row['record']}."))
                    self.assertEqual(len(ids), 2048)
                    self.assertEqual(row["prompt_ids_sha256"], bench.token_digest(ids))
                    self.assertEqual(row["output_ids_sha256"], bench.token_digest([8, 9]))
                    self.assertEqual(row["request_id"], f"chatcmpl-{row['record']}")
                    self.assertTrue(salt)
                    self.assertEqual(salt, requests[0][2])
                salts.append(requests[0][2])
        self.assertNotEqual(*salts)

    def test_recall_decode_reuses_document_salt_and_records_median_rates(self):
        requests, fixture = self.recall_fixture()
        with TemporaryDirectory() as directory:
            path = Path(directory) / "report.json"
            argv = ["benchmark", "--output", str(path), "--max-tokens", "2", "--repeats", "1",
                    "--stream-decode", "--recall-decode-repeats", "2", "--cases", "recall-2048"]
            with (fixture, patch.object(sys, "argv", argv), patch.object(sys, "stdout", new_callable=io.StringIO),
                  patch.object(bench.time, "perf_counter", side_effect=count(0, .1))):
                self.assertEqual(bench.main(), 0)
            report = json.loads(path.read_text())
        trial, = report["trials"]
        self.assertAlmostEqual(trial["cold_prefill_tps"], 2048000 / trial["cold_ttft_ms"])
        self.assertEqual([row["name"] for row in trial["requests"]],
                         ["cold", "warm-1", "warm-2", "prose", "code", "prose", "code"])
        self.assertEqual(len({salt for _, _, salt in requests}), 1)
        for i, row in enumerate(trial["requests"][3:], 3):
            ids = requests[i][1]
            shared = max(bench.common_prefix_length(previous[1], ids) for previous in requests[:i])
            self.assertEqual((row["cached"], row["shared_prompt_id_count"]), (shared, shared))
            self.assertEqual(row["prompt_ids_sha256"], bench.token_digest(ids))
        self.assertEqual([row["cached"] for row in trial["requests"][-2:]], [2048, 2048])
        for kind in ("prose", "code"):
            self.assertEqual(trial[f"warm_{kind}_decode_tps"], 5)
            self.assertAlmostEqual(trial[f"warm_{kind}_stream_decode_tps"], 5)
            self.assertEqual(report["summary"]["recall-2048"][f"warm_{kind}_decode_tps"]["median"], 5)

    def test_recall_decode_rejects_bad_cache_usage_prompt_ids_or_metrics(self):
        args = SimpleNamespace(base_url="http://example.test", model=bench.MODEL, max_tokens=2,
                               repeats=1, recall_decode_repeats=1, stream_decode=True)
        for fault, error in (("decode miss", "at least 95%"), ("decode overclaim", "cached_tokens between"),
                             ("decode wrong IDs", "disagree with /tokenize"), ("decode missing spec", "DFlash-2"),
                             ("decode duplicate ID", "duplicate recall response identity")):
            requests, fixture = self.recall_fixture(fault)
            with self.subTest(fault=fault), fixture, patch.object(bench.time, "perf_counter", side_effect=count(0, .1)):
                trial = bench.recall_lookup(args, "recall-2048", 2048, 4020)
                self.assertIn(error, trial["decode_error"])
                self.assertEqual(len(requests), 4)

    def test_late_decode_error_preserves_recall_results_and_fails_run(self):
        _, fixture = self.recall_fixture("second decode missing spec")
        with TemporaryDirectory() as directory:
            path = Path(directory) / "report.json"
            argv = ["benchmark", "--output", str(path), "--max-tokens", "2", "--repeats", "1",
                    "--stream-decode", "--recall-decode-repeats", "1", "--cases", "recall-2048"]
            with (fixture, patch.object(sys, "argv", argv), patch.object(sys, "stdout", new_callable=io.StringIO),
                  patch.object(bench.time, "perf_counter", side_effect=count(0, .1))):
                self.assertEqual(bench.main(), 1)
            report = json.loads(path.read_text())
        self.assertEqual(report["failures"], 1)
        trial, = report["trials"]
        self.assertIn("DFlash-2", trial["decode_error"])
        self.assertEqual([r["name"] for r in trial["requests"]], ["cold", "warm-1", "warm-2", "prose"])
        metrics = report["summary"]["recall-2048"]
        self.assertEqual(metrics["cold_ttft_ms"]["n"], 1)
        self.assertNotIn("warm_prose_decode_tps", metrics)
        self.assertNotIn("decode_error", metrics)

    def test_warm_decode_seeds_skip_other_documents(self):
        _, fixture = self.recall_fixture(documents=3)
        args = SimpleNamespace(base_url="http://example.test", model=bench.MODEL, max_tokens=2,
                               repeats=3, recall_decode_repeats=2, stream_decode=True)
        with fixture, patch.object(bench.time, "perf_counter", side_effect=count(0, .1)):
            trial = bench.recall_lookup(args, "recall-2048", 2048, 4020)
        self.assertEqual([r["seed"] for r in trial["requests"][3:]], [4020, 4020, 4080, 4080])

    def test_recall_decode_cli_rejects_bad_options_before_requests(self):
        with TemporaryDirectory() as directory:
            for repeats, case, options in (
                ("-1", "recall-2048", ["--stream-decode"]),
                ("1", "recall-2048", []),
                ("1", "recall-2048", ["--stream-decode", "--max-tokens", "641"]),
                ("1", "code:1:0", ["--stream-decode"]),
            ):
                argv = ["benchmark", "--output", f"{directory}/report.json",
                        "--recall-decode-repeats", repeats, "--cases", case, *options]
                with (self.subTest(argv=argv), patch.object(sys, "argv", argv),
                      patch.object(sys, "stderr", new_callable=io.StringIO) as stderr,
                      patch.object(bench, "post") as post, self.assertRaises(SystemExit) as exc):
                    bench.main()
                self.assertEqual(exc.exception.code, 2)
                self.assertIn("--recall-decode-repeats", stderr.getvalue().splitlines()[-1])
                post.assert_not_called()

    def test_recall_rejects_bad_cache_counters_and_outputs(self):
        args = SimpleNamespace(base_url="http://example.test", model=bench.MODEL)
        for fault, message, calls in (
            ("model", "unexpected model", 1), ("role", "assistant role", 1),
            ("refusal", "refusal", 1), ("duplicate ID", "identity", 2),
            ("reasoning", "conflicting reasoning", 1),
            ("broken tokenize", "token IDs", 0), ("uneven prompts", "exactly 2048", 0),
            ("context", "server context limit", 0),
            ("cold hit", "explicit zero", 1), ("cold missing", "explicit zero", 1),
            ("warm cold", "at least 95%", 2), ("below 95%", "at least 95%", 2),
            ("past prefix", "cached_tokens between", 2), ("warm missing", "cached_tokens between", 2),
            ("wrong counter type", "cached_tokens between", 2),
            ("wrong prompt IDs", "disagree with /tokenize", 2),
            ("stale code", "complete, exact answer", 2), ("length", "length limit .*cap 640", 2),
            ("over cap", "invalid completion usage", 2), ("bad output IDs", "invalid completion usage", 2),
            ("wrong usage", "invalid total token count", 2), ("tool call", "unexpected tool call", 2),
        ):
            requests, fixture = self.recall_fixture(fault)
            with self.subTest(fault=fault), fixture, self.assertRaisesRegex(ValueError, message):
                bench.trial(args, "recall-2048", 4020)
            self.assertEqual(len(requests), calls)

    def test_recall_cli_rejects_bad_sizes_before_requests(self):
        with TemporaryDirectory() as directory:
            argv = ["benchmark", "--output", f"{directory}/report.json", "--cases"]
            for case in ("recall-2047", "recall-1047937", "recall-1.0", "recall-"):
                with (self.subTest(case=case), patch.object(sys, "argv", [*argv, case]),
                      patch.object(sys, "stderr", new_callable=io.StringIO),
                      patch.object(bench, "urlopen") as request, self.assertRaises(SystemExit) as exc):
                    bench.main()
                self.assertEqual(exc.exception.code, 2)
                request.assert_not_called()

    def fanout_fixture(self, *, shared_salt=True, fault=None):
        requests, rendered, vocab = {}, {}, {}

        def post(_args, endpoint, prompt, start=None, **options):
            if endpoint == "/tokenize":
                ids = [0, 1] + [vocab.setdefault(word, len(vocab) + 4) for word in prompt.split()] + [2, 3]
                if fault == "render ids" and len(ids) == 1024:
                    return {"count": len(ids), "tokens": ids[:-1]}, None, None
                if fault == "prefix" and len(ids) == 1024 and "Vault A?" in prompt:
                    ids[5] = 0
                rendered[prompt] = ids
                return {"count": len(ids), "tokens": ids}, None, None

            self.assertEqual(endpoint, "/v1/chat/completions")
            self.assertTrue(options["return_token_ids"])
            self.assertEqual(options["max_tokens"], 1024)
            name = prompt.rsplit("What is the code for Vault ", 1)[1][0]
            i = "ABCD".index(name)
            code = prompt.split(f"Vault {name}: ", 1)[1].split(".", 1)[0]
            ids = rendered[prompt]
            requests[name] = (prompt, ids, code, options["cache_salt"])
            start()
            cached = (0, 23, 37, 43)[i] if shared_salt else 0
            if fault == "all warm" or fault == "isolated hit":
                cached = 1
            if fault == "beyond prefix" and i == 1:
                cached = 1024 - bench.FANOUT_TAIL_TOKENS - 1
            result, _, _ = response(
                content="00000000" if fault == "answer" and i == 0 else code, cached=cached,
            )
            result["usage"]["prompt_tokens"] = len(ids)
            result["prompt_token_ids"] = ids[:-1] if fault == "chat ids" and i == 0 else ids
            if fault == "length" and i == 0:
                result["choices"][0]["finish_reason"] = "length"
            if fault == "missing hits" and i == 0:
                del result["usage"]["prompt_tokens_details"]["cached_tokens"]
            begin = 2 + i / 8
            if fault == "no overlap" and i == 3:
                begin = 2.5
            return result, begin, begin + 0.5

        return requests, patch.object(bench, "post", side_effect=post)

    def test_fanout_salt_modes_verify_same_exact_prompts_and_report_cache_work(self):
        salts = []
        for seed in (21, 41):
            batches = []
            for mode in ("fanout", "isolated"):
                shared_salt = mode == "fanout"
                requests, fixture = self.fanout_fixture(shared_salt=shared_salt)
                case = f"{mode}-1024"
                with self.subTest(case=case, seed=seed), fixture:
                    row = bench.trial(None, case, seed)
                prompts = [requests[name] for name in "ABCD"]
                batch_salts = {salt for _, _, _, salt in prompts}
                self.assertEqual(len(batch_salts), 1 if shared_salt else 4)
                self.assertTrue(all(batch_salts))
                salts.extend(batch_salts)
                self.assertEqual(len({answer for _, _, answer, _ in prompts}), 4)
                self.assertTrue(all(len(ids) == 1024 for _, ids, _, _ in prompts))
                self.assertEqual((row["peak_client_overlap"], row["group_wall_ms"]), (4, 875))
                shared = row["shared_prefix_tokens"]
                self.assertEqual(shared, 1024 - bench.FANOUT_TAIL_TOKENS - 2)
                hits = 103 if shared_salt else 0
                self.assertEqual(row["uncached_prompt_tokens"], 4096 - hits)
                self.assertEqual(row["duplicated_shared_prefix_tokens"], 3 * shared - hits)
                self.assertEqual(bench.summary([row])[case]["group_wall_ms"]["median"], 875)
                batches.append([(request[:3], r["prompt_digest"]) for request, r in zip(prompts, row["requests"])])
            self.assertEqual(*batches)
        self.assertEqual(len(set(salts)), 10)

    def test_fanout_rejects_unverified_prompts_overlap_and_cache_counts(self):
        for fault, shared_salt, message in (
            ("render ids", True, "rendered prompt tokens"),
            ("prefix", True, "diverge about 640 tokens"),
            ("chat ids", True, "disagree with /tokenize"),
            ("answer", True, "complete, exact answer"),
            ("length", True, "length limit .*cap 1024"),
            ("no overlap", True, "four-way client overlap"),
            ("all warm", True, "at least one cold lookup"),
            ("missing hits", True, "cached_tokens between"),
            ("beyond prefix", True, "cached_tokens between"),
            ("missing hits", False, "explicit zero"),
            ("isolated hit", False, "explicit zero"),
        ):
            _, fixture = self.fanout_fixture(shared_salt=shared_salt, fault=fault)
            case = "fanout-1024" if shared_salt else "isolated-1024"
            with self.subTest(case=case, fault=fault), fixture, self.assertRaisesRegex(ValueError, message):
                bench.trial(None, case, 21)

    def test_rejects_bad_answers_hits_truncation_and_missing_ids(self):
        for args in ({"content": "438"}, {"finish": "length"}, {"cached": 64}, {"ids": [1]},
                     {"cached": False}, {"cached": 0.0}):
            with (self.subTest(**args), patch.object(bench, "post", return_value=response(**args)),
                  self.assertRaises(ValueError)):
                bench.chat(None, "prompt", 0, 21, 128, expected="437")

    def test_rejects_bad_usage_and_timing_before_computing_metrics(self):
        for section, key, value in (("metrics", "generation_time_ms", -1),
                                    ("metrics", "generation_time_ms", float("nan")),
                                    ("usage", "prompt_tokens", False),
                                    ("usage", "prompt_tokens", 0)):
            reply = response()
            reply[0][section][key] = value
            with (self.subTest(key=key, value=value), patch.object(bench, "post", return_value=reply),
                  self.assertRaises(ValueError)):
                bench.chat(None, "prompt", 0, 21, 128, expected="437")

    def test_client_ttft_ignores_comments_and_empty_role(self):
        data = (b': keep-alive\n\n'
                b'data:\n\n'
                b'data: {"id":"abc","choices":[{"delta":{"role":"assistant"}}]}\n'
                b'data: {"id":"abc","choices":[{"delta":{},"token_ids":[0,1]}]}\n'
                b'data: {"id":"abc","choices":[{"delta":{"reasoning":"work"},"token_ids":[2]}]}\n'
                b': keep-alive\n\n'
                b'data: {"id":"abc","choices":[{"delta":{"content":"437"},"token_ids":[3,4]}]}\n'
                b'data: {"id":"abc","choices":[{"delta":{},"token_ids":[],"finish_reason":"stop"}]}\n'
                b'data: {"id":"abc","choices":[],"metrics":{"queue_time_ms":210},"usage":{"completion_tokens":5}}\n')
        with patch.object(bench.time, "perf_counter", side_effect=[2.1, 2.25, 2.5, 2.75, 4, 5]):
            row = bench.read_stream(io.BytesIO(data + b'data: [DONE]\n'), 2)
        self.assertEqual(row["client_ttft_ms"], 250)
        self.assertEqual(row["choices"][0]["message"]["content"], "437")
        self.assertEqual(row["choices"][0]["token_ids"], [0, 1, 2, 3, 4])
        self.assertEqual(row["stream_decode"], {"first_token_at": 2.25, "last_token_at": 2.75,
                                                "finish_at": 4, "first_event_tokens": 2})
        with self.assertRaisesRegex(ValueError, "truncated"):
            bench.read_stream(io.BytesIO(data), 2)

    def test_streamed_chat_request_and_completion_validation(self):
        args = SimpleNamespace(model=bench.MODEL, base_url="http://example.test")
        generated = {"choices": [{"delta": {"reasoning_content": "work"}, "token_ids": [1, 2]}]}
        finish = {"choices": [{"delta": {"content": "answer"}, "token_ids": [3], "finish_reason": "length"}]}
        baseline, _, _ = response()
        usage = {"choices": [], "usage": dict(baseline["usage"], completion_tokens=3),
                 "metrics": baseline["metrics"]}

        def stream(*frames):
            return io.BytesIO(b"".join(b"data: " + json.dumps({"id": "abc", "model": bench.MODEL, **frame}).encode() + b"\n\n"
                                      for frame in frames) + b"data: [DONE]\n\n")

        with (patch.object(bench, "urlopen", return_value=stream(generated, finish, usage)) as urlopen,
              patch.object(bench.time, "perf_counter", side_effect=range(16))):
            row = bench.chat(args, "prompt", 0, 21, 3, stream=True)
            body = json.loads(urlopen.call_args.args[0].data)
        self.assertTrue(body["stream"])
        self.assertTrue(body["stream_options"]["include_usage"])
        self.assertTrue(body["return_token_ids"])
        self.assertEqual((row["tokens"], row["finish"], row["stream_decode"]["first_event_tokens"]),
                         (3, "length", 2))
        invalid = [
            (stream({"choices": [{"delta": {"role": "user"}}]}, generated, finish, usage), 3),
            (stream({"choices": [{"delta": {"refusal": "declined"}}]}, generated, finish, usage), 3),
            (stream({"choices": [{"index": False, "delta": {}}]}, generated, finish, usage), 3),
            (stream({"choices": [{"delta": {"content": 0}}]}, generated, finish, usage), 3),
            (stream({"choices": [{"delta": {"tool_calls": [{}]}}]}, generated, finish, usage), 3),
            (stream(usage, generated, finish), 3),
            (stream(generated, dict(finish, id="different"), usage), 3),
            (stream(generated, finish, dict(usage, id="different")), 3),
            (stream(dict(generated, id=None), finish, usage), 3),
            (stream(dict(generated, model="wrong"), finish, usage), 3),
            (stream(generated, finish, dict(usage, usage=dict(usage["usage"], total_tokens=200))), 3),
            (stream(generated, finish, finish, usage), 3),
            (stream(generated, {"choices": [{"delta": {}, "finish_reason": "error"}]}, finish, usage), 3),
            (stream(generated, finish, {"choices": [], "usage": 42}, usage), 3),
            (stream(generated, finish, usage, usage), 3),
            (stream(usage), 3),
            (stream(generated, finish, dict(usage, metrics={})), 3),
            (stream(generated, finish, dict(usage, metrics=dict(usage["metrics"], queue_time_ms=-1))), 3),
            (stream(generated, finish, dict(usage, metrics=dict(usage["metrics"], time_to_first_token_ms=None))), 3),
            (stream(generated, finish, dict(usage, usage=dict(usage["usage"], completion_tokens=4))), 4),
            (stream(generated, finish, usage), 2),
            (stream(generated, dict(usage, usage=dict(usage["usage"], completion_tokens=2))), 3),
            (stream(generated, finish, usage, {"error": {"message": "failed"}}), 3),
            (stream({"choices": [{"delta": {}, "token_ids": [True, 2]}]}, finish, usage), 3),
        ]
        for i, (reply, cap) in enumerate(invalid):
            with (self.subTest(i=i), patch.object(bench, "urlopen", return_value=reply),
                  patch.object(bench.time, "perf_counter", side_effect=range(24)),
                  self.assertRaises(ValueError)):
                bench.chat(args, "prompt", 0, 21, cap, stream=True)

    def test_server_durations_must_fit_the_client_request(self):
        for end, first, message in ((.05, 40, "wall time"), (1, 150, "receipt time"),
                                    (1.1, 410, "stream finish time")):
            reply, _, _ = response()
            reply.update(client_ttft_ms=first, stream_decode={"finish_at": .42})
            with (self.subTest(message=message), patch.object(bench, "post", return_value=(reply, 0, end)),
                  self.assertRaisesRegex(ValueError, message)):
                bench.chat(None, "prompt", 0, 21, 128, stream=True)

    def test_eight_stream_decode_is_opt_in(self):
        self.assertNotIn("tutorial:8:0", bench.DEFAULT_CASES)
        with TemporaryDirectory() as directory:
            argv = ["benchmark", "--output", f"{directory}/report.json", "--repeats", "1",
                    "--cases", "tutorial:8:0"]
            with (patch.object(sys, "argv", argv), patch.object(bench, "chat"),
                  patch.object(bench, "decode", return_value={"case": "tutorial-c8-t0"}) as decode,
                  patch.object(sys, "stdout", new_callable=io.StringIO)):
                self.assertEqual(bench.main(), 0)
            self.assertEqual(decode.call_args.args[1:4], ("tutorial", 8, 0))

    def test_decode_uses_shared_wall_and_per_request_generation_time(self):
        def reply(args, prompt, temp, seed, cap, effort, start, stream):
            start()
            return {"start": seed, "end": seed + 2, "generation_ms": 500, "steps": 25,
                    "tokens": cap, "accepted": 75, "verified": 375}

        args = SimpleNamespace(max_tokens=101, stream_decode=False)
        with patch.object(bench, "chat", side_effect=reply):
            result = bench.decode(args, "code", 2, 1, 5)
        self.assertAlmostEqual(result["wall_tps"], 202 / 3)
        self.assertEqual(result["decode_tps"], 200)
        self.assertEqual(result["decode_ms_per_token"], 5)
        self.assertEqual(result["acceptance"], 4)
        self.assertEqual(result["step_ms"], 20)
        self.assertEqual(result["verified_per_step"], 15)
        self.assertEqual(result["case"], "code-c2-t1")
        self.assertNotIn("stream_decode_tps", result)

    def test_no_spec_cli_reports_plain_decode_with_full_timing(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "report.json"
            argv = ["benchmark", "--output", str(path), "--repeats", "1", "--max-tokens", "2",
                    "--no-spec", "--cases", "code:1:0"]
            with (patch.object(sys, "argv", argv), patch.object(bench, "post", return_value=response()),
                  patch.object(sys, "stdout", new_callable=io.StringIO)):
                self.assertEqual(bench.main(), 0)
            report = json.loads(path.read_text())
        self.assertIs(report["plan"]["no_spec"], True)
        trial, = report["trials"]
        request, = trial["requests"]
        self.assertEqual((request["ttft_ms"], request["queue_ms"], request["tokens"]), (400, 8, 2))
        self.assertTrue(all(request[key] is None for key in ("draft", "accepted", "verified")))
        self.assertEqual(trial["decode_tps"], 50)
        self.assertEqual(trial["decode_ms_per_token"], 20)
        self.assertAlmostEqual(trial["wall_tps"], 2 / .428)
        self.assertEqual(report["summary"]["code-c1-t0"]["decode_ms_per_token"]["median"], 20)
        self.assertTrue({"step_ms", "acceptance", "verified_per_step"}.isdisjoint(trial))

    def test_no_spec_requires_full_generation_and_zero_speculation(self):
        plain = SimpleNamespace(max_tokens=2, stream_decode=False, no_spec=True)
        strict = SimpleNamespace(max_tokens=2, stream_decode=False, no_spec=False)
        zeros = dict.fromkeys(("num_spec_steps", "num_draft_tokens", "num_accepted_draft_tokens",
                               "num_verified_draft_tokens"), 0)
        reply = response()
        metrics = reply[0]["metrics"]
        with patch.object(bench, "post", return_value=reply):
            with self.assertRaisesRegex(ValueError, "invalid DFlash-2 metrics"):
                bench.decode(strict, "code", 1, 0, 1)
            metrics["speculative_decoding"] = zeros
            bench.decode(plain, "code", 1, 0, 1)
            short = SimpleNamespace(max_tokens=3, stream_decode=False, no_spec=True)
            with self.assertRaisesRegex(ValueError, "short generation"):
                bench.decode(short, "code", 1, 0, 1)
            for key, value in [(key, 1) for key in zeros] + [("num_spec_steps", False)]:
                metrics["speculative_decoding"] = dict(zeros, **{key: value})
                with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, "--no-spec requires"):
                    bench.decode(plain, "code", 1, 0, 1)

    def test_decode_stream_rate_uses_full_client_window_and_excludes_all_first_event_ids(self):
        def reply(args, prompt, temp, seed, cap, effort, start, stream):
            self.assertTrue(stream)
            start()
            return {"start": 10, "end": 18 + seed, "generation_ms": 500, "steps": 2, "tokens": cap,
                    "accepted": 3, "verified": 5, "stream_decode": {
                        "first_token_at": 11 + seed, "last_token_at": 15 + seed, "first_event_tokens": seed,
                    }}

        with patch.object(bench, "chat", side_effect=reply):
            row = bench.decode(SimpleNamespace(max_tokens=10, stream_decode=True), "code", 2, 1, 2)
        self.assertEqual(row["case"], "code-c2-t1")
        self.assertEqual(row["wall_tps"], 20 / 11)
        self.assertEqual(row["decode_tps"], 18)
        self.assertEqual(row["stream_decode_tps"], (20 - 2 - 3) / (18 - 13))
        self.assertEqual(bench.summary([row])["code-c2-t1"]["stream_decode_tps"]["median"], 3)
        with patch.object(bench, "chat", side_effect=reply):
            row = bench.decode(SimpleNamespace(max_tokens=10, stream_decode=True), "code", 1, 1, 2)
        self.assertEqual(row["stream_decode_tps"], (10 - 2) / 4)

    def test_decode_rejects_missing_or_invalid_streams(self):
        args = SimpleNamespace(max_tokens=5, stream_decode=True)
        base = {"start": 0, "end": 11, "generation_ms": 500, "steps": 2, "tokens": 5,
                "accepted": 3, "verified": 5}

        def timed(first, last, first_tokens=1):
            return dict(base, stream_decode={"first_token_at": first, "last_token_at": last,
                                             "first_event_tokens": first_tokens})

        invalid = [
            ([timed(1, 4), timed(4, 8)], "overlap"),
            ([timed(1, 4), timed(2, 8), timed(3, 10), timed(5, 9)], "overlap"),
            ([timed(1, 4), timed(3, 3, 5)], "all tokens in one event"),
            ([timed(1, 1, 5)], "all tokens in one event"),
            ([timed(1, 1, 2)], "positive decode window"),
            ([timed(1, 4), base], "missing streamed decode timing"),
            ([timed(1, 4, 6)], "event size"),
            ([timed(1, 12)], "invalid streamed decode timing"),
            ([timed(float("nan"), 4)], "invalid streamed decode timing"),
            ([dict(timed(1, 4), generation_ms=float("inf"))], "invalid decode timing"),
            ([dict(timed(1, 4), accepted=None)], "DFlash-2 metrics"),
            ([dict(timed(1, 4), tokens=4)], "short generation"),
        ]
        for rows, error in invalid:
            with (self.subTest(error=error, rows=rows), patch.object(bench, "chat", side_effect=rows),
                  self.assertRaisesRegex(ValueError, error)):
                bench.decode(args, "code", len(rows), 1, 1)

        with (patch.object(bench.ThreadPoolExecutor, "map", return_value=[timed(1, 4)]),
              self.assertRaisesRegex(ValueError, "missing decode requests")):
            bench.decode(args, "code", 2, 1, 1)

    def run_sustained(self, case, fault=None):
        args = SimpleNamespace(size=4096, max_tokens=512, delay=0.25)
        code_first = case == "code-first"
        order = ["code", "prefill"] if code_first else ["prefill", "code"]
        first_batch = 96 if code_first else 128
        answer = bench.needle(args.size, 21)[1]
        arrivals = []
        second_started = Rendezvous()
        clock = threading.local()

        def frame(received, **data):
            clock.now = received
            return b"data: " + json.dumps({"id": "test", **data}).encode()

        def tokens(received, count, text=""):
            return frame(received, choices=[{"delta": {"content": text}, "token_ids": [1] * count}])

        def post(_args, endpoint, prompt, start=None, observe=None, **options):
            if endpoint == "/tokenize":
                return {"count": len(prompt.split())}, None, None
            self.assertEqual(endpoint, "/v1/chat/completions")
            kind = "code" if prompt == bench.PROMPTS["code"] else "prefill"
            is_code = kind == "code"
            arrivals.append(kind)
            self.assertTrue(options["stream"])
            self.assertEqual(options["max_tokens"], 512 if is_code else 256)
            if start:
                start()
            if kind == order[1]:
                second_started.set()

            begin = 10 if kind == order[0] else 10.75
            if is_code:
                prompt_tokens = 20
                count = 511 if fault == "short" else 512
                ttft_ms, generation_ms = 125, 1250
                last, end = begin + 2, begin + 2.375
            else:
                self.assertIn(answer, prompt)
                self.assertEqual(len(prompt.split()), args.size)
                prompt_tokens = args.size + 1 if fault == "prompt" else args.size
                count = 2
                ttft_ms, generation_ms = (750, 62.5) if code_first else (1625, 125)
                end = 11.75 if code_first else 12
                last = end - 0.125
                if fault == "overlap":
                    end += 0.75

            def frames():
                if is_code:
                    yield frame(begin + 0.125, choices=[{"delta": {"role": "assistant"}}])
                    yield tokens(begin + 0.25, first_batch)
                    if code_first:
                        second_started.wait()
                    if fault == "error":
                        yield frame(begin + 0.375, error={"message": "offline stream failed"})
                    yield b": keep-alive"
                    yield tokens(begin + 0.625, 24)
                    yield tokens(begin + 1.5, 24)
                    yield tokens(last, count - first_batch - 48)
                else:
                    if not code_first:
                        second_started.wait()
                    yield tokens(last, count, answer)
                finish = "length" if is_code and fault != "short" else "stop"
                yield frame(last + 0.0625, choices=[{"delta": {}, "finish_reason": finish}])
                yield frame(last + 0.125, choices=[], usage={
                    "prompt_tokens": prompt_tokens, "completion_tokens": count,
                    "prompt_tokens_details": {"cached_tokens": 0},
                }, metrics={
                    "time_to_first_token_ms": ttft_ms, "queue_time_ms": 125,
                    "generation_time_ms": generation_ms,
                })
                yield b"data: [DONE]"

            def observe_code(received, cumulative):
                if cumulative == first_batch:
                    arrivals.append("first code token")
                observe(received, cumulative)

            return bench.read_stream(frames(), begin, observe_code if is_code else observe), begin, end

        with (patch.object(bench, "post", side_effect=post),
              patch.object(bench, "threading", SimpleNamespace(Event=Rendezvous)),
              patch.object(bench, "time", SimpleNamespace(perf_counter=lambda: clock.now, sleep=lambda _: None))):
            row = bench.trial(args, case, 21)
        expected = ["code", "first code token", "prefill"] if code_first else ["prefill", "code", "first code token"]
        self.assertEqual(arrivals, expected)
        return row

    def test_sustained_reports_multi_id_event_timing_in_both_arrival_orders(self):
        for case, reached_128, long_wall in (("code-first", 1500, 1000), ("prefill-first", 250, 2000)):
            with self.subTest(case=case):
                row = self.run_sustained(case)
                self.assertEqual(row["case"], case)
                self.assertEqual(
                    (row["code_ttft_ms"], row["code_128_ms"], row["code_last_ms"],
                     row["code_max_gap_ms"], row["long_wall_ms"]),
                    (250, reached_128, 2000, 875, long_wall),
                )
                code, prefill = row["requests"]
                self.assertEqual((code["tokens"], prefill["prompt"]), (512, 4096))

    def test_sustained_rejects_unconfirmed_overlap_and_invalid_streams(self):
        for case, fault, message in (
            ("code-first", "overlap", "prefill started during code decode"),
            ("prefill-first", "overlap", "entered the queue during long prefill"),
            ("code-first", "short", "short code generation"),
            ("prefill-first", "prompt", "unexpected prompt size"),
            ("code-first", "error", "offline stream failed"),
            ("prefill-first", "error", "offline stream failed"),
        ):
            with self.subTest(case=case, fault=fault), self.assertRaisesRegex(ValueError, message):
                self.run_sustained(case, fault)

    def test_sustained_rejects_finished_or_failed_lead_without_a_second_request(self):
        def submit(_executor, lead):
            future = Future()
            try:
                future.set_result(lead())
            except ValueError as exc:
                future.set_exception(exc)
            return future

        def reply(*_args, start=None, observe=None, **_kwargs):
            if start:
                start()
            if failure:
                raise ValueError("lead stream failed")
            if observe:
                observe(10.25, 512)
            return {}

        args = SimpleNamespace(size=4096, max_tokens=512, delay=0.25)
        for case in ("code-first", "prefill-first"):
            for failure in (False, True):
                message = "lead stream failed" if failure else "first request finished"
                with (self.subTest(case=case, failure=failure),
                      patch.object(bench, "exact_needle", return_value=("prompt", "437")),
                      patch.object(bench, "chat", side_effect=reply) as chat,
                      patch.object(bench, "threading", SimpleNamespace(Event=Rendezvous)),
                      patch.object(bench, "time", SimpleNamespace(sleep=lambda _: None)),
                      patch.object(bench.ThreadPoolExecutor, "submit", submit),
                      self.assertRaisesRegex(ValueError, message)):
                    bench.sustained(args, case, 21)
                chat.assert_called_once()

    def test_sustained_cli_rejects_caps_below_128(self):
        with TemporaryDirectory() as directory:
            for case in ("code-first", "prefill-first"):
                argv = ["benchmark", "--output", f"{directory}/report.json", "--max-tokens", "127", "--cases", case]
                with (self.subTest(case=case), patch.object(sys, "argv", argv),
                      patch.object(sys, "stderr", new_callable=io.StringIO) as stderr,
                      patch.object(bench, "chat") as chat, self.assertRaises(SystemExit) as exc):
                    bench.main()
                self.assertEqual(exc.exception.code, 2)
                self.assertIn("--max-tokens of at least 128", stderr.getvalue())
                chat.assert_not_called()

    def test_failed_trials_do_not_count_towards_medians(self):
        cases = [{"case": "code", "step_ms": 10}, {"case": "code", "step_ms": 20},
                 {"case": "code", "error": "failed", "step_ms": 0}]
        self.assertEqual(bench.summary(cases)["code"]["step_ms"],
                         {"median": 15, "min": 10, "max": 20, "n": 2})
        for row in ({"tokens": 100, "steps": 10, "generation_ms": 200},
                    {"tokens": 101, "steps": 0, "generation_ms": 200}):
            with patch.object(bench, "chat", return_value=row), self.assertRaises(ValueError):
                bench.decode(SimpleNamespace(max_tokens=101, stream_decode=False), "code", 1, 1, 1)
