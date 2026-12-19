import contextlib
import io
import json
import tempfile
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Barrier, Lock, Thread
from unittest.mock import patch

from scripts import quality_gate as gate


def openai_reply(probe, *, reasoning="fixture reasoning", call_id="call_123"):
    content = "42"
    if probe == "structured":
        content = '{"sum":42,"even":true}'
    if probe == "tool":
        content = None
    message = {"role": "assistant", "reasoning": reasoning, "content": content}
    choice = {"index": 0, "message": message, "finish_reason": "stop"}
    if probe == "tool":
        message["tool_calls"] = [{
            "id": call_id,
            "type": "function",
            "function": {
                "name": "record_observation",
                "arguments": '{"label":"cedar","count":7,"verified":false}',
            },
        }]
        choice["finish_reason"] = "tool_calls"
    return {
        "id": "chatcmpl-fixture", "model": "fixture", "object": "chat.completion",
        "choices": [choice],
        "usage": {"completion_tokens": 15, "completion_tokens_details": {"reasoning_tokens": 10}},
    }


def anthropic_reply():
    return {
        "id": "msg-fixture", "model": "fixture", "role": "assistant", "type": "message",
        "content": [{"type": "thinking", "thinking": "fixture thinking"}, {"type": "text", "text": "42"}],
        "stop_reason": "end_turn",
        "usage": {"output_tokens": 15},
    }


class ResponseTests(unittest.TestCase):
    def test_rejects_misidentified_or_conflicting_responses(self):
        for field, value in (("role", "user"), ("refusal", "declined"), ("reasoning_content", "other")):
            response = openai_reply("reasoning")
            response["choices"][0]["message"][field] = value
            errors = []
            gate.inspect_openai("reasoning", response, errors)
            self.assertTrue(errors, field)
        response = openai_reply("reasoning")
        response["usage"]["completion_tokens"] = 10
        errors = []
        gate.inspect_openai("reasoning", response, errors)
        self.assertIn("exceed", errors[0])
        for probe, response, field, value in (
            ("reasoning", openai_reply("reasoning"), "model", "different"),
            ("reasoning", openai_reply("reasoning"), "object", "error"),
            ("anthropic", anthropic_reply(), "type", "error"),
            ("anthropic", anthropic_reply(), "id", None),
            ("anthropic", anthropic_reply(), "role", "user"),
        ):
            response[field] = value
            path, body = gate.request_for(probe, "fixture")
            with patch.object(gate, "post", return_value=response):
                self.assertTrue(gate.sample("unused", path, body, 1, probe)["errors"], field)

    def test_openai_contracts(self):
        for probe in gate.PROBES:
            with self.subTest(probe=probe):
                errors = []
                _, _, count = gate.inspect_openai(probe, openai_reply(probe), errors)
                self.assertEqual(errors, [])
                self.assertEqual(count, 10)

    def test_tool_checks_all_calls_and_contract_errors(self):
        response = openai_reply("tool")
        choice = response["choices"][0]
        message = choice["message"]
        call = message["tool_calls"][0]
        message["tool_calls"].append({"id": "second", "type": "wrong"})
        message["content"] = "extra text"
        message["function_call"] = {}
        choice["finish_reason"] = "stop"
        call["function"] = {
            "name": "wrong",
            "arguments": '{"label":"pine","count":7.0,"verified":0,"extra":null}',
        }
        errors = []
        gate.inspect_openai("tool", response, errors)
        for expected in (
            "exactly one call", "tool call type", "tool function name", "tool arguments.label",
            "tool arguments.count", "tool arguments.verified", "unexpected keys",
            "finish_reason", "no visible text", "legacy function_call",
        ):
            with self.subTest(expected=expected):
                self.assertTrue(any(expected in error for error in errors), errors)

    def test_tool_arguments_must_be_unambiguous_json_string(self):
        for args in (
            {"label": "cedar", "count": 7, "verified": False},
            '{"label":"cedar","count":0,"count":7,"verified":false}',
            '{"label":"cedar","count":7,"verified":false} trailing',
            '{"label":"cedar","count":7,"verified":false,"extra":NaN}',
            '{"label":"cedar","verified":false}',
        ):
            with self.subTest(args=args):
                response = openai_reply("tool")
                response["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] = args
                errors = []
                gate.inspect_openai("tool", response, errors)
                self.assertTrue(any("tool arguments" in issue for issue in errors), errors)

    def test_structured_output_requires_both_reasoning_and_typed_visible_json(self):
        response = openai_reply("structured", reasoning=" ")
        response["choices"][0]["message"].update(content='{"sum":42,"even":1}', tool_calls=[{}])
        response["usage"]["completion_tokens_details"]["reasoning_tokens"] = True
        errors = []
        gate.inspect_openai("structured", response, errors)
        self.assertEqual(len(errors), 4, errors)
        self.assertTrue(any("structured content.even" in error for error in errors))
        self.assertTrue(any("reasoning_tokens must" in error for error in errors))

    def test_top_level_reasoning_usage_must_agree_with_nested_usage(self):
        response = openai_reply("reasoning")
        response["usage"]["reasoning_tokens"] = 20
        errors = []
        gate.inspect_openai("reasoning", response, errors)
        self.assertIn("reasoning token counts disagree", errors)
        response["usage"]["reasoning_tokens"] = 10
        errors.clear()
        gate.inspect_openai("reasoning", response, errors)
        self.assertEqual(errors, [])

    def test_aliases_do_not_replace_documented_response_fields(self):
        response = openai_reply("reasoning")
        message = response["choices"][0]["message"]
        message["reasoning_content"] = message.pop("reasoning")
        del response["usage"]["completion_tokens_details"]
        response["usage"]["reasoning_tokens"] = 10
        errors = []
        gate.inspect_openai("reasoning", response, errors)
        self.assertIn("message.reasoning", " ".join(errors))
        self.assertIn("completion_tokens_details.reasoning_tokens", " ".join(errors))

    def test_anthropic_validates_thinking_order_stop_and_usage(self):
        errors = []
        response = anthropic_reply()
        gate.inspect_anthropic(response, errors)
        self.assertEqual(errors, [])
        response["content"].reverse()
        response["stop_reason"] = "max_tokens"
        response["usage"]["output_tokens"] = 0
        gate.inspect_anthropic(response, errors)
        self.assertEqual(len(errors), 3, errors)

    def test_cold_requires_explicit_integer_zero_from_each_api(self):
        missing = object()
        for probe in ("reasoning", "anthropic"):
            path, body = gate.request_for(probe, "fixture")
            for value in (missing, None, False, True, 0.0, "0", -1, 5, 0):
                with self.subTest(probe=probe, value=value):
                    response = anthropic_reply() if probe == "anthropic" else openai_reply(probe)
                    usage = response["usage"]
                    if value is not missing:
                        if probe == "anthropic":
                            usage["cache_read_input_tokens"] = value
                        else:
                            usage["prompt_tokens_details"] = {"cached_tokens": value}
                    with patch.object(gate, "post", return_value=response):
                        row = gate.sample("unused", path, body, 1, probe)
                    expected = value if type(value) is int and value >= 0 else None
                    self.assertIs(type(row["cached_tokens"]), type(expected))
                    self.assertEqual(row["cached_tokens"], expected)
                    results = {probe: {"1": [row] * gate.SAMPLES}}
                    self.assertEqual(gate.compare_results(results, "fixture", None, (1,)), [])
                    issues = gate.compare_results(results, "fixture", None, (1,), cache_protocol="cold")
                    if expected == 0:
                        self.assertEqual(issues, [])
                    else:
                        self.assertEqual(len(issues), gate.SAMPLES)
                        self.assertTrue(all("cached_tokens must be integer 0" in issue for issue in issues))


class ConcurrencyTests(unittest.TestCase):
    def test_four_requests_reach_the_transport_together(self):
        counts = {1: 0, 4: 0}
        lock = Lock()
        together = Barrier(4, timeout=5)

        def fake_post(*_):
            with lock:
                lane = 1 if counts[1] < gate.SAMPLES else 4
                counts[lane] += 1
            if lane == 4:
                together.wait()
            return openai_reply("reasoning")

        with patch.object(gate, "post", side_effect=fake_post):
            results = gate.run_probes("unused", "fixture", 5, ("reasoning",))
        self.assertEqual(counts, {1: 4, 4: 4})
        self.assertEqual(gate.compare_results(results, "fixture", None), [])


class LiveGateFixtureTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.scratch = Path(scratch.name)
        self.lock = Lock()
        self.requests = []
        self.reasoning_drift = False
        self.visible_drift = False
        self.http_failure = False
        fixture = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                with fixture.lock:
                    n = len(fixture.requests)
                    fixture.requests.append((self.path, body, self.headers.get("anthropic-version")))
                if fixture.http_failure and n == 0:
                    self.send_error(503, "private fixture response")
                    return
                if self.path == "/v1/messages":
                    response = anthropic_reply()
                elif "tools" in body:
                    response = openai_reply("tool", call_id=f"unique_{n}")
                elif "response_format" in body:
                    response = openai_reply("structured")
                else:
                    response = openai_reply("reasoning")
                    message = response["choices"][0]["message"]
                    if fixture.reasoning_drift and n >= gate.SAMPLES * len(gate.PROBES):
                        message["reasoning"] = "changed reasoning" if n % 2 else "other reasoning"
                    if fixture.visible_drift:
                        message["content"] = " 42 " if n % 2 else "42"
                cached = 0 if "cache_salt" in body else 128
                if self.path == "/v1/messages":
                    response["usage"]["cache_read_input_tokens"] = cached
                else:
                    response["usage"]["prompt_tokens_details"] = {"cached_tokens": cached}
                raw = json.dumps(response).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{server.server_port}/v1/"
        self.addCleanup(server.server_close)
        thread = Thread(target=server.serve_forever)
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(server.shutdown)

    def run_gate(self, name, *args):
        path = self.scratch / name
        self.requests.clear()
        with contextlib.redirect_stdout(io.StringIO()):
            status = gate.main([
                "--base-url", self.url, "--model", "fixture", "--output", str(path),
                "--timeout", "5", *args,
            ])
        return status, path, json.loads(path.read_text())

    def test_live_cli_paths_temperature_usage_and_stable_baseline(self):
        status, baseline, report = self.run_gate("baseline.json", "--anthropic")
        self.assertEqual(status, 0, report["issues"])
        self.assertTrue(report["passed"])
        self.assertEqual(report["cache_protocol"], "shared")
        self.assertEqual(len(self.requests), 32)
        for path, body, version in self.requests:
            self.assertEqual(body["model"], "fixture")
            self.assertEqual(body["temperature"], 0.0)
            self.assertNotIn("cache_salt", body)
            if path == "/v1/messages":
                self.assertEqual(version, "2023-06-01")
                self.assertEqual(body["thinking"], {"type": "enabled", "budget_tokens": 1024})
            else:
                self.assertEqual(path, "/v1/chat/completions")
                self.assertEqual(body["reasoning_effort"], "low")
                if "tools" in body:
                    self.assertEqual(body["tool_choice"], "auto")
                if "response_format" in body:
                    self.assertTrue(body["response_format"]["json_schema"]["strict"])
        for lanes in report["samples"].values():
            self.assertEqual(set(lanes), {"1", "4"})
            for rows in lanes.values():
                self.assertEqual(len(rows), 4)
                for row in rows:
                    self.assertEqual(row["cached_tokens"], 128)
                    self.assertEqual(len(row["reasoning_sha256"]), 64)
                    self.assertEqual(len(row["output_sha256"]), 64)
        self.assertNotIn("fixture reasoning", json.dumps(report))
        self.assertNotIn("unique_", json.dumps(report))
        status, _, report = self.run_gate("current.json", "--anthropic", "--baseline", str(baseline))
        self.assertEqual(status, 0, report["issues"])

    def test_cold_cli_uses_unique_salts_and_checks_the_baseline_protocol(self):
        status, baseline, report = self.run_gate("cold.json", "--anthropic", "--cold")
        self.assertEqual(status, 0, report["issues"])
        self.assertEqual(report["cache_protocol"], "cold")
        salts = [body["cache_salt"] for _, body, _ in self.requests]
        self.assertEqual(len(salts), 32)
        self.assertEqual(len(set(salts)), len(salts))
        self.assertTrue(all(isinstance(salt, str) and salt for salt in salts))
        status, _, replay = self.run_gate("replay.json", "--anthropic", "--cold", "--baseline", str(baseline))
        self.assertEqual(status, 0, replay["issues"])
        self.assertTrue(set(salts).isdisjoint(body["cache_salt"] for _, body, _ in self.requests))
        for lanes in replay["samples"].values():
            for rows in lanes.values():
                self.assertEqual([row["cached_tokens"] for row in rows], [0] * gate.SAMPLES)

        status, _, shared = self.run_gate("shared.json", "--anthropic", "--baseline", str(baseline))
        self.assertEqual(status, 1)
        self.assertEqual(shared["issues"], ["baseline cache protocol does not match"])

        baseline_row = report["samples"]["reasoning"]["1"][0]
        for value in (False, 1, None):
            with self.subTest(value=value):
                if value is None:
                    del baseline_row["cached_tokens"]
                else:
                    baseline_row["cached_tokens"] = value
                baseline.write_text(json.dumps(report))
                issues = gate.compare_results(replay["samples"], "fixture", baseline, cache_protocol="cold")
                self.assertEqual(issues, [
                    "baseline reasoning C=1 sample 1: cached_tokens must be integer 0 for cold runs",
                ])

    def test_only_legacy_version_one_may_omit_the_protocol_for_shared_runs(self):
        status, baseline, report = self.run_gate("shared.json", "--serial")
        self.assertEqual(status, 0, report["issues"])
        status, _, cold = self.run_gate("cold.json", "--serial", "--cold", "--baseline", str(baseline))
        self.assertEqual(status, 1)
        self.assertEqual(cold["issues"], ["baseline cache protocol does not match"])

        del report["cache_protocol"]
        baseline.write_text(json.dumps(report))
        status, _, shared = self.run_gate("untagged.json", "--serial", "--baseline", str(baseline))
        self.assertEqual(status, 1)
        self.assertEqual(shared["issues"], ["baseline cache protocol does not match"])

        report["version"] = 1
        for lanes in report["samples"].values():
            for row in lanes["1"]:
                del row["cached_tokens"]
        baseline.write_text(json.dumps(report))
        status, _, shared = self.run_gate("legacy-shared.json", "--serial", "--baseline", str(baseline))
        self.assertEqual(status, 0, shared["issues"])
        status, _, cold = self.run_gate("legacy-cold.json", "--serial", "--cold", "--baseline", str(baseline))
        self.assertEqual(status, 1)
        self.assertEqual(cold["issues"], ["baseline cache protocol does not match"])

    def test_reports_reasoning_and_visible_drift_even_with_a_failed_baseline(self):
        self.http_failure = True
        status, baseline, previous = self.run_gate("failed.json")
        self.assertEqual(status, 1)
        self.assertTrue(any("HTTP 503" in issue for issue in previous["issues"]))
        self.assertNotIn("private fixture response", json.dumps(previous))

        self.http_failure = False
        self.reasoning_drift = True
        self.visible_drift = True
        status, _, report = self.run_gate("current.json", "--baseline", str(baseline))
        self.assertEqual(status, 1)
        issues = "\n".join(report["issues"])
        self.assertIn("baseline gate did not pass", issues)
        self.assertIn("HTTP 503", issues)
        self.assertIn("current reasoning C=4: 2 distinct fingerprint pairs", issues)
        self.assertIn("reasoning C=1 vs C=4: reasoning_sha256", issues)
        self.assertIn("reasoning C=1 baseline vs current: output_sha256", issues)
        self.assertIn("reasoning C=4 baseline vs current: reasoning_sha256, output_sha256", issues)

    def test_malformed_baseline_still_reports_current_failures(self):
        baseline = self.scratch / "broken.json"
        baseline.write_text("{", encoding="utf-8")
        self.http_failure = True
        status, _, report = self.run_gate("current.json", "--baseline", str(baseline))
        self.assertEqual(status, 1)
        self.assertEqual(len(self.requests), 24)
        self.assertTrue(any("baseline could not be read" in issue for issue in report["issues"]))
        self.assertTrue(any("HTTP 503" in issue for issue in report["issues"]))

    def test_serial_replay_rejects_mismatched_comparisons(self):
        status, baseline, report = self.run_gate("serial.json", "--serial")
        self.assertEqual(status, 0, report["issues"])
        self.assertEqual(len(self.requests), 12)
        self.assertTrue(all(set(lanes) == {"1"} for lanes in report["samples"].values()))
        status, _, replay = self.run_gate("replay.json", "--serial", "--baseline", str(baseline))
        self.assertEqual(status, 0, replay["issues"])
        status, _, mixed = self.run_gate("both.json", "--baseline", str(baseline))
        self.assertEqual(status, 1)
        self.assertIn("concurrency levels", " ".join(mixed["issues"]))
        report["temperature"] = 1.0
        baseline.write_text(json.dumps(report))
        status, _, replay = self.run_gate("hot.json", "--serial", "--baseline", str(baseline))
        self.assertEqual(status, 1)
        self.assertIn("temperature", " ".join(replay["issues"]))

    def test_usage_drift_and_contradictory_baseline_fail_even_with_matching_hashes(self):
        status, baseline, report = self.run_gate("original.json", "--serial")
        self.assertEqual(status, 0)
        for row in report["samples"]["reasoning"]["1"]:
            row["reasoning_tokens"] += 1
        baseline.write_text(json.dumps(report))
        status, _, replay = self.run_gate("counts.json", "--serial", "--baseline", str(baseline))
        self.assertEqual(status, 1)
        self.assertIn("reasoning_tokens differ", " ".join(replay["issues"]))
        report["issues"] = ["inconsistent status"]
        report["samples"]["reasoning"]["1"][0]["reasoning_tokens"] = True
        baseline.write_text(json.dumps(report))
        status, _, replay = self.run_gate("invalid.json", "--serial", "--baseline", str(baseline))
        self.assertEqual(status, 1)
        self.assertIn("baseline gate did not pass", replay["issues"])
        self.assertIn("invalid reasoning_tokens", " ".join(replay["issues"]))


if __name__ == "__main__":
    unittest.main()
