"""Probe an already running Muse Glimmer server and write a fingerprint report."""

import argparse
import hashlib
import json
import math
import sys
import uuid
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
from pathlib import Path
from threading import Barrier
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

VERSION = 2
SAMPLES = 4
LANES = (1, 4)
FIELDS = ("reasoning_sha256", "output_sha256")
TOOL = "record_observation"
TOOL_ARGS = {"label": "cedar", "count": 7, "verified": False}
STRUCTURED = {"sum": 42, "even": True}
ANSWER_PROMPT = "Add 17 and 25. Reply with only the decimal answer."
PROBES = ("reasoning", "tool", "structured")


def schema(expected):
    types = {str: "string", int: "integer", bool: "boolean"}
    return {
        "type": "object",
        "properties": {key: {"type": types[type(value)]} for key, value in expected.items()},
        "required": list(expected),
        "additionalProperties": False,
    }


def request_for(probe, model):
    body = {"model": model, "temperature": 0.0, "max_tokens": 2048}
    prompt = ANSWER_PROMPT
    if probe == "anthropic":
        body["thinking"] = {"type": "enabled", "budget_tokens": 1024}
        path = "/messages"
    else:
        body["reasoning_effort"] = "low"
        path = "/chat/completions"
        if probe == "tool":
            prompt = (
                "Call record_observation exactly once with label cedar, count 7, "
                "and verified false. Do not write a separate text reply."
            )
            body["tools"] = [{"type": "function", "function": {
                "name": TOOL, "parameters": schema(TOOL_ARGS),
            }}]
            body["tool_choice"] = "auto"
        elif probe == "structured":
            prompt = "Add 17 and 25 and decide whether the sum is even. Return JSON with sum and even."
            body["response_format"] = {"type": "json_schema", "json_schema": {
                "name": "arithmetic_result", "strict": True, "schema": schema(STRUCTURED),
            }}
    body["messages"] = [{"role": "user", "content": prompt}]
    return path, body


def parse_json(raw):
    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate JSON object key")
            result[key] = value
        return result

    def reject_constant(_):
        raise ValueError("nonstandard JSON number")

    return json.loads(raw, object_pairs_hook=unique_object, parse_constant=reject_constant)


def post(base_url, path, body, timeout):
    headers = {"Content-Type": "application/json"}
    if path == "/messages":
        headers["anthropic-version"] = "2023-06-01"
    request = Request(base_url + path, data=json.dumps(body).encode(), headers=headers)
    try:
        with urlopen(request, timeout=timeout) as response:
            return parse_json(response.read())
    except HTTPError as exc:
        exc.close()
        raise ValueError(f"HTTP {exc.code}") from exc


def obj(value):
    return value if isinstance(value, dict) else {}


def nonempty_text(value):
    return isinstance(value, str) and bool(value.strip())


def positive_int(value):
    return type(value) is int and value > 0


def check_fields(raw, expected, label, errors):
    try:
        value = parse_json(raw) if isinstance(raw, str) else None
    except (ValueError, RecursionError) as exc:
        errors.append(f"{label}: {exc}")
        return
    if not isinstance(value, dict):
        errors.append(f"{label} must be a JSON object encoded as a string")
        return
    if value.keys() - expected.keys():
        errors.append(f"{label} has unexpected keys")
    for key, target in expected.items():
        actual = value.get(key)
        if type(actual) is not type(target) or actual != target:
            errors.append(f"{label}.{key} must equal {target!r} with the same JSON type")


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode("ascii")).hexdigest()


def inspect_openai(probe, response, errors):
    if response.get("object") != "chat.completion":
        errors.append("expected a chat.completion response")
    choices = response.get("choices")
    if not isinstance(choices, list) or len(choices) != 1:
        errors.append("choices must contain exactly one entry")
    choice = obj(choices[0]) if isinstance(choices, list) and choices else {}
    if type(choice.get("index")) is not int or choice.get("index") != 0:
        errors.append("expected choice index 0")
    message = obj(choice.get("message"))
    if message.get("role") != "assistant" or message.get("refusal") is not None:
        errors.append("expected an assistant response without a refusal")
    reasoning = message.get("reasoning")
    if message.get("reasoning_content") is not None and message["reasoning_content"] != reasoning:
        errors.append("reasoning and reasoning_content disagree")
    if not nonempty_text(reasoning):
        errors.append("message.reasoning must be nonempty text")
    content = message.get("content")
    calls = message.get("tool_calls")
    if message.get("function_call") is not None:
        errors.append("unexpected legacy function_call")
    expected_finish = "tool_calls" if probe == "tool" else "stop"
    if choice.get("finish_reason") != expected_finish:
        errors.append(f"finish_reason must be {expected_finish!r}")

    call_output = []
    if probe == "tool":
        if content is not None and not (isinstance(content, str) and not content.strip()):
            errors.append("tool reply must have no visible text")
        if not isinstance(calls, list) or len(calls) != 1:
            errors.append("tool_calls must contain exactly one call")
        for entry in calls if isinstance(calls, list) else ():
            call = obj(entry)
            function = obj(call.get("function"))
            if call.get("type") != "function":
                errors.append("tool call type must be 'function'")
            if not nonempty_text(call.get("id")):
                errors.append("tool call id must be nonempty text")
            if function.get("name") != TOOL:
                errors.append(f"tool function name must be {TOOL!r}")
            check_fields(function.get("arguments"), TOOL_ARGS, "tool arguments", errors)
            call_output.append([call.get("type"), function.get("name"), function.get("arguments")])
    else:
        if calls is not None and calls != []:
            errors.append("unexpected tool_calls")
        if probe == "structured":
            check_fields(content, STRUCTURED, "structured content", errors)
        elif not isinstance(content, str) or content.strip() != "42":
            errors.append("visible answer must be '42'")

    usage = obj(response.get("usage"))
    details = obj(usage.get("completion_tokens_details"))
    count = details.get("reasoning_tokens")
    if "reasoning_tokens" in usage and (
        not positive_int(usage["reasoning_tokens"]) or usage["reasoning_tokens"] != count
    ):
        errors.append("reasoning token counts disagree")
    if not positive_int(count):
        errors.append("usage.completion_tokens_details.reasoning_tokens must be a positive integer")
    completion = usage.get("completion_tokens")
    if not positive_int(completion) or (positive_int(count) and count >= completion):
        errors.append("completion_tokens must be positive and exceed reasoning_tokens")
    return reasoning, [content, call_output], count


def inspect_anthropic(response, errors):
    if response.get("type") != "message" or response.get("role") != "assistant":
        errors.append("expected an assistant message")
    raw_blocks = response.get("content")
    blocks = [obj(block) for block in raw_blocks] if isinstance(raw_blocks, list) else []
    if [block.get("type") for block in blocks] != ["thinking", "text"]:
        errors.append("content must contain one thinking block followed by one text block")
    reasoning = [block.get("thinking") for block in blocks if block.get("type") == "thinking"]
    visible = [block.get("text") for block in blocks if block.get("type") == "text"]
    if not reasoning or not all(map(nonempty_text, reasoning)):
        errors.append("thinking must be nonempty text")
    if len(visible) != 1 or not isinstance(visible[0], str) or visible[0].strip() != "42":
        errors.append("visible answer must be '42'")
    if response.get("stop_reason") != "end_turn":
        errors.append("stop_reason must be 'end_turn'")
    if not positive_int(obj(response.get("usage")).get("output_tokens")):
        errors.append("output_tokens must be a positive integer")
    return reasoning, visible, None


def sample(base_url, path, body, timeout, probe):
    errors = []
    try:
        response = post(base_url, path, body, timeout)
    except (OSError, HTTPException, ValueError, RecursionError) as exc:
        return {"errors": [f"request failed ({type(exc).__name__}): {exc}"], "cached_tokens": None}
    if not isinstance(response, dict) or "error" in response:
        return {"errors": ["API response must be an object without an error field"], "cached_tokens": None}
    if response.get("model") != body["model"] or not nonempty_text(response.get("id")):
        errors.append("expected the requested model and a nonempty response id")
    usage = obj(response.get("usage"))
    if probe == "anthropic":
        reasoning, output, count = inspect_anthropic(response, errors)
        cached = usage.get("cache_read_input_tokens")
    else:
        reasoning, output, count = inspect_openai(probe, response, errors)
        cached = obj(usage.get("prompt_tokens_details")).get("cached_tokens")
    cached_tokens = cached if type(cached) is int and cached >= 0 else None
    try:
        return {
            "errors": errors,
            "reasoning_sha256": fingerprint(reasoning),
            "output_sha256": fingerprint(output),
            "reasoning_tokens": count if positive_int(count) else None,
            "cached_tokens": cached_tokens,
        }
    except RecursionError:
        return {
            "errors": [*errors, "response fields are too deeply nested to fingerprint"],
            "cached_tokens": cached_tokens,
        }


def run_probes(base_url, model, timeout, probes, concurrency_levels=LANES, *, cold=False):
    def synchronized_sample(_):
        sample_body = {**body, "cache_salt": uuid.uuid4().hex} if cold else body
        start.wait()
        return sample(base_url, path, sample_body, timeout, probe)

    results = {probe: {} for probe in probes}
    for concurrency in concurrency_levels:
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            for probe in probes:
                path, body = request_for(probe, model)
                start = Barrier(concurrency)
                results[probe][str(concurrency)] = list(pool.map(synchronized_sample, range(SAMPLES)))
    return results


def collect_fingerprints(results, label, issues, concurrency_levels, cache_protocol):
    cohorts = {}
    for probe, lanes in results.items():
        if obj(lanes).keys() != set(map(str, concurrency_levels)):
            issues.append(f"{label} {probe}: concurrency levels do not match")
        for lane in map(str, concurrency_levels):
            group = f"{label} {probe} C={lane}"
            rows = obj(lanes).get(lane)
            if not isinstance(rows, list) or len(rows) != SAMPLES:
                issues.append(f"{group}: expected {SAMPLES} samples")
            pairs = set()
            for index, row in enumerate(rows if isinstance(rows, list) else (), 1):
                row = obj(row)
                sample_label = f"{group} sample {index}"
                errors = row.get("errors")
                if not isinstance(errors, list) or not all(isinstance(e, str) for e in errors):
                    issues.append(f"{sample_label}: invalid sample errors")
                else:
                    issues.extend(f"{sample_label}: {error}" for error in errors)

                cached_tokens = row.get("cached_tokens")
                if cache_protocol == "cold" and (type(cached_tokens) is not int or cached_tokens != 0):
                    issues.append(f"{sample_label}: cached_tokens must be integer 0 for cold runs")

                pair = tuple(row.get(field) for field in FIELDS)
                count = row.get("reasoning_tokens")
                if probe == "anthropic":
                    count = None  # Messages reports a total, not a separate reasoning count.
                elif not positive_int(count):
                    if not errors:
                        issues.append(f"{sample_label}: missing or invalid reasoning_tokens")
                    continue
                if all(
                    isinstance(value, str) and len(value) == 64
                    and all(char in "0123456789abcdef" for char in value)
                    for value in pair
                ):
                    pairs.add((*pair, count))
                elif not errors or any(field in row for field in FIELDS):
                    issues.append(f"{sample_label}: missing or invalid fingerprints")
            cohorts[probe, lane] = pairs
            if len(pairs) > 1:
                issues.append(f"{group}: {len(pairs)} distinct fingerprint pairs across samples")
    return cohorts


def compare(left, right, label, issues):
    if left == right:
        return
    # Compare pairs so that changes in how reasoning and visible outputs co-occur are visible.
    fields = [
        field for i, field in enumerate((*FIELDS, "reasoning_tokens"))
        if {pair[i] for pair in left} != {pair[i] for pair in right}
    ]
    changed = ", ".join(fields) if fields else "pairing of reasoning and output hashes"
    issues.append(f"{label}: {changed} differ ({len(left - right)} left-only, {len(right - left)} right-only)")


def compare_results(results, model, baseline_path, concurrency_levels=LANES, *, cache_protocol="shared"):
    issues = []
    current = collect_fingerprints(results, "current", issues, concurrency_levels, cache_protocol)
    if 4 in concurrency_levels:
        for probe in results:
            compare(current[probe, "1"], current[probe, "4"], f"{probe} C=1 vs C=4", issues)
    if baseline_path is None:
        return issues
    try:
        baseline = parse_json(baseline_path.read_bytes())
    except (OSError, ValueError, RecursionError) as exc:
        issues.append(f"baseline could not be read: {exc}")
        return issues
    if not isinstance(baseline, dict):
        issues.append("baseline must be a JSON object")
        return issues
    version = baseline.get("version")
    baseline_protocol = baseline.get("cache_protocol")
    if type(version) is int and version == 1 and "cache_protocol" not in baseline:
        baseline_protocol = "shared"
    elif type(version) is not int or version != VERSION:
        issues.append("baseline report version does not match")
    if baseline_protocol != cache_protocol:
        issues.append("baseline cache protocol does not match")
    if baseline.get("model") != model:
        issues.append("baseline model does not match")
    if type(baseline.get("temperature")) not in (int, float) or baseline["temperature"] != 0:
        issues.append("baseline temperature must be zero")
    if baseline.get("passed") is not True or baseline.get("issues") != []:
        issues.append("baseline gate did not pass")
        if isinstance(baseline.get("issues"), list):
            issues.extend(
                f"baseline report: {issue}" for issue in baseline["issues"] if isinstance(issue, str)
            )
    prior_results = obj(baseline.get("samples"))
    if prior_results.keys() != results.keys():
        issues.append(
            f"baseline probe set differs (missing: {sorted(results.keys() - prior_results.keys())}, "
            f"extra: {sorted(prior_results.keys() - results.keys())})"
        )
    prior = collect_fingerprints(prior_results, "baseline", issues, concurrency_levels, baseline_protocol)
    if baseline_protocol == cache_protocol:
        for probe, lane in sorted(current.keys() & prior.keys()):
            compare(prior[probe, lane], current[probe, lane], f"{probe} C={lane} baseline vs current", issues)
    return issues


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True, help="server URL, optionally ending in /v1")
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True, type=Path, help="JSON report path in scratch")
    parser.add_argument("--baseline", type=Path, help="earlier JSON report to compare against")
    parser.add_argument("--anthropic", action="store_true", help="also probe /v1/messages thinking")
    parser.add_argument("--cold", action="store_true", help="salt each request and require zero cached tokens")
    parser.add_argument("--serial", action="store_true",
                        help="compare C=1 only, without testing batch invariance")
    parser.add_argument("--timeout", type=float, default=60, help="per-request timeout in seconds")
    args = parser.parse_args(argv)
    try:
        url = urlsplit(args.base_url)
        _ = url.port  # Treat malformed or out-of-range ports as CLI errors.
    except ValueError:
        parser.error("--base-url is invalid")
    if (
        url.scheme not in ("http", "https") or not url.hostname or url.username is not None
        or url.query or url.fragment or url.path.rstrip("/") not in ("", "/v1")
    ):
        parser.error("--base-url must be an HTTP(S) server URL, optionally ending in /v1")
    if not args.model.strip():
        parser.error("--model must be nonempty")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be positive and finite")
    if args.baseline and args.output.resolve() == args.baseline.resolve():
        parser.error("--output must differ from --baseline")
    base_url = f"{url.scheme}://{url.netloc}/v1"
    probes = (*PROBES, "anthropic") if args.anthropic else PROBES
    levels = (1,) if args.serial else LANES
    cache_protocol = "cold" if args.cold else "shared"
    results = run_probes(base_url, args.model, args.timeout, probes, levels, cold=args.cold)
    issues = compare_results(results, args.model, args.baseline, levels, cache_protocol=cache_protocol)
    report = {
        "version": VERSION,
        "cache_protocol": cache_protocol,
        "base_url": base_url,
        "model": args.model,
        "temperature": 0.0,
        "baseline": str(args.baseline) if args.baseline else None,
        "passed": not issues,
        "issues": issues,
        "samples": results,
    }
    try:
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    except OSError as exc:
        print(f"Could not write JSON report: {exc}", file=sys.stderr)
        return 2
    print(f"{'FAIL' if issues else 'PASS'} ({len(issues)} issues). Report written to {args.output}.")
    return int(bool(issues))


if __name__ == "__main__":
    sys.exit(main())
