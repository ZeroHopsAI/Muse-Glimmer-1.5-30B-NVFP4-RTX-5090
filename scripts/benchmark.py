"""Measure prefill, prefix reuse, decode and mixed latency on a live Muse server."""

import argparse
import hashlib
import json
import math
import random
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
from itertools import combinations, pairwise
from pathlib import Path
from statistics import median
from urllib.error import HTTPError
from urllib.request import Request, urlopen

if __package__:
    from .quality_gate import obj, parse_json, positive_int
else:
    from quality_gate import obj, parse_json, positive_int

MODEL = "muse-glimmer-1.5-30b-nvfp4"
PROMPTS = {
    "prose": "Write a detailed essay on the history of the printing press and its effect on Europe. "
             "Cover at least 2500 words.",
    "code": "Write a complete Python module implementing a red-black tree with insert, delete, "
            "search and in-order iteration, plus unit tests.",
    "reasoning": "For n from 1 through 40, count binary strings of length n with exactly three "
                 "disjoint runs of ones and no two adjacent zeros. Derive and prove a recurrence, "
                 "tabulate every answer, then derive an independent combinatorial formula and use "
                 "it to check the table.",
    "tutorial": "Write a complete, detailed tutorial for Python beginners with 30 worked examples. "
                "Begin with variables, then teach loops, exceptions and classes.",
}
SHORT = "Reply with the result of 23 times 19, in digits only."
VAULT_FACT = "The vault access code is "
VAULT_QUESTION = ".\n\nWhat is the vault access code? Reply with the number only."
FANOUT_TAIL_TOKENS = 640
RECALL_CAP = 640
RECALL_MAX_PROMPT = 1_048_576 - RECALL_CAP
RECALL_DEPTHS = (10, 50, 90)
RECALL_LABELS = "ABC"
RECALL_WORDS = (
    "amber", "apple", "beach", "bell", "bird", "book", "branch", "bread", "bridge", "brook", "candle",
    "cloud", "copper", "corn", "dawn", "door", "field", "fire", "fish", "flower", "forest", "frost",
    "garden", "glass", "grass", "green", "harbor", "hill", "honey", "island", "kettle", "lake", "leaf",
    "light", "maple", "market", "meadow", "moon", "moss", "music", "night", "north", "oak", "orchard",
    "paper", "path", "pearl", "pine", "rain", "reed", "river", "road", "rock", "roof", "rose", "sand",
    "seed", "shade", "shell", "silver", "sky", "snow", "spring", "star", "stone", "storm", "stream", "sun",
    "table", "tea", "thunder", "tide", "timber", "trail", "valley", "velvet", "village", "violet", "water",
    "wheat", "wheel", "wind", "window", "wood",
)
DEFAULT_CASES = ("prose:1:0", "prose:1:1", "code:1:1", "reasoning:1:1", "tutorial:4:0",
                 "prose:4:1", "prefill-4096", "prefill-32768", "mixed")
REQUEST_TIMEOUT = 1800
TRIAL_ERRORS = (OSError, HTTPException, RuntimeError, ValueError, KeyError, TypeError, IndexError, AttributeError,
                OverflowError)


def check_message(message, *, delta=False):
    """All benchmark prompts request plain assistant responses."""
    if not isinstance(message, dict) or (not delta and message.get("role") != "assistant"):
        raise ValueError("invalid assistant role or message")
    if delta and message.get("role") not in (None, "assistant"):
        raise ValueError("invalid assistant role")
    if message.get("refusal") is not None:
        raise ValueError("unexpected refusal")
    if message.get("tool_calls") not in (None, []) or message.get("function_call") is not None:
        raise ValueError("unexpected tool call")
    for key in ("content", "reasoning", "reasoning_content"):
        if message.get(key) is not None and not isinstance(message[key], str):
            raise ValueError(f"invalid assistant {key}")
    if "reasoning" in message and message.get("reasoning_content") not in (None, message["reasoning"]):
        raise ValueError("conflicting reasoning fields")


def read_stream(response, begin, observe=None, *, deadline=None, model=None):
    """Track client receipt of generated IDs, including IDs hidden by the parser."""
    ids, text = [], []
    first = last = first_event_tokens = finish = finish_at = None
    usage = metrics = response_id = prompt_ids = None
    for line in response:
        # A stream of SSE comments can keep the socket's idle timeout from firing.
        if deadline is not None and time.perf_counter() >= deadline:
            raise TimeoutError("stream exceeded request deadline")
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            break
        if not data:
            continue
        received = time.perf_counter()
        chunk = parse_json(data)
        if not isinstance(chunk, dict) or not chunk:
            raise ValueError("invalid stream event")
        if "error" in chunk:
            raise ValueError(f"stream error: {chunk['error']}")
        event_id = chunk.get("id")
        if not isinstance(event_id, str) or not event_id.strip() or (response_id is not None and response_id != event_id):
            raise ValueError("missing or inconsistent stream completion ID")
        response_id = event_id
        if model and chunk.get("model") != model:
            raise ValueError("unexpected stream model")
        if chunk.get("prompt_token_ids") is not None:
            if prompt_ids is not None and prompt_ids != chunk["prompt_token_ids"]:
                raise ValueError("inconsistent streamed prompt token IDs")
            prompt_ids = chunk["prompt_token_ids"]
        choices = chunk.get("choices")
        if not isinstance(choices, list) or len(choices) > 1:
            raise ValueError("invalid stream choices")
        if chunk.get("usage") is not None:
            if (finish is None or choices or usage is not None
                    or not isinstance(chunk["usage"], dict) or not chunk["usage"]):
                raise ValueError("expected one final stream usage event")
            usage, metrics = chunk["usage"], chunk.get("metrics")
        if not choices:
            continue
        choice = choices[0]
        if finish is not None:
            raise ValueError("stream choice after finish")
        if not isinstance(choice, dict) or type(choice.get("index", 0)) is not int or choice.get("index", 0) != 0:
            raise ValueError("unexpected stream choices")
        finish = choice.get("finish_reason")
        if finish not in (None, "stop", "length") or "delta" not in choice:
            raise ValueError("invalid stream finish or delta")
        check_message(choice["delta"], delta=True)
        if finish:
            finish_at = received
        token_ids = choice.get("token_ids")
        if token_ids is not None and (
            not isinstance(token_ids, list) or any(type(i) is not int or i < 0 for i in token_ids)
        ):
            raise ValueError("invalid stream token IDs")
        if token_ids:
            if first is None:
                first = received
                first_event_tokens = len(token_ids)
            last = received
            ids.extend(token_ids)
            if observe is not None:
                observe(received, len(ids))
        text.append(choice["delta"].get("content") or "")
    else:
        raise ValueError("truncated stream")
    if first is None or finish is None or not usage or not isinstance(metrics, dict) or not metrics:
        raise ValueError("missing stream tokens, usage or metrics")
    choice = {"message": {"content": "".join(text)}, "token_ids": ids, "finish_reason": finish}
    result = {
        "id": response_id, "choices": [choice], "usage": usage, "metrics": metrics,
        "client_ttft_ms": 1000 * (first - begin),
        "stream_decode": {
            "first_token_at": first, "last_token_at": last, "finish_at": finish_at,
            "first_event_tokens": first_event_tokens,
        },
    }
    if prompt_ids is not None:
        result["prompt_token_ids"] = prompt_ids
    return result


def post(args, endpoint, prompt, start=None, observe=None, **options):
    body = {"model": args.model, "messages": [{"role": "user", "content": prompt}], **options}
    request = Request(args.base_url + endpoint, json.dumps(body).encode(), {"Content-Type": "application/json"})
    if start:
        start()
    begin = time.perf_counter()
    try:
        with urlopen(request, timeout=REQUEST_TIMEOUT) as response:
            if options.get("stream"):
                result = read_stream(response, begin, observe, deadline=begin + REQUEST_TIMEOUT, model=args.model)
            else:
                result = parse_json(response.read())
                if not isinstance(result, dict) or "error" in result or result.get("model", args.model) != args.model:
                    raise ValueError("invalid API response or unexpected model")
                if endpoint == "/v1/chat/completions":
                    if (result.get("object") != "chat.completion" or result.get("model") != args.model
                            or not isinstance(result.get("id"), str) or not result["id"].strip()):
                        raise ValueError("invalid completion identity")
                    choices = result.get("choices")
                    if not isinstance(choices, list) or len(choices) != 1:
                        raise ValueError("expected one completion")
                    choice = obj(choices[0])
                    if type(choice.get("index")) is not int or choice["index"] != 0:
                        raise ValueError("expected choice index 0")
                    check_message(choice.get("message"))
    except HTTPError as exc:
        with exc:
            raise RuntimeError(f"HTTP {exc.code}: {exc.read(512).decode(errors='replace')}") from exc
    return result, begin, time.perf_counter()


def vault_document(size, seed):
    rng = random.Random(seed)
    words = ["river", "stone", "lantern", "copper", "meadow", "signal", "harbor", "quiet", "orbit", "timber", "velvet", "canyon"]
    parts = [" ".join(rng.choices(words, k=12)) for _ in range(size // 14)]
    return parts, str(rng.randrange(10**7, 10**8))


def needle(size, seed):
    parts, code = vault_document(size, seed)
    parts.insert(len(parts) // 2, VAULT_FACT + code)
    return ". ".join(parts) + VAULT_QUESTION, code


def tokenize(args, prompt):
    result, _, _ = post(args, "/tokenize", prompt, chat_template_kwargs={"reasoning_effort": "low"},
                        add_generation_prompt=True)
    if not positive_int(result.get("count")):
        raise ValueError("invalid rendered token count")
    return result


def fit_prompt(args, text, suffix, size):
    excess = tokenize(args, text + suffix)["count"] - size
    if excess > 0:
        text = text.rsplit(" ", excess)[0]
    padding = size - tokenize(args, text + suffix)["count"]
    if padding < 0:
        raise ValueError(f"could not fit the retrieval prompt to {size} tokens")
    return text + " river" * padding + suffix


def exact_needle(args, size, seed):
    # Size outside the timed interval. The server verifies the length again via usage.
    prompt, code = needle(size, seed)
    prompt = fit_prompt(args, prompt.removesuffix(VAULT_QUESTION), VAULT_QUESTION, size)
    if code not in prompt:
        raise ValueError(f"could not fit the retrieval prompt to {size} tokens")
    return prompt, code


def valid_prompt_ids(ids, size):
    return isinstance(ids, list) and len(ids) == size and all(type(i) is int and i >= 0 for i in ids)


def rendered_ids(args, prompt, size):
    rendered = tokenize(args, prompt)
    ids = rendered.get("tokens")
    if rendered["count"] != size or not valid_prompt_ids(ids, size):
        raise ValueError(f"expected {size} rendered prompt tokens and their IDs")
    return ids


def common_prefix_length(first, second):
    return next((i for i, (a, b) in enumerate(zip(first, second)) if a != b), min(len(first), len(second)))


def token_digest(ids):
    return hashlib.sha256(json.dumps(ids).encode()).hexdigest()


def chat(args, prompt, temp, seed, cap, effort="low", start=None, expected=None, stream=False, observe=None,
         *, cache_salt=None, max_cached_tokens=0, prompt_ids=None):
    options = {"stream": True, "stream_options": {"include_usage": True}} if stream else {}
    result, begin, end = post(
        args, "/v1/chat/completions", prompt, start, max_tokens=cap, temperature=temp,
        top_p=0.95, top_k=64, seed=seed, reasoning_effort=effort, return_token_ids=True,
        cache_salt=uuid.uuid4().hex if cache_salt is None else cache_salt, observe=observe, **options,
    )
    return chat_row(result, begin, end, cap, expected, stream=stream,
                    max_cached_tokens=max_cached_tokens, prompt_ids=prompt_ids)


def chat_row(result, begin, end, cap, expected, *, stream=False, max_cached_tokens=0, prompt_ids=None):
    usage, metrics = result["usage"], result["metrics"]
    if not isinstance(result["choices"], list) or len(result["choices"]) != 1:
        raise ValueError("expected one completion")
    choice = result["choices"][0]
    ids = choice["token_ids"]
    count = usage["completion_tokens"]
    if (type(count) is not int or not isinstance(ids, (tuple, list)) or not ids or len(ids) != count or count > cap
            or any(type(i) is not int or i < 0 for i in ids)
            or choice["finish_reason"] not in ("stop", "length")):
        raise ValueError("invalid completion usage or finish")
    if type(usage["prompt_tokens"]) is not int or usage["prompt_tokens"] <= 0:
        raise ValueError("invalid prompt token count")
    if "total_tokens" in usage and (type(usage["total_tokens"]) is not int
                                  or usage["total_tokens"] != usage["prompt_tokens"] + count):
        raise ValueError("invalid total token count")
    cached = obj(usage.get("prompt_tokens_details")).get("cached_tokens")
    if type(cached) is not int or not 0 <= cached <= min(max_cached_tokens, usage["prompt_tokens"]):
        if max_cached_tokens == 0:
            raise ValueError("cold request requires an explicit zero cached token count")
        raise ValueError(f"request requires cached_tokens between 0 and {max_cached_tokens}")
    if prompt_ids is not None:
        actual_ids = result.get("prompt_token_ids")
        if (usage["prompt_tokens"] != len(prompt_ids) or not valid_prompt_ids(actual_ids, len(prompt_ids))
                or actual_ids != prompt_ids):
            raise ValueError("completion prompt IDs or length disagree with /tokenize")
    if expected is not None:
        text = choice["message"].get("content") or ""
        if choice["finish_reason"] == "length":
            raise ValueError(f"retrieval stopped at a length limit ({count} tokens, cap {cap})")
        if text.strip() != expected:
            raise ValueError(f"expected a complete, exact answer of {expected}")
    spec = metrics.get("speculative_decoding")
    if spec is None:
        spec = {}
    elif not isinstance(spec, dict):
        raise ValueError("invalid speculative decoding metrics")
    row = {
        "prompt": usage["prompt_tokens"], "cached": cached, "tokens": count, "start": begin, "end": end,
        "ttft_ms": metrics["time_to_first_token_ms"], "queue_ms": metrics["queue_time_ms"],
        "client_ttft_ms": result.get("client_ttft_ms"),
        "generation_ms": metrics["generation_time_ms"], "steps": spec.get("num_spec_steps", 0),
        "verified": spec.get("num_verified_draft_tokens"), "accepted": spec.get("num_accepted_draft_tokens"),
        "draft": spec.get("num_draft_tokens"), "finish": choice["finish_reason"],
        "digest": token_digest(ids),
        "fingerprint": result.get("system_fingerprint"), "request_id": result.get("id"),
    }
    if any(type(row[key]) not in (int, float) or not 0 <= row[key] < math.inf
           for key in ("ttft_ms", "queue_ms", "generation_ms")) or row["ttft_ms"] == 0:
        raise ValueError("invalid request metrics")
    # Allow one millisecond of rounding per reported server duration.
    server_first_ms = row["queue_ms"] + row["ttft_ms"]
    if server_first_ms + row["generation_ms"] > 1000 * (end - begin) + 3:
        raise ValueError("server durations exceed client wall time")
    if stream:
        if server_first_ms > row["client_ttft_ms"] + 2:
            raise ValueError("server first token exceeds client receipt time")
        row["stream_decode"] = result["stream_decode"]
        # Usage and [DONE] can arrive well after the generation finished.
        if server_first_ms + row["generation_ms"] > 1000 * (row["stream_decode"]["finish_at"] - begin) + 3:
            raise ValueError("server durations exceed stream finish time")
    return row


def stream_decode_rate(rows):
    firsts, lasts = [], []
    tokens = 0
    for row in rows:
        timing = row.get("stream_decode")
        if not timing:
            raise ValueError("missing streamed decode timing")
        first, last = timing["first_token_at"], timing["last_token_at"]
        first_event_tokens = timing["first_event_tokens"]
        if not (math.isfinite(first) and math.isfinite(last) and row["start"] <= first <= last <= row["end"]):
            raise ValueError("invalid streamed decode timing")
        if type(first_event_tokens) is not int or not 0 < first_event_tokens <= row["tokens"]:
            raise ValueError("invalid first streamed token event size")
        if first_event_tokens == row["tokens"]:
            raise ValueError("stream delivered all tokens in one event")
        if first == last:
            raise ValueError("stream has no positive decode window between token events")
        firsts.append(first)
        lasts.append(last)
        tokens += row["tokens"] - first_event_tokens
    # Require observable overlap across all clients, then use the full span.
    if max(firsts) >= min(lasts):
        raise ValueError("could not confirm simultaneous streamed decode overlap")
    rate = tokens / (max(lasts) - min(firsts))
    if not math.isfinite(rate):
        raise ValueError("invalid streamed decode rate")
    return rate


def decode(args, kind, streams, temperature, seed):
    barrier = threading.Barrier(streams, timeout=10)
    stream = args.stream_decode

    def one(i):
        prompt = PROMPTS[kind]
        if i:
            prompt += f" Give special attention to section {i}."
        return chat(args, prompt, temperature, seed + i, args.max_tokens,
                    "high" if kind == "reasoning" else "low", barrier.wait, stream=stream)

    with ThreadPoolExecutor(streams) as pool:
        rows = list(pool.map(one, range(streams)))
    if len(rows) != streams:
        raise ValueError("missing decode requests")
    return {"case": f"{kind}-c{streams}-t{temperature}", "requests": rows, **decode_metrics(args, rows)}


def decode_metrics(args, rows):
    no_spec = getattr(args, "no_spec", False)
    if any(r["tokens"] != args.max_tokens or type(r["generation_ms"]) not in (int, float)
           or not 0 < r["generation_ms"] < math.inf for r in rows):
        raise ValueError("short generation or invalid decode timing")
    if no_spec:
        for r in rows:
            for key in ("steps", "draft", "accepted", "verified"):
                value = r.get(key)
                if value is not None and (type(value) is not int or value != 0):
                    raise ValueError("--no-spec requires absent or zero speculative decoding counters")
    elif any(type(r["steps"]) is not int or r["steps"] <= 0
             or type(r["accepted"]) is not int or type(r["verified"]) is not int
             or r["verified"] <= 0 or not 0 <= r["accepted"] <= r["verified"] for r in rows):
        raise ValueError("invalid DFlash-2 metrics")
    elapsed = max(r["end"] for r in rows) - min(r["start"] for r in rows)
    if not 0 < elapsed < math.inf:
        raise ValueError("invalid decode wall time")
    tokens = sum(r["tokens"] for r in rows)
    gen = sum(r["generation_ms"] for r in rows)
    decoded_tokens = tokens - len(rows)
    result = {
        "wall_tps": tokens / elapsed, "decode_tps": 1000 * decoded_tokens / gen,
        "decode_ms_per_token": gen / decoded_tokens,
    }
    if not no_spec:
        steps = sum(r["steps"] for r in rows)
        result.update(step_ms=gen / steps, acceptance=1 + sum(r["accepted"] for r in rows) / steps,
                      verified_per_step=sum(r["verified"] for r in rows) / steps)
    if args.stream_decode:
        result["stream_decode_tps"] = stream_decode_rate(rows)
    return result


def check_overlap(short, long):
    # Bound server events by client timestamps. vLLM measures TTFT from
    # scheduling, so queue time is separate. No clock synchronization needed.
    latest_schedule = long["end"] - (long["ttft_ms"] + long["generation_ms"]) / 1000
    earliest_token = long["start"] + (long["queue_ms"] + long["ttft_ms"]) / 1000
    latest_enqueue = short["start"] + (
        short["client_ttft_ms"] - short["queue_ms"] - short["ttft_ms"]
    ) / 1000
    if not long["start"] <= latest_schedule < short["start"] <= latest_enqueue < earliest_token <= long["end"]:
        raise ValueError("could not confirm short request entered the queue during long prefill")


def mixed(args, seed):
    prompt, code = needle(args.size, seed)
    sent = threading.Event()
    with ThreadPoolExecutor(1) as pool:
        pending = pool.submit(chat, args, prompt, 0, seed, 256, start=sent.set, expected=code)
        if not sent.wait(5):
            raise TimeoutError("long request did not start")
        time.sleep(args.delay)
        short = chat(args, SHORT, 0, seed, 128, expected="437", stream=True)
        long = pending.result()
    check_overlap(short, long)
    return {
        "case": "mixed", "short_ttft_ms": short["client_ttft_ms"],
        "short_wall_ms": (short["end"] - short["start"]) * 1000,
        "long_ttft_ms": long["ttft_ms"], "long_tokens": long["prompt"],
        "long_wall_ms": (long["end"] - long["start"]) * 1000, "requests": [short, long],
    }


def sustained(args, case, seed):
    """Measure progress past the first token in both request orders."""
    prompt, code = exact_needle(args, args.size, seed)
    ready = threading.Event()
    events = []

    def observe(received, tokens):
        events.append((received, tokens))
        if len(events) == 1:
            ready.set()

    def prefill():
        return chat(args, prompt, 0, seed, 256, expected=code, stream=True, start=ready.set)

    def generate():
        return chat(args, PROMPTS["code"], 0, seed, args.max_tokens, stream=True, observe=observe)

    code_first = case == "code-first"

    with ThreadPoolExecutor(1) as pool:
        pending = pool.submit(generate if code_first else prefill)
        # A failed leader may never emit a token. Wake only once its error is available.
        pending.add_done_callback(lambda _: ready.set())
        ready.wait()
        if not code_first:
            time.sleep(args.delay)
        if pending.done():
            pending.result()
            raise ValueError("first request finished before the second started")
        if code_first:
            long, stream = prefill(), pending.result()
        else:
            stream, long = generate(), pending.result()
    if long["prompt"] != args.size or stream["tokens"] != args.max_tokens:
        raise ValueError("unexpected prompt size or short code generation")
    stream_decode_rate([stream])  # Require at least two distinct token events.
    if code_first:
        scheduled = long["end"] - (long["ttft_ms"] + long["generation_ms"]) / 1000
        earliest_end = stream["start"] + sum(stream[k] for k in ("ttft_ms", "queue_ms", "generation_ms")) / 1000
        if not events[0][0] < long["start"] <= scheduled < min(earliest_end, events[-1][0]):
            raise ValueError("could not confirm prefill started during code decode")
    else:
        check_overlap(stream, long)
    return {
        "case": case, "code_ttft_ms": stream["client_ttft_ms"],
        "code_128_ms": 1000 * (next(t for t, n in events if n >= 128) - stream["start"]),
        "code_last_ms": 1000 * (events[-1][0] - stream["start"]),
        "code_max_gap_ms": 1000 * max(b[0] - a[0] for a, b in pairwise(events)),
        "long_wall_ms": 1000 * (long["end"] - long["start"]), "requests": [stream, long],
    }


def edited_lookup(args, case, size, seed, *, rep=0):
    parts, code = vault_document(size, seed)
    split = len(parts) * 9 // 10
    prefix = fit_prompt(args, ". ".join(parts[:split]), "", size * 9 // 10)
    fact = VAULT_FACT + code
    text = ". ".join([prefix, fact, *parts[split:]])
    original = fit_prompt(args, text, VAULT_QUESTION, size)
    if fact not in original:
        raise ValueError("could not fit the editable fact in the retrieval prompt")
    new_code = str(int(code[0]) % 9 + 1) + code[1:]
    edited = original.replace(fact, VAULT_FACT + new_code, 1)

    original_ids, edited_ids = (rendered_ids(args, prompt, size) for prompt in (original, edited))
    shared = common_prefix_length(original_ids, edited_ids)
    if not 89 * size <= 100 * shared <= 91 * size:
        raise ValueError(f"expected an edit near 90% of the prompt, got {shared} shared tokens")

    salt = uuid.uuid4().hex
    primer = chat(args, original, 0, seed, 256, expected=code, cache_salt=salt, prompt_ids=original_ids)

    def corrected(cache_salt, max_cached_tokens):
        return chat(args, edited, 0, seed, 256, expected=new_code, cache_salt=cache_salt,
                    max_cached_tokens=max_cached_tokens, prompt_ids=edited_ids)

    use_control = getattr(args, "edit_control", False)
    control = None
    if use_control and rep % 2:
        control = corrected(uuid.uuid4().hex, 0)
    changed = corrected(salt, shared)
    if use_control and control is None:
        control = corrected(uuid.uuid4().hex, 0)
    wall_ms = 1000 * (changed["end"] - changed["start"])
    if not 0 < wall_ms < math.inf:
        raise ValueError("invalid edited request wall time")
    row = {
        "case": case, "shared_prefix_tokens": shared,
        "primer_prompt_tokens": primer["prompt"], "edited_prompt_tokens": changed["prompt"],
        "primer_cached_tokens": primer["cached"], "edited_cached_tokens": changed["cached"],
        "edited_ttft_ms": changed["ttft_ms"], "edited_wall_ms": wall_ms,
        "requests": [primer, changed],
    }
    if control is not None:
        control_wall_ms = 1000 * (control["end"] - control["start"])
        if not 0 < control_wall_ms < math.inf:
            raise ValueError("invalid edit control request wall time")
        primer["prompt_ids_sha256"] = token_digest(original_ids)
        changed["prompt_ids_sha256"] = control["prompt_ids_sha256"] = token_digest(edited_ids)
        row["requests"].append(control)
        if len({request["request_id"] for request in row["requests"]}) != 3:
            raise ValueError("edit trial requires three distinct response IDs")
        row.update(control_ttft_ms=control["ttft_ms"], control_wall_ms=control_wall_ms,
                   edit_tokens_match=int(changed["digest"] == control["digest"]))
    return row


def fanout_lookup(args, case, size, seed):
    names = "ABCD"
    codes = [str(n) for n in random.Random(seed).sample(range(10**7, 10**8), len(names))]
    doc_size = size - FANOUT_TAIL_TOKENS
    parts, _ = vault_document(doc_size, seed)
    records = [f"Vault {name}: {code}." for name, code in zip(names, codes)]
    parts.insert(len(parts) // 3, "\n".join(records))
    document = fit_prompt(args, ". ".join(parts), "", doc_size)
    if any(record not in document for record in records):
        raise ValueError("could not fit all records in the shared vault document")
    prompts, ids = [], []
    for i, name in enumerate(names):
        filler, _ = vault_document(FANOUT_TAIL_TOKENS, seed + i + 1)
        tail_start = f"{document}\n\n{name}:"
        # A leading word keeps the question's tokenization independent of
        # whether trimming left a period or a word before the padding.
        question = f" End of notes.\n\nWhat is the code for Vault {name}? Reply with the eight digits only."
        prompt = fit_prompt(args, tail_start + " " + ". ".join(filler), question, size)
        if not prompt.startswith(tail_start):
            raise ValueError("could not fit the shared vault document and lookup tail")
        prompts.append(prompt)
        ids.append(rendered_ids(args, prompt, size))

    pairs = {(i, j): common_prefix_length(ids[i], ids[j]) for i, j in combinations(range(len(names)), 2)}
    shared = min(pairs.values())
    if any(abs(length - doc_size) > 32 for length in pairs.values()):
        raise ValueError("expected every lookup pair to diverge about 640 tokens from the end")
    limits = [max(length for pair, length in pairs.items() if i in pair) for i in range(len(names))]
    isolated = case.startswith("isolated-")
    salts = [uuid.uuid4().hex for _ in names] if isolated else [uuid.uuid4().hex] * len(names)
    barrier = threading.Barrier(len(names), timeout=10)

    def one(i):
        row = chat(args, prompts[i], 0, seed + i, 1024, start=barrier.wait, expected=codes[i],
                   cache_salt=salts[i], max_cached_tokens=0 if isolated else limits[i], prompt_ids=ids[i])
        return dict(row, prompt_digest=token_digest(ids[i]), max_pairwise_prefix_tokens=limits[i])

    with ThreadPoolExecutor(len(names)) as pool:
        rows = list(pool.map(one, range(len(names))))
    if (any(not math.isfinite(r["start"]) or not math.isfinite(r["end"]) for r in rows)
            or max(r["start"] for r in rows) >= min(r["end"] for r in rows)):
        raise ValueError("could not confirm four-way client overlap")
    if min(r["cached"] for r in rows) != 0:
        raise ValueError("fanout requires at least one cold lookup")
    return {
        "case": case,
        "group_wall_ms": 1000 * (max(r["end"] for r in rows) - min(r["start"] for r in rows)),
        "peak_client_overlap": len(rows),
        "uncached_prompt_tokens": sum(r["prompt"] - r["cached"] for r in rows),
        # A cold lookup already accounts for one complete copy of the shared prefix.
        "duplicated_shared_prefix_tokens": sum(max(0, shared - r["cached"]) for r in rows) - shared,
        "shared_prefix_tokens": shared,
        "requests": rows,
    }


def recall_document(seed, codes, count):
    words = random.Random(seed).choices(RECALL_WORDS, k=count)
    sections = ["Reference notes. Only the labeled records contain lookup codes."]
    start = 0
    for label, code, depth in zip(RECALL_LABELS, codes, RECALL_DEPTHS):
        end = count * depth // 100
        sections.extend((" ".join(words[start:end]), f"Record {label}: the lookup code is {code}."))
        start = end
    sections.append(" ".join(words[start:]))
    return "\n\n".join(sections)


def recall_prompts(args, size, seed):
    def encode(prompt):
        rendered = tokenize(args, prompt)
        ids = rendered.get("tokens")
        if not valid_prompt_ids(ids, rendered["count"]):
            raise ValueError("invalid recall /tokenize count or token IDs")
        limit = rendered.get("max_model_len")
        if limit is not None and (not positive_int(limit) or size + RECALL_CAP > limit):
            raise ValueError(f"recall prompt and output cap exceed server context limit {limit}")
        return ids

    codes = [str(n) for n in random.Random(seed).sample(range(10**7, 10**8), len(RECALL_LABELS))]
    questions = [f"\n\nReply with only the numeric lookup code for record {label}." for label in RECALL_LABELS]
    sample_words = min(2048, size // 2)
    sample = recall_document(seed, codes, sample_words)
    counts = [len(encode(sample + question)) for question in questions]
    longest = counts.index(max(counts))
    suffix = questions[longest]
    words = max(1, sample_words + size - counts[longest])
    for _ in range(8):
        prefix = recall_document(seed, codes, words)
        ids = encode(prefix + suffix)
        gap = size - len(ids)
        if gap == 0:
            break
        if 0 < gap <= 128:
            padded = prefix + " river" * gap
            padded_ids = encode(padded + suffix)
            if len(padded_ids) == size:
                prefix, ids = padded, padded_ids
                break
        words = max(1, words + gap)
    else:
        raise ValueError(f"could not fit a {size}-token recall prompt")

    prompts = [prefix + question for question in questions]
    token_ids = [ids if i == longest else encode(prompt) for i, prompt in enumerate(prompts)]
    if any(len(ids) != size for ids in token_ids):
        raise ValueError(f"expected exactly {size} rendered prompt tokens for each recall question")
    return prompts, codes, token_ids


def recall_lookup(args, case, size, seed):
    prompts, codes, token_ids = recall_prompts(args, size, seed)
    salt = uuid.uuid4().hex
    rows = []
    for i, (prompt, code, ids) in enumerate(zip(prompts, codes, token_ids)):
        shared = max((common_prefix_length(prior, ids) for prior in token_ids[:i]), default=0)
        result, begin, end = post(args, "/v1/chat/completions", prompt, max_tokens=RECALL_CAP,
                                  temperature=0, seed=seed, reasoning_effort="low",
                                  return_token_ids=True, cache_salt=salt)
        row = chat_row(result, begin, end, RECALL_CAP, code, max_cached_tokens=shared, prompt_ids=ids)
        if i and 100 * row["cached"] < 95 * size:
            raise ValueError(f"warm recall requires at least 95% cached prompt tokens, got {row['cached']}/{size}")
        choice = result["choices"][0]
        message = choice["message"]
        if any(previous["request_id"] == row["request_id"] for previous in rows):
            raise ValueError("duplicate recall response identity")
        if not isinstance(choice["token_ids"], list) or "total_tokens" not in result["usage"]:
            raise ValueError("expected recall output token IDs and total token usage")
        reasoning = message.get("reasoning") or message.get("reasoning_content") or ""
        row.update(
            name=("cold", "warm-1", "warm-2")[i], record=RECALL_LABELS[i],
            nominal_depth_pct=RECALL_DEPTHS[i], expected=code, shared_prompt_id_count=shared,
            prompt_ids_sha256=token_digest(ids), output_ids_sha256=row["digest"],
            output_text_sha256=hashlib.sha256(message["content"].encode()).hexdigest(),
            reasoning_text_sha256=hashlib.sha256(reasoning.encode()).hexdigest(),
            wall_ms=1000 * (end - begin),
        )
        rows.append(row)
    trial = {
        "case": case, "prompt_tokens": size, "requests": rows,
        "cold_wall_ms": rows[0]["wall_ms"], "cold_ttft_ms": rows[0]["ttft_ms"],
        "warm_50_wall_ms": rows[1]["wall_ms"], "warm_90_wall_ms": rows[2]["wall_ms"],
        "warm_min_cached_tokens": min(row["cached"] for row in rows[1:]),
    }
    repeats = getattr(args, "recall_decode_repeats", 0)
    if repeats:
        document = prompts[0].rsplit("\n\n", 1)[0]
        trial["cold_prefill_tps"] = 1000 * size / rows[0]["ttft_ms"]
        try:
            trial.update(recall_decode(args, document, size, seed, salt, token_ids, rows, repeats))
        except TRIAL_ERRORS as exc:
            # Keep completed lookups even if a later generation fails.
            trial["decode_error"] = str(exc)
    return trial


def recall_decode(args, document, size, seed, salt, token_ids, rows, repeats):
    prepared = {}
    prior_ids = list(token_ids)
    samples = {kind: [] for kind in ("prose", "code")}
    for kind in samples:
        prompt = fit_prompt(args, document, "\n\n" + PROMPTS[kind], size)
        ids = rendered_ids(args, prompt, size)
        shared = max(common_prefix_length(prior, ids) for prior in prior_ids)
        if 100 * shared < 95 * size:
            raise ValueError(f"warm {kind} decode shares fewer than 95% of rendered prompt tokens")
        prepared[kind] = prompt, ids, shared, token_digest(ids)
        prior_ids.append(ids)
    for rep in range(repeats):
        for kind, (prompt, ids, shared, digest) in prepared.items():
            bound = size if rep else shared
            # The outer loop spaces document seeds by 20. Skip that whole range.
            sample_seed = seed + 20 * rep * args.repeats
            row = chat(args, prompt, 1, sample_seed, args.max_tokens, stream=True,
                       cache_salt=salt, max_cached_tokens=bound, prompt_ids=ids)
            if any(previous["request_id"] == row["request_id"] for previous in rows):
                raise ValueError("duplicate recall response identity")
            if 100 * row["cached"] < 95 * size:
                raise ValueError(f"warm {kind} decode requires at least 95% cached prompt tokens")
            rates = decode_metrics(args, [row])
            row.update(rates, name=kind, rep=rep, seed=sample_seed,
                       shared_prompt_id_count=bound, prompt_ids_sha256=digest)
            rows.append(row)
            samples[kind].append(rates)
    return {f"warm_{kind}_{key}": median(row[key] for row in rates)
            for kind, rates in samples.items()
            for key in ("decode_tps", "stream_decode_tps", "wall_tps", "decode_ms_per_token")}


def trial(args, case, seed, *, rep=0):
    if case == "mixed":
        return mixed(args, seed)
    if case in ("code-first", "prefill-first"):
        return sustained(args, case, seed)
    if case.startswith("edit-"):
        return edited_lookup(args, case, int(case.removeprefix("edit-")), seed, rep=rep)
    if case.startswith(("fanout-", "isolated-")):
        return fanout_lookup(args, case, int(case.split("-", 1)[1]), seed)
    if case.startswith("recall-"):
        return recall_lookup(args, case, int(case.removeprefix("recall-")), seed)
    if case.startswith("prefill-"):
        size = int(case.removeprefix("prefill-"))
        prompt, code = exact_needle(args, size, seed)
        row = chat(args, prompt, 0, seed, 256, expected=code)
        if row["prompt"] != size or row["ttft_ms"] <= 0:
            raise ValueError(f"invalid prefill length or time: {row}")
        return {"case": case, "prefill_tps": 1000 * size / row["ttft_ms"],
                "prompt_tokens": size, "ttft_ms": row["ttft_ms"], "requests": [row]}
    kind, c, t = case.split(":")
    return decode(args, kind, int(c), int(t), seed)


def summary(trials):
    groups = {}
    for row in trials:
        if "error" in row:
            continue
        metrics = groups.setdefault(row["case"], {})
        for key, value in row.items():
            if key not in ("case", "requests", "seed", "rep", "decode_error"):
                metrics.setdefault(key, []).append(value)

    def summarize(key, values):
        if key == "edit_tokens_match":
            return {"matches": sum(values), "n": len(values)}
        return {"median": median(values), "min": min(values), "max": max(values), "n": len(values)}

    return {case: {k: summarize(k, v) for k, v in metrics.items()} for case, metrics in groups.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8032")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--max-tokens", type=int, default=512, help="decode length per stream")
    parser.add_argument("--no-spec", action="store_true", help="require plain decode in decode cases")
    parser.add_argument("--edit-control", action="store_true",
                        help="compare each edit-N lookup to the same corrected prompt with a cold cache")
    parser.add_argument("--stream-decode", action="store_true",
                        help="report aggregate decode tok/s over overlapping client token receipt windows, "
                             "excluding each stream's first token event")
    parser.add_argument("--recall-decode-repeats", type=int, default=0,
                        help="stream this many warm prose and code runs after each recall case")
    parser.add_argument("--size", type=int, default=24576,
                        help="long prompt tokens, nominal for mixed and exact for code-first/prefill-first")
    parser.add_argument("--delay", type=float, default=.30, help="seconds before the short probe")
    parser.add_argument("--seed", type=int, default=4020)
    parser.add_argument("--cases", nargs="+", default=DEFAULT_CASES,
                        help="mixed, code-first, prefill-first, prefill-N, edit-N, fanout-N, isolated-N, recall-N "
                             "(N is exact prompt tokens) "
                             "or workload:concurrency:temperature (1, 2, 4 or 8 streams)")
    args = parser.parse_args()
    args.base_url = args.base_url.rstrip("/").removesuffix("/v1")
    if args.output.exists():
        parser.error("output already exists, choose a fresh report path")
    if args.repeats < 1 or args.max_tokens < 2 or args.size < 1024 or not 0 < args.delay < math.inf:
        parser.error("invalid repeats, decode length, mixed size or delay")
    if args.recall_decode_repeats < 0:
        parser.error("--recall-decode-repeats must be nonnegative")
    if args.edit_control and not any(case.startswith("edit-") for case in args.cases):
        parser.error("--edit-control requires an edit-N case")
    if args.recall_decode_repeats and (not args.stream_decode or args.max_tokens > RECALL_CAP
                                     or not any(case.startswith("recall-") for case in args.cases)):
        parser.error(f"--recall-decode-repeats requires a recall case, --stream-decode and --max-tokens <= {RECALL_CAP}")
    for case in args.cases:
        if case in ("code-first", "prefill-first"):
            if args.max_tokens < 128:
                parser.error("sustained decode cases need --max-tokens of at least 128")
            continue
        if case == "mixed":
            continue
        # At least 2,048 tokens leave room for a partial 64-token cache block
        # while still requiring at least 95% of the tokens to be reused.
        if case.startswith("recall-"):
            size = case.removeprefix("recall-")
            try:
                valid_size = size.isdecimal() and 2048 <= int(size) <= RECALL_MAX_PROMPT
            except ValueError:
                valid_size = False
            if not valid_size:
                parser.error(f"{case} requires an integer prompt size from 2048 to {RECALL_MAX_PROMPT}")
            continue
        if case.startswith(("prefill-", "edit-", "fanout-", "isolated-")):
            size = case.split("-", 1)[1]
            try:
                valid_size = size.isdecimal() and int(size) >= 1024
            except ValueError:
                valid_size = False
            if not valid_size:
                parser.error(f"{case} requires an integer prompt size of at least 1024")
            continue
        parts = case.split(":")
        if len(parts) != 3 or parts[0] not in PROMPTS or parts[1] not in ("1", "2", "4", "8") or parts[2] not in ("0", "1"):
            parser.error(f"unknown benchmark case: {case}")
    trials = []
    report = {"plan": vars(args), "trials": trials}
    if not all(case.startswith("recall-") for case in args.cases):
        for i in range(2):
            try:
                chat(args, PROMPTS["code"], 0, 608, 256)
            except TRIAL_ERRORS as exc:
                report.update(failures=1, summary={}, warmup_error={"attempt": i + 1, "error": str(exc)})
                args.output.write_text(json.dumps(report, default=str, indent=2) + "\n")
                print(f"Warmup {i + 1} failed: {exc}")
                return 1
    for rep in range(args.repeats):
        seed = args.seed + 20 * rep
        for case in args.cases:
            try:
                row = trial(args, case, seed, rep=rep)
            except TRIAL_ERRORS as exc:
                row = {"case": case, "error": str(exc)}
            row.update(rep=rep, seed=seed)
            trials.append(row)
            print(json.dumps({k: v for k, v in row.items() if k != "requests"}), flush=True)
            report["failures"] = sum("error" in r or "decode_error" in r for r in trials)
            report["summary"] = summary(trials)
            args.output.write_text(json.dumps(report, default=str, indent=2) + "\n")
    return int(report["failures"] > 0)


if __name__ == "__main__":
    raise SystemExit(main())
