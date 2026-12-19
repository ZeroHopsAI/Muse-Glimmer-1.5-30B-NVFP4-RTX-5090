"""Opt-in checks against an already-running Muse server.

Set MUSE_LIVE_BASE_URL to the server URL (with or without /v1). The launcher
defaults to a 15-second keep-alive interval. The default cold prompt was about
158K tokens and took about 28 seconds to prefill on the tested RTX 5090.
If prefill is faster, shorten the server's SSE_KEEP_ALIVE_INTERVAL or raise
MUSE_LIVE_PROMPT_SIZE (nominal tokens, default 147456). For a fast check, use a
one-second server interval with MUSE_LIVE_PROMPT_SIZE=24576.
Set MUSE_LIVE_MODEL if the server advertises a custom model ID.
"""

import json
import os
import unittest
import uuid
from urllib.request import Request, urlopen

from scripts.benchmark import MODEL, needle

BASE_URL = os.environ.get("MUSE_LIVE_BASE_URL", "").strip()
CONTINUOUS_USAGE = {"include_usage": True, "continuous_usage_stats": True}


def sse_frames(lines):
    """Yield named data frames and a marker for each standalone heartbeat."""
    frame = []
    for raw in lines:
        if raw not in (b"\n", b"\r\n"):
            frame.append(raw.rstrip(b"\r\n").decode("utf-8"))
            continue

        if frame == [": keep-alive"]:
            yield None, None
        else:
            name, data = None, []
            for line in frame:
                field, _, value = line.partition(":")
                if field == "event":
                    name = value.removeprefix(" ")
                elif field == "data":
                    data.append(value.removeprefix(" "))
            if data:
                yield name, "\n".join(data)
        frame.clear()
    if frame:
        raise ValueError("SSE stream ended before the blank line terminating a frame")


def recall_prompt():
    size = int(os.environ.get("MUSE_LIVE_PROMPT_SIZE", "147456"))
    return needle(size, uuid.uuid4().int)


@unittest.skipUnless(BASE_URL, "set MUSE_LIVE_BASE_URL to enable live streaming checks")
class LiveStreamingTests(unittest.TestCase):
    def stream(self, path, messages, max_tokens, **options):
        body = dict(
            model=os.environ.get("MUSE_LIVE_MODEL", MODEL),
            messages=messages,
            stream=True,
            temperature=0,
            max_tokens=max_tokens,
            **options,
        )
        request = Request(
            BASE_URL.rstrip("/").removesuffix("/v1") + "/v1/" + path,
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json", "anthropic-version": "2023-06-01"},
        )
        events, beats = [], []
        with urlopen(request, timeout=180) as response:
            self.assertEqual(response.headers.get_content_type(), "text/event-stream")
            for name, data in sse_frames(response):
                if data is None:
                    beats.append(len(events))
                    continue
                payload = data if data == "[DONE]" else json.loads(data)
                if isinstance(payload, dict):
                    self.assertNotIn("error", payload)
                events.append((name, payload))
        return events, beats

    def assert_heartbeat_before_token(self, beats, first_token):
        self.assertIsNotNone(first_token, "stream contained no generated tokens")
        self.assertTrue(
            beats and beats[0] <= first_token,
            "no keep-alive before the first generated token; lengthen the cold prompt "
            "or shorten the server's SSE_KEEP_ALIVE_INTERVAL",
        )

    def chat(self, messages, max_tokens, **options):
        events, beats = self.stream(
            "chat/completions",
            messages,
            max_tokens,
            reasoning_effort="low",
            stream_options=CONTINUOUS_USAGE,
            **options,
        )
        self.assertGreaterEqual(len(events), 4, "incomplete chat stream")
        self.assertEqual(events[-1], (None, "[DONE]"))
        _, final = events[-2]
        self.assertEqual(final["choices"], [])
        usage = final["usage"]
        self.assertGreater(usage["prompt_tokens"], 0)
        self.assertGreater(usage["completion_tokens"], 0)
        self.assertEqual(usage["total_tokens"], usage["prompt_tokens"] + usage["completion_tokens"])

        chunks = []
        for _, event in events[:-2]:
            (choice,) = event["choices"]
            chunks.append((choice, event["usage"]))
        self.assertEqual(chunks[0][0]["delta"]["role"], "assistant")
        self.assertEqual(
            [i for i, (choice, _) in enumerate(chunks) if choice.get("finish_reason")],
            [len(chunks) - 1],
        )
        return chunks, usage, beats

    def test_openai_keep_alive(self):
        prompt, code = recall_prompt()
        chunks, _, beats = self.chat(
            [{"role": "user", "content": prompt}],
            2048,
            cache_salt=uuid.uuid4().hex,
            return_token_ids=True,
        )
        first_token = next(
            (
                i
                for i, (chunk, _) in enumerate(chunks)
                if chunk.get("token_ids")
                or chunk["delta"].get("reasoning")
                or chunk["delta"].get("content")
            ),
            None,
        )
        self.assert_heartbeat_before_token(beats, first_token)
        self.assertEqual(
            "".join(chunk["delta"].get("content") or "" for chunk, _ in chunks).strip(), code
        )
        self.assertEqual(chunks[-1][0]["finish_reason"], "stop")

    def test_anthropic_keep_alive(self):
        prompt, code = recall_prompt()
        events, beats = self.stream(
            "messages",
            [{"role": "user", "content": prompt}],
            2048,
            thinking={"type": "enabled", "budget_tokens": 1024},
            output_config={"effort": "low"},
        )
        self.assertGreaterEqual(len(events), 6, "incomplete Messages stream")
        for name, event in events:
            self.assertEqual(name, event["type"])
        self.assertEqual(events[0][0], "message_start")
        self.assertEqual([name for name, _ in events[-2:]], ["message_delta", "message_stop"])
        usage = events[0][1]["message"]["usage"]
        self.assertGreater(
            usage["input_tokens"]
            + sum(
                usage.get(key) or 0
                for key in ("cache_creation_input_tokens", "cache_read_input_tokens")
            ),
            0,
        )
        final = events[-2][1]
        self.assertEqual(final["delta"]["stop_reason"], "end_turn")
        self.assertGreater(final["usage"]["output_tokens"], 0)

        blocks, text, first_token = set(), [], None
        for i, (name, event) in enumerate(events[1:-2], start=1):
            index = event["index"]
            if name == "content_block_stop":
                blocks.remove(index)
                continue
            if name == "content_block_start":
                self.assertNotIn(index, blocks)
                blocks.add(index)
                delta = event["content_block"]
            else:
                self.assertEqual(name, "content_block_delta")
                self.assertIn(index, blocks)
                delta = event["delta"]
            if first_token is None and (delta.get("thinking") or delta.get("text")):
                first_token = i
            text.append(delta.get("text", ""))
        self.assertFalse(blocks, "unclosed content blocks")
        self.assert_heartbeat_before_token(beats, first_token)
        self.assertEqual("".join(text).strip(), code)

    def test_echo_prompt_token_details(self):
        prefix = "The sky is"
        chunks, final_usage, _ = self.chat(
            [
                {"role": "user", "content": "Continue in a sentence."},
                {"role": "assistant", "content": prefix},
            ],
            80,
            echo=True,
        )
        _, role_usage = chunks[0]
        echo, echo_usage = chunks[1]
        self.assertEqual(echo["delta"]["content"], prefix)
        self.assertEqual(echo_usage["completion_tokens"], 0)
        self.assertEqual(echo_usage["prompt_tokens"], role_usage["prompt_tokens"])
        self.assertEqual(echo_usage["prompt_tokens"], final_usage["prompt_tokens"])
        details = role_usage["prompt_tokens_details"]
        self.assertGreaterEqual(details["cached_tokens"], 0)
        self.assertEqual(echo_usage["prompt_tokens_details"], details)
        self.assertEqual(
            final_usage["prompt_tokens_details"],
            {key: value for key, value in details.items() if value is not None},
        )
