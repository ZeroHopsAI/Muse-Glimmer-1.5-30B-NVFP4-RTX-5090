"""Opt-in API checks for a running Muse server with the default vision tower."""

import base64
import os
import unittest
from pathlib import Path

from scripts.benchmark import MODEL
from scripts.quality_gate import parse_json, post, schema

BASE_URL = os.environ.get("MUSE_LIVE_BASE_URL", "").strip()


@unittest.skipUnless(BASE_URL, "set MUSE_LIVE_BASE_URL to enable live API checks")
class LiveMuseTests(unittest.TestCase):
    def chat(self, content, **options):
        body = {
            "model": os.environ.get("MUSE_LIVE_MODEL", MODEL),
            "messages": [{"role": "user", "content": content}],
            "temperature": 0,
            "reasoning_effort": "low",
            "max_tokens": 512,
            **options,
        }
        url = BASE_URL.rstrip("/").removesuffix("/v1") + "/v1"
        return post(url, "/chat/completions", body, 120)["choices"][0]["message"]

    def test_numeric_string_tool_argument(self):
        expected = {"postal_code": "79110"}
        message = self.chat(
            "Call lookup exactly once with postal_code 79110. Do not write a separate text reply.",
            tools=[{"type": "function", "function": {"name": "lookup", "parameters": schema(expected)}}],
            tool_choice="auto",
        )
        calls = message["tool_calls"]
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["function"]["name"], "lookup")
        self.assertEqual(parse_json(calls[0]["function"]["arguments"]), expected)

    def test_banner_text(self):
        banner = Path(__file__).resolve().parents[1] / "assets/muse-glimmer-1-5.png"
        data = base64.b64encode(banner.read_bytes()).decode("ascii")
        message = self.chat([
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{data}"}},
            {"type": "text", "text": "Transcribe the large title, including the version number. Only the title."},
        ])
        self.assertIn("Muse Glimmer 1.5", message["content"])
