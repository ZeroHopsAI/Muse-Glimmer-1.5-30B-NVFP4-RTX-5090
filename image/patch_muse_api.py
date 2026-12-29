"""Patch Muse API behavior on the pinned vLLM nightly.

Keep tool handoff separate from structured answer grammar, restrict prompt
decoding to the current turn, and preserve streamed content and tool types.
Also support Anthropic thinking budgets, prefix reuse and SSE heartbeats,
and report continuous usage on OpenAI echo chunks.

The Dockerfile applies patch_muse_tool_parser.patch after these API changes.
"""
from pathlib import Path

import vllm

root = Path(vllm.__file__).resolve().parent

# Reasoning markers and prompt decoding.
mp = root / "reasoning/muse_reasoning_parser.py"
txt = mp.read_text()

old_cls = """class MuseReasoningParser(ReasoningParser):
    _glimmer_compat = False"""
new_cls = """class MuseReasoningParser(ReasoningParser):
    _glimmer_compat = False
    _for_structured_output = False

    @property
    def reasoning_start_str(self) -> str:
        return _REASONING_OPEN

    @property
    def reasoning_end_str(self) -> str:
        return _EOM"""
assert txt.count(old_cls) == 1, f"Expected 1 old_cls anchor in {mp}"
txt = txt.replace(old_cls, new_cls, 1)

old_end = """        remainder = self._tool_channel_remainder(text)
        return _FUNCTION_CALLS_OPEN in remainder or "<atem:invoke" in remainder"""
new_end = """        remainder = self._tool_channel_remainder(text)
        if _FUNCTION_CALLS_OPEN in remainder or "<atem:invoke" in remainder:
            return True
        if self._for_structured_output:
            scoped = self._scoped_turn(text)
            if "to=user<|message|>" in scoped:
                return True
        return False"""
assert txt.count(old_end) == 1, f"Expected 1 old_end anchor in {mp}"
txt = txt.replace(old_end, new_end, 1)

old_helper = """def _muse_messages(text: str)"""
new_helper = """def _last_index(ids: Sequence[int], value: int) -> int:
    end = len(ids)
    while end > 0:
        begin = max(0, end - 4096)
        part = list(ids[begin:end])
        if value in part:
            return end - 1 - part[::-1].index(value)
        end = begin
    return -1


def _muse_messages(text: str)"""
assert txt.count(old_helper) == 1, f"Expected 1 old_helper anchor in {mp}"
txt = txt.replace(old_helper, new_helper, 1)

old_init = """        self._marker_ids: tuple[int | None, set[int]] | None = None
"""
new_init = """        self._marker_ids: tuple[int | None, set[int]] | None = None
        self._turn_start: tuple[int | None] | None = None

    def _turn_start_id(self) -> int | None:
        if self._turn_start is None:
            tokenizer = self.model_tokenizer
            backend = getattr(tokenizer, "backend_tokenizer", None)
            start = tokenizer.convert_tokens_to_ids("<|start|>")
            exact = (
                type(getattr(backend, "decoder", None)).__name__ == "ByteLevel"
                and isinstance(start, int)
                and tokenizer.decode([start]) == "<|start|>"
            )
            self._turn_start = (start if exact else None,)
        return self._turn_start[0]

    def _turn_text(self, input_ids: Sequence[int]) -> str:
        # Glimmer reads only the text after the last assistant opener, and a
        # ByteLevel decoder joins token bytes, so the tail decodes on its own.
        start_id = self._turn_start_id() if self._glimmer_compat else None
        if start_id is not None:
            start = _last_index(input_ids, start_id)
            if start >= 0:
                text = self.model_tokenizer.decode(list(input_ids[start:]))
                if _ASSISTANT_TURN_OPEN in text:
                    return text
        if not isinstance(input_ids, list):
            input_ids = list(input_ids)
        return self.model_tokenizer.decode(input_ids)
"""
assert txt.count(old_init) == 1, f"Expected 1 old_init anchor in {mp}"
txt = txt.replace(old_init, new_init, 1)

old_decode = """        try:
            text = self.model_tokenizer.decode(input_ids)
        except Exception:
            return False
        remainder = self._tool_channel_remainder(text)"""
new_decode = """        try:
            text = self._turn_text(input_ids)
        except Exception:
            return False
        remainder = self._tool_channel_remainder(text)"""
assert txt.count(old_decode) == 1, f"Expected 1 old_decode anchor in {mp}"
txt = txt.replace(old_decode, new_decode, 1)

old_streaming = """        return self.is_reasoning_end(list(input_ids))"""
new_streaming = """        return self.is_reasoning_end(input_ids)"""
assert txt.count(old_streaming) == 1, f"Expected 1 old_streaming anchor in {mp}"
txt = txt.replace(old_streaming, new_streaming, 1)

mp.write_text(txt)
print(f"Patched {mp}")

# Activate grammar on the answer channel.
sp = root / "v1/structured_output/__init__.py"
stxt = sp.read_text()
old_get = """            structured_req.reasoner = self.reasoner_cls(
                tokenizer=self.tokenizer,
                **parser_kwargs,
            )
        return structured_req.reasoner"""
new_get = """            structured_req.reasoner = self.reasoner_cls(
                tokenizer=self.tokenizer,
                **parser_kwargs,
            )
            if hasattr(structured_req.reasoner, "_for_structured_output"):
                structured_req.reasoner._for_structured_output = True
        return structured_req.reasoner"""
assert stxt.count(old_get) == 1, f"Expected 1 old_get anchor in {sp}"
stxt = stxt.replace(old_get, new_get, 1)
sp.write_text(stxt)
print(f"Patched {sp}")

# Patch vllm/entrypoints/anthropic/serving.py inline-system probe
ap = root / "entrypoints/anthropic/serving.py"
atxt = ap.read_text()
old_probe = """            env.from_string(chat_template).render("""
new_probe = """            import re as _re

            probed_template = _re.sub(
                r"\\{%-?\\s*(?:end)?generation\\s*-?%\\}", "", chat_template
            )
            env.from_string(probed_template).render("""
assert atxt.count(old_probe) == 1, f"Expected 1 old_probe anchor in {ap}"
atxt = atxt.replace(old_probe, new_probe, 1)
ap.write_text(atxt)
print(f"Patched {ap}")

# Wrap the final Anthropic SSE stream, after event conversion.
ar = root / "entrypoints/anthropic/api_router.py"
artxt = ar.read_text()
old_import = "from vllm.logger import init_logger"
new_import = """from vllm.entrypoints.serve.utils.sse_keep_alive import with_sse_keep_alive
from vllm.logger import init_logger"""
assert artxt.count(old_import) == 1, f"Expected 1 old_import anchor in {ar}"
artxt = artxt.replace(old_import, new_import, 1)

old_stream = '    return StreamingResponse(content=generator, media_type="text/event-stream")'
new_stream = """    args = getattr(raw_request.app.state, "args", None)
    keep_alive_interval = getattr(args, "sse_keep_alive_interval", 0)
    return StreamingResponse(
        content=with_sse_keep_alive(generator, float(keep_alive_interval)),
        media_type="text/event-stream",
    )"""
assert artxt.count(old_stream) == 1, f"Expected 1 old_stream anchor in {ar}"
ar.write_text(artxt.replace(old_stream, new_stream, 1))
print(f"Patched {ar}")

# Match role and final usage details on echoed chat content.
cp = root / "entrypoints/openai/chat_completion/serving.py"
ctxt = cp.read_text()
echo_usage = """                                            _make_completion_tokens_details(0)
                                            if include_reasoning_details
                                            else None
                                        ),
                                    )"""
echo_yield = """

                                yield chunk"""
old_echo = echo_usage + echo_yield
new_echo = echo_usage + """
                                    details = _make_prompt_tokens_details(
                                        self.enable_prompt_tokens_details,
                                        num_cached_tokens,
                                        num_cache_creation_tokens,
                                        mm_token_counts,
                                    )
                                    if details is not None:
                                        chunk.usage.prompt_tokens_details = details""" + echo_yield
assert ctxt.count(old_echo) == 1, f"Expected 1 old_echo anchor in {cp}"
cp.write_text(ctxt.replace(old_echo, new_echo, 1))
print(f"Patched {cp}")

# Preserve Muse Glimmer's wire format across tool and JSON answer channels.
def replace_once(text, old, new, path):
    assert text.count(old) == 1, f"Expected one anchor in {path}: {old[:80]!r}"
    return text.replace(old, new, 1)


def patch(path, old, new):
    path.write_text(replace_once(path.read_text(), old, new, path))


txt = mp.read_text()
txt = replace_once(
    txt,
    "class MuseReasoningParser(ReasoningParser):",
    """def _muse_tools_enabled(request: ChatCompletionRequest | ResponsesRequest) -> bool:
    return bool(request.tools) and request.tool_choice != "none"


def muse_expects_json(request: ChatCompletionRequest | ResponsesRequest) -> bool:
    format = getattr(request, "response_format", None)
    if format is None:
        format = getattr(getattr(request, "text", None), "format", None)
    if getattr(format, "type", None) in ("json_schema", "json_object"):
        return True
    structured = getattr(request, "structured_outputs", None)
    return structured is not None and (
        structured.json is not None or structured.json_object is True
    )


class MuseReasoningParser(ReasoningParser):""",
    mp,
)
txt = replace_once(
    txt,
    '        self._emitted_content: str = ""',
    '        self._emitted_content: str = ""\n'
    '        self._checked_stream_tool_handoff = False\n'
    '        self._muse_can_handoff = False\n'
    '        self._muse_json_answer = False',
    mp,
)
txt = replace_once(
    txt,
    "    def adjust_request(",
    """    def set_muse_response_format(
        self, request: ChatCompletionRequest | ResponsesRequest, has_tool_parser: bool
    ) -> None:
        self._muse_json_answer = self._glimmer_compat and muse_expects_json(request)
        self._muse_can_handoff = has_tool_parser and _muse_tools_enabled(request)

    def adjust_request(""",
    mp,
)
txt = replace_once(
    txt,
    "        return self.is_reasoning_end(input_ids)\n\n    def extract_content_ids",
    """        if self._checked_stream_tool_handoff and not self._for_structured_output:
            # Use the same channel scan that selected this delta's handoff.
            return self._tool_handoff_done
        return self.is_reasoning_end(input_ids)

    def extract_content_ids""",
    mp,
)
txt = replace_once(
    txt,
    "    @classmethod\n    def _classify_bodies(cls, text: str) -> tuple[str, str]:",
    """    @staticmethod
    def _streaming_tool_remainder(text: str) -> str:
        if _FUNCTION_CALLS_OPEN not in text and "<atem:invoke" not in text:
            return ""
        for header, (recipient, body, _, _) in zip(
            _MUSE_HEADER_RE.finditer(text), _muse_messages(text)
        ):
            if recipient not in _MUSE_NON_TOOL_RECIPIENTS and (
                _FUNCTION_CALLS_OPEN in body or "<atem:invoke" in body
            ):
                return text[header.start() :]
        return ""

    @classmethod
    def _classify_bodies(
        cls, text: str, *, final: bool = False, json_answer: bool = False
    ) -> tuple[str, str]:""",
    mp,
)
txt = replace_once(
    txt,
    "            if not terminators:\n                body = _trim_open_body(body)",
    "            if not terminators and not final:\n                body = _trim_open_body(body)",
    mp,
)
txt = replace_once(
    txt,
    '                recipient in ("user", "commentary")\n                and _FUNCTION_CALLS_OPEN',
    '                (recipient == "user" or (recipient == "commentary" and not json_answer))\n'
    '                and _FUNCTION_CALLS_OPEN',
    mp,
)
txt = replace_once(
    txt,
    "        _, content_body = self._classify_bodies(previous_text)",
    """        _, content_body = self._classify_bodies(
            previous_text,
            final=self._glimmer_compat,
            json_answer=self._glimmer_compat and muse_expects_json(request),
        )""",
    mp,
)
txt = replace_once(
    txt,
    """        if "<atem:invoke" in remainder or _FUNCTION_CALLS_OPEN in remainder:
            return reasoning, (remainder or None)
        content_bodies = _CONTENT_RE.findall(model_output)""",
    """        json_answer = muse_expects_json(request)
        framed_tool_call = self._streaming_tool_remainder(remainder)
        has_channel = _CHANNEL_HEADER_RE.search(model_output) is not None
        unframed_tool_call = not has_channel and (
            "<atem:invoke" in remainder or _FUNCTION_CALLS_OPEN in remainder
        )
        if _muse_tools_enabled(request) and (
            framed_tool_call or (unframed_tool_call and not json_answer)
        ):
            if json_answer:
                remainder = "".join(
                    framed
                    for recipient, _, _, framed in _muse_messages(remainder)
                    if recipient not in (None, "self", "developer", "commentary")
                )
            return reasoning, remainder or None
        # Do not strip the channel from echoed markup and pass it to the
        # tool parser as an unframed call.
        if has_channel:
            _, content = self._classify_bodies(model_output, final=True, json_answer=json_answer)
            return reasoning, content or None
        content_bodies = _CONTENT_RE.findall(model_output)""",
    mp,
)
txt = replace_once(
    txt,
    """        curr_reason, curr_content = self._classify_bodies(current_text)""",
    """        handoff = ""
        if self._glimmer_compat and not self._tool_handoff_done:
            self._checked_stream_tool_handoff = True
            if self._muse_can_handoff:
                handoff = self._streaming_tool_remainder(current_text)
        before_tool = current_text[: -len(handoff)] if handoff else current_text
        curr_reason, curr_content = self._classify_bodies(
            before_tool, final=bool(handoff), json_answer=self._muse_json_answer
        )""",
    mp,
)
txt = replace_once(
    txt,
    """        handoff = ""
        if not self._tool_handoff_done:
            remainder = self._tool_channel_remainder(current_text)
            if _FUNCTION_CALLS_OPEN in remainder or "<atem:invoke" in remainder:
                handoff = remainder
                self._tool_handoff_done = True
        if handoff:""",
    """        if handoff:
            self._tool_handoff_done = True""",
    mp,
)
txt = replace_once(
    txt,
    '''                handoff = f"to=commentary<|message|>{content_delta}<|eom|>{handoff}"
            return DeltaMessage(reasoning=reasoning_delta or None, content=handoff)''',
    '''                handoff = f"to=user<|message|>{content_delta}<|eom|>{handoff}"
            if reasoning_delta:
                handoff = f"to=self<|message|>{reasoning_delta}<|eom|>{handoff}"
            return DeltaMessage(content=handoff)''',
    mp,
)
mp.write_text(txt)

glimmer_tool = root / "tool_parsers/muse_glimmer_tool_parser.py"
patch(
    glimmer_tool,
    "    _preserve_string_parameters = False",
    "    _preserve_string_parameters = True\n    _glimmer_compat = True",
)

patch(glimmer_tool, '    _non_tool_recipients = ("self", "user", "commentary")\n', "")

tp = root / "tool_parsers/muse_tool_parser.py"
ttxt = tp.read_text()
ttxt = replace_once(
    ttxt,
    "    _preserve_string_parameters = True",
    "    _preserve_string_parameters = True\n    _glimmer_compat = False",
    tp,
)
ttxt = replace_once(
    ttxt,
    "            return {}  # MuseGlimmer keeps legacy decoding, so it never walks.",
    "            return {}",
    tp,
)
ttxt = replace_once(
    ttxt,
    "from vllm.renderers.chat_utils import make_tool_call_id",
    "from vllm.reasoning.muse_reasoning_parser import muse_expects_json\n"
    "from vllm.renderers.chat_utils import make_tool_call_id",
    tp,
)
ttxt = replace_once(
    ttxt,
    "    def _visible_channels(cls, text: str) -> tuple[str, str, bool, bool]:",
    """    def _visible_channels(
        cls, text: str, *, json_answer: bool = False
    ) -> tuple[str, str, bool, bool]:""",
    tp,
)
ttxt = replace_once(
    ttxt,
    "            elif rcpt in cls._content_recipients:",
    """            elif rcpt in cls._content_recipients and (not json_answer or rcpt == "user"):""",
    tp,
)
ttxt = replace_once(
    ttxt,
    """                current_text
            )

            # Trim the tail""",
    """                current_text, json_answer=self._glimmer_json_answer(request)
            )

            # Trim the tail""",
    tp,
)
ttxt = replace_once(
    ttxt,
    "    # ---------------- streaming ----------------",
    """    def _glimmer_json_answer(
        self, request: ChatCompletionRequest | ResponsesRequest
    ) -> bool:
        return self._glimmer_compat and muse_expects_json(request)

    def get_streaming_fallback_content(
        self, previous_text: str, request: ChatCompletionRequest | ResponsesRequest
    ) -> str | None:
        if not self._glimmer_compat:
            return None
        content, _, _, _ = self._visible_channels(
            previous_text, json_answer=self._glimmer_json_answer(request)
        )
        return content[self._streamed_content_len :] or None

    # ---------------- streaming ----------------""",
    tp,
)
tp.write_text(ttxt)

dp = root / "parser/abstract_parser.py"
dtxt = dp.read_text()
dtxt = replace_once(
    dtxt,
    """        fallback_fn = getattr(
            self._reasoning_parser, "get_streaming_fallback_content", None
        )
        if fallback_fn is not None and not state.reasoning_ended:""",
    """        owner = self._tool_parser if state.tool_call_text_started else (
            self._reasoning_parser if not state.reasoning_ended else None
        )
        fallback_fn = getattr(owner, "get_streaming_fallback_content", None)
        if fallback_fn is not None:""",
    dp,
)
dtxt = replace_once(
    dtxt,
    """        state = self._stream_state

        if not state.prompt_reasoning_checked""",
    """        state = self._stream_state
        set_response_format = getattr(self._reasoning_parser, "set_muse_response_format", None)
        if set_response_format is not None:
            set_response_format(request, self._tool_parser is not None)

        if not state.prompt_reasoning_checked""",
    dp,
)
dp.write_text(dtxt)
