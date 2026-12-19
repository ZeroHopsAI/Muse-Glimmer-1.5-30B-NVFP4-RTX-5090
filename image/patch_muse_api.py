"""Fix Muse Glimmer 1.5 API, reasoning parser, and /v1/messages prefix-cache probe:
1. Define reasoning_start_str / reasoning_end_str on MuseReasoningParser so
   Anthropic thinking.budget_tokens works (instead of HTTP 400) and startup
   auto-initializes reasoning token IDs cleanly.
2. Enable count_reasoning_tokens on MuseGlimmerReasoningParser so
   usage.reasoning_tokens is reported accurately instead of always 0.
3. Mark the StructuredOutputManager reasoner instance with
   _for_structured_output=True so response_format: json_schema activates the
   grammar on `to=user<|message|>` without altering DelegatingParser tool
   handoff or streaming.
4. Strip HF `{% generation %}` / `{% endgeneration %}` tags inside
   Anthropic's _detect_merge_inline_system probe so inline system messages
   stay inline instead of invalidating the conversation prefix cache.
5. Apply the server's SSE keep-alive interval to streaming /v1/messages.
6. Include prompt token details in continuous usage for chat echo chunks.
"""
from pathlib import Path

import vllm

root = Path(vllm.__file__).resolve().parent

# 1-3a. Patch vllm/reasoning/muse_reasoning_parser.py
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

old_cnt = """    def count_reasoning_tokens(self, token_ids: Sequence[int]) -> int:
        \"\"\"Count reasoning-body tokens, excluding header and marker tokens.\"\"\"
        if self._glimmer_compat:
            return super().count_reasoning_tokens(token_ids)"""
new_cnt = """    def count_reasoning_tokens(self, token_ids: Sequence[int]) -> int:
        \"\"\"Count reasoning-body tokens, excluding header and marker tokens.\"\"\""""
assert txt.count(old_cnt) == 1, f"Expected 1 old_cnt anchor in {mp}"
txt = txt.replace(old_cnt, new_cnt, 1)

mp.write_text(txt)
print(f"Patched {mp}")

# 3b. Patch vllm/v1/structured_output/__init__.py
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

# 4. Patch vllm/entrypoints/anthropic/serving.py inline-system probe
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

# 5. Wrap the final Anthropic SSE stream, after event conversion.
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

# 6. Match role and final usage details on echoed chat content.
cp = root / "entrypoints/openai/chat_completion/serving.py"
ctxt = cp.read_text()
echo_usage = """                                            _make_completion_tokens_details(0)
                                            if self._include_reasoning_tokens_details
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
