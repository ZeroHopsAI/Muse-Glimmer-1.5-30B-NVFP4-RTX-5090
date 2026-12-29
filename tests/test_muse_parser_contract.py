"""Exercise the patched parser through vLLM's serving interface."""

import json

import pytest
from test_reasoning_turn import TOKENIZER, encode
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.parser.abstract_parser import DelegatingParser
from vllm.reasoning.muse_glimmer_reasoning_parser import MuseGlimmerReasoningParser
from vllm.tool_parsers.muse_glimmer_tool_parser import MuseGlimmerToolParser


class MuseParser(DelegatingParser):
    reasoning_parser_cls = MuseGlimmerReasoningParser
    tool_parser_cls = MuseGlimmerToolParser


TOOL = {
    "type": "function",
    "function": {
        "name": "lookup",
        "parameters": {
            "type": "object",
            "properties": {"zip": {"type": "string"}, "limit": {"type": "integer"}},
        },
    },
}
SCHEMA = {
    "type": "object",
    "properties": {"ok": {"type": "boolean"}},
    "required": ["ok"],
    "additionalProperties": False,
}
EOM = "<|eom|><|start|>assistant"
PROMPT = "<|start|>user<|message|>Find it.<|eot|><|start|>assistant"


def request(**kwargs):
    return ChatCompletionRequest(
        model="m", messages=[{"role": "user", "content": "Find it."}], **kwargs
    )


def call(value):
    return (
        ' to=lookup<|message|><atem:invoke name="lookup">'
        f'<atem:parameter name="zip">{value}</atem:parameter>'
        '<atem:parameter name="limit">2</atem:parameter></atem:invoke>'
    )


def stream(req, chunks, prompt=PROMPT, *, finished=True):
    parser = MuseParser(TOKENIZER, req.tools)
    messages = [
        parser.parse_delta(
            chunk,
            encode(chunk),
            req,
            prompt_token_ids=encode(prompt) if i == 0 else None,
            finished=finished and i == len(chunks) - 1,
        )
        for i, chunk in enumerate(chunks)
    ]
    return [message for message in messages if message is not None]


def tool_deltas(messages):
    return [tool for message in messages for tool in (message.tool_calls or [])]


def collect_calls(deltas):
    calls = {}
    for delta in deltas:
        if delta.id is not None:
            assert delta.index == len(calls)
            calls[delta.index] = (delta.function.name, "")
        else:
            assert delta.function.name is None
        name, args = calls[delta.index]
        calls[delta.index] = (name, args + (delta.function.arguments or ""))
    return [(name, json.loads(args)) for name, args in calls.values()]


@pytest.mark.parametrize("split", [False, True])
def test_preserves_both_tool_calls_and_argument_types(split):
    req = request(tools=[TOOL], tool_choice="auto")
    first = call("079110")
    second = call("79110")
    thinking = " to=self<|message|>I should look this up."
    history = f"{PROMPT}{call('old')}<|eot|>{PROMPT}"
    full = thinking + EOM + first + EOM + second + "<|eot|>"
    chunks = [full]
    if split:
        chunks = [thinking + EOM, first[:-3], first[-3:] + EOM + second, "<|eot|>"]

    messages = stream(req, chunks, prompt=history)
    assert "".join(message.reasoning or "" for message in messages) == "I should look this up."
    assert not any(message.content for message in messages)
    calls = tool_deltas(messages)
    assert len({tool.id for tool in calls if tool.id is not None}) == 2

    parser = MuseParser(TOKENIZER, req.tools)
    reasoning, content, full_calls = parser.parse(full, req, enable_auto_tools=True)
    assert reasoning == "I should look this up."
    assert content is None
    assert collect_calls(calls) == [(f.name, json.loads(f.arguments)) for f in full_calls] == [
        ("lookup", {"zip": "079110", "limit": 2}),
        ("lookup", {"zip": "79110", "limit": 2}),
    ]


@pytest.mark.parametrize("tail", [" to", " <", " to=person"])
@pytest.mark.parametrize("after_tool", [False, True])
def test_flushes_literal_content_at_generation_limit(tail, after_tool):
    req = request(tools=[TOOL], tool_choice="auto") if after_tool else request()
    prefix = [call("79110") + EOM] if after_tool else []
    header = " to=user<|message|>"
    messages = stream(req, prefix + [header + "Send" + tail, ""])
    assert "".join(message.content or "" for message in messages) == "Send" + tail


@pytest.mark.parametrize("kind", ["json_schema", "json_object", "structured_outputs", "plain"])
@pytest.mark.parametrize("split", [False, True])
def test_commentary_stays_out_of_json_content(kind, split):
    options = {
        "json_schema": {
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "status", "strict": True, "schema": SCHEMA},
            }
        },
        "json_object": {"response_format": {"type": "json_object"}},
        "structured_outputs": {"structured_outputs": {"json": SCHEMA}},
        "plain": {},
    }
    req = request(**options[kind])
    reasoning = " to=self<|message|>Think."
    commentary = " to=commentary<|message|>Checking."
    answer = ' to=user<|message|>{"ok":true}<|eot|>'
    full = reasoning + EOM + commentary + EOM + answer
    chunks = [reasoning + EOM, commentary, EOM + answer] if split else [full]
    messages = stream(req, chunks)
    assert "".join(message.reasoning or "" for message in messages) == "Think."
    expected = 'Checking.{"ok":true}' if kind == "plain" else '{"ok":true}'
    streamed_content = "".join(message.content or "" for message in messages)
    parser = MuseParser(TOKENIZER, req.tools)
    assert parser.parse(full, req)[1] == streamed_content == expected
    if kind != "plain":
        assert json.loads(streamed_content) == {"ok": True}


def test_json_after_a_tool_call_excludes_commentary():
    req = request(tools=[TOOL], tool_choice="auto", response_format={"type": "json_object"})
    tools = call("79110") + EOM
    commentary = " to=commentary<|message|>Checked."
    answer = ' to=user<|message|>{"ok":true}<|eot|>'
    messages = stream(req, [tools, commentary, EOM + answer])
    assert len([c for msg in messages for c in (msg.tool_calls or [])]) == 1
    assert "".join(msg.content or "" for msg in messages) == '{"ok":true}'
    parser = MuseParser(TOKENIZER, req.tools)
    assert parser.parse(tools + commentary + EOM + answer, req, enable_auto_tools=True)[1] == '{"ok":true}'


@pytest.mark.parametrize("recipient", ["user", "commentary", "developer", "self"])
def test_echoed_markup_never_invokes_tools(recipient):
    req = request(tools=[TOOL], tool_choice="auto")
    echo = call("79110").replace("to=lookup", f"to={recipient}")
    for suffix in ["", EOM + call("91000")]:
        full = echo + suffix + "<|eot|>"
        parser = MuseParser(TOKENIZER, req.tools)
        _, _, calls = parser.parse(full, req, enable_auto_tools=True)
        streamed = [tool.function for msg in stream(req, [full]) for tool in (msg.tool_calls or [])]
        for received in (calls, streamed):
            assert [json.loads(c.arguments)["zip"] for c in received or []] == (["91000"] if suffix else [])


def test_reasoning_on_both_sides_of_tool_handoff():
    req = request(tools=[TOOL], tool_choice="auto")
    before = " to=self<|message|>Before."
    after = " to=self<|message|>After.<|eom|>"
    messages = stream(req, [before + EOM + call("79110") + EOM + after])
    assert "".join(msg.reasoning or "" for msg in messages) == "Before.After."
    assert sum(len(msg.tool_calls or []) for msg in messages) == 1


@pytest.mark.parametrize("tools", [None, [TOOL]])
def test_disabled_tools_do_not_expose_pending_reasoning(tools):
    req = request(tools=tools, tool_choice="none", include_reasoning=False)
    text = " to=self<|message|>private" + EOM + call("79110")
    for msg in stream(req, [text]):
        assert not msg.content
        assert not msg.tool_calls
    parser = MuseParser(TOKENIZER, req.tools)
    _, content, calls = parser.parse(text, req, enable_auto_tools=True)
    assert not content
    assert not calls


def test_streams_string_members_before_invoke_close():
    req = request(tools=[TOOL], tool_choice="auto")
    chunks = [
        ' to=lookup<|message|><atem:inv',
        'oke name="lookup"><atem:parameter name="zip">079<',
        'literal> "quoted" é\\\n</atem:para',
        'meter><atem:parameter name="limit">2</atem:parameter>',
        "</atem:invoke><|eot|>",
    ]

    partial = tool_deltas(stream(req, chunks[:-1], finished=False))
    assert partial[0].function.arguments == '{"zip": "079'
    assert all(delta.id is None for delta in partial[1:])
    assert "".join(delta.function.arguments or "" for delta in partial) == (
        json.dumps({"zip": '079<literal> "quoted" é\\\n', "limit": 2}, ensure_ascii=False)[:-1]
    )
    complete = stream(req, chunks)
    assert collect_calls(tool_deltas(complete)) == [
        ("lookup", {"zip": '079<literal> "quoted" é\\\n', "limit": 2})
    ]
    assert tool_deltas(complete)[-1].function.arguments == "}"


@pytest.mark.parametrize(
    "prefix,recipient,tail",
    [
        ("def f():\n    ", "to=target", "\n    return to"),
        ("send email ", "to=bob", " today"),
        ("a  ", "to=b", " c"),
    ],
)
def test_streamed_string_preserves_whitespace_before_recipient_like_text(
    prefix, recipient, tail
):
    req = request(tools=[TOOL], tool_choice="auto")
    opening = (
        ' to=lookup<|message|><atem:invoke name="lookup">'
        '<atem:parameter name="zip">'
    )
    closing = "</atem:parameter></atem:invoke><|eot|>"
    full = opening + prefix + recipient + tail + closing
    _, _, calls = MuseParser(TOKENIZER, req.tools).parse(
        full, req, enable_auto_tools=True
    )
    for chunks in (
        [opening + prefix, recipient, tail, closing],
        [opening + prefix, recipient, tail + closing],
    ):
        args = "".join(
            delta.function.arguments or "" for delta in tool_deltas(stream(req, chunks))
        )
        assert args == calls[0].arguments == json.dumps({"zip": prefix + recipient + tail})


@pytest.mark.parametrize("split", [False, True])
def test_malformed_tags_cannot_swallow_the_next_invoke(split):
    req = request(tools=[TOOL], tool_choice="auto")
    bad = '<atem:invoke bogus<atem:invoke name="abandoned">'
    recovered = (
        '<atem:invoke name="lookup"><atem:parameter name="zip">'
        '00123\n</atem:invoke>'
    )
    full = f" to=lookup<|message|>{bad}{recovered}<|eot|>"
    # A delta ending inside a malformed tag still has no complete invoke opener.
    cut = full.index('bogus') + len('bogus')
    chunks = [full[:cut], full[cut:]] if split else [full]
    assert collect_calls(tool_deltas(stream(req, chunks))) == [
        ("lookup", {"zip": "00123"})
    ]
    assert MuseParser(TOKENIZER, req.tools).parse(full, req, True)[2][0].name == "lookup"


@pytest.mark.parametrize("split", [False, True])
def test_identical_calls_after_unclosed_invoke(split):
    req = request(tools=[TOOL], tool_choice="auto")
    abandoned = ' to=abandoned<|message|><atem:invoke name="abandoned">'
    full = abandoned + EOM + call("79110") + EOM + call("79110") + "<|eot|>"
    expected = [("lookup", {"zip": "79110", "limit": 2})] * 2
    chunks = [abandoned, full[len(abandoned):]] if split else [full]
    assert collect_calls(tool_deltas(stream(req, chunks))) == expected
    parsed = MuseParser(TOKENIZER, req.tools).parse(full, req, True)[2]
    assert [(fn.name, json.loads(fn.arguments)) for fn in parsed] == expected


def test_named_request_consumes_extra_calls():
    req = request(
        tools=[TOOL, {"type": "function", "function": {"name": "other"}}],
        tool_choice={"type": "function", "function": {"name": "lookup"}},
    )
    extra = ' to=other<|message|><atem:invoke name="other"></atem:invoke>'
    full = extra + EOM + call("79110") + EOM + extra + "<|eot|>"
    assert collect_calls(tool_deltas(stream(req, [extra + EOM, call("79110"), EOM + extra]))) == [
        ("lookup", {"zip": "79110", "limit": 2})
    ]
    parser = MuseParser(TOKENIZER, req.tools)
    _, content, parsed = parser.parse(full, req, enable_auto_tools=True)
    assert content is None
    assert [(fn.name, json.loads(fn.arguments)) for fn in parsed] == [
        ("lookup", {"zip": "79110", "limit": 2})
    ]
    assert parser.parse(extra, req, enable_auto_tools=True)[1:] == (None, [])


def test_decodes_xml_attribute_names_once_before_schema_lookup():
    key = """a<&"'>&amp;"""
    encoded = "a&lt;&amp;&quot;&#39;&gt;&amp;amp;"
    tool = {
        "type": "function",
        "function": {
            "name": "lookup",
            "parameters": {"properties": {key: {"type": "string"}}},
        },
    }
    req = request(tools=[tool], tool_choice="auto")
    start = f' to=lookup<|message|><atem:invoke name="lookup"><atem:parameter name="{encoded}">'
    chunks = [start + "00", "12</atem:parameter></atem:invoke><|eot|>"]
    partial = tool_deltas(stream(req, chunks[:1], finished=False))
    assert partial[0].function.arguments == json.dumps({key: "00"})[:-2]
    assert collect_calls(tool_deltas(stream(req, chunks))) == [("lookup", {key: "0012"})]
    parsed = MuseParser(TOKENIZER, req.tools).parse("".join(chunks), req, True)[2]
    assert json.loads(parsed[0].arguments) == {key: "0012"}


@pytest.mark.parametrize("named", [False, True])
def test_compiles_forced_atem_grammar_with_real_tokenizer(named):
    import xgrammar as xgr

    tool = {
        "type": "function",
        "function": {
            "name": "find",
            "parameters": {
                "type": "object",
                "properties": {"a&b": {"type": "string"}, "optional": {"type": "integer"}},
                "required": ["a&b"],
            },
        },
    }
    req = request(tools=[tool, TOOL], tool_choice=tool if named else "required")
    parser = MuseParser(TOKENIZER, req.tools)
    parser.adjust_request(req)
    assert req.resolve_reasoning_ended(parser, encode(PROMPT)) is True
    assert not req.skip_special_tokens
    compiler = xgr.GrammarCompiler(xgr.TokenizerInfo.from_huggingface(TOKENIZER))
    grammar = compiler.compile_structural_tag(req.structured_outputs.structural_tag)

    def accepts(text):
        matcher = xgr.GrammarMatcher(grammar)
        return all(matcher.accept_token(t) for t in encode(text) + [TOKENIZER.eos_token_id])

    def atem(name, fields=""):
        return (
            f' to={name}<|message|><atem:function_calls>\n<atem:invoke name="{name}">\n'
            f"{fields}</atem:invoke>\n</atem:function_calls>"
        )

    thinking = " to=self<|message|>Checking." + EOM
    field = '<atem:parameter name="a&amp;b">value</atem:parameter>\n'
    optional = '<atem:parameter name="optional">2</atem:parameter>\n'
    assert accepts(atem("find", field))
    assert accepts(thinking + atem("find", field + optional))
    assert accepts(atem("lookup")) == (not named)
    assert not accepts(thinking + " to=user<|message|>Done.")
    assert not accepts(atem("find", optional))
    assert not accepts(atem("find", field + field))
    assert not accepts(atem("find", field).replace('name="find"', 'name="lookup"'))
    assert not accepts(atem("find", field) + EOM + atem("find", field))
    generated = thinking + atem("find", field + optional)
    expected = [("find", {"a&b": "value", "optional": 2})]
    assert collect_calls(tool_deltas(stream(req, [thinking, generated[len(thinking):]]))) == expected
    assert [(fn.name, json.loads(fn.arguments)) for fn in parser.parse(generated, req, enable_auto_tools=True)[2]] == expected


def test_streaming_parser_reuses_compiled_lexer_and_vocab(monkeypatch):
    from vllm.parser.muse import MuseParser as EngineMuseParser

    class CountingTokenizer:
        def __init__(self):
            self.vocab_reads = 0

        def __getattr__(self, attr):
            return getattr(TOKENIZER, attr)

        def get_vocab(self):
            self.vocab_reads += 1
            return TOKENIZER.get_vocab()

    tokenizer = CountingTokenizer()
    first = EngineMuseParser(tokenizer)._engine
    assert tokenizer.vocab_reads == 1
    tokenizer.vocab_reads = 0
    second, third = [EngineMuseParser(tokenizer)._engine for _ in range(2)]
    assert tokenizer.vocab_reads == 0
    assert first._lexer._shape is second._lexer._shape is third._lexer._shape
    assert first._lexer is not second._lexer
    first.feed("<|sta", [])
    assert first._lexer.buffer == "<|sta"
    assert not second._lexer.buffer

    def replacement_vocab():
        return {**TOKENIZER.get_vocab(), "<|message|>": 1}

    replacement = CountingTokenizer()
    monkeypatch.setattr(replacement, "get_vocab", replacement_vocab)
    reloaded = EngineMuseParser(replacement)._engine
    assert reloaded._resolved_token_ids[1] == "MSG"
    assert 1 not in first._resolved_token_ids
