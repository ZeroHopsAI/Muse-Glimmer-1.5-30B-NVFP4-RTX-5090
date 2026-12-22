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


def stream(req, chunks, prompt=PROMPT):
    parser = MuseParser(TOKENIZER, req.tools)
    messages = [
        parser.parse_delta(
            chunk,
            encode(chunk),
            req,
            prompt_token_ids=encode(prompt) if i == 0 else None,
            finished=i == len(chunks) - 1,
        )
        for i, chunk in enumerate(chunks)
    ]
    return [message for message in messages if message is not None]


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
    calls = [tool for message in messages for tool in (message.tool_calls or [])]
    assert [tool.index for tool in calls] == [0, 1]
    assert len({tool.id for tool in calls}) == 2

    parser = MuseParser(TOKENIZER, req.tools)
    reasoning, content, full_calls = parser.parse(full, req, enable_auto_tools=True)
    assert reasoning == "I should look this up."
    assert content is None
    for received in ([c.function for c in calls], full_calls):
        assert [f.name for f in received] == ["lookup", "lookup"]
        assert [json.loads(f.arguments) for f in received] == [
            {"zip": "079110", "limit": 2},
            {"zip": "79110", "limit": 2},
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
