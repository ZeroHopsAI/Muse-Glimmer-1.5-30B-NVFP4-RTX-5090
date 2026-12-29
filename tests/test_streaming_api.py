"""Run against the patched vLLM installation inside the serving image."""

import asyncio
import json
from importlib.util import find_spec
from types import SimpleNamespace
from unittest import SkipTest

if find_spec("vllm") is None:
    raise SkipTest("requires the Muse Glimmer vLLM image")

import httpx2
import pytest
from anthropic import AsyncAnthropic
from fastapi import FastAPI
from vllm.entrypoints.anthropic.api_router import attach_router
from vllm.entrypoints.anthropic.serving import AnthropicServingMessages
from vllm.entrypoints.generate.base.protocol import RequestResponseMetadata
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.entrypoints.openai.chat_completion.serving import OpenAIServingChat
from vllm.outputs import CompletionOutput, RequestOutput


def chat_stream_args(
    *, echo=False, usage=True, details=True, cached=4, created=2, pause=None
):
    serving = OpenAIServingChat.__new__(OpenAIServingChat)
    serving.response_role = "assistant"
    serving.online_renderer = SimpleNamespace(
        parser=None,
        parser_kwargs=lambda _: {},
        enable_auto_tools=False,
        include_reasoning_tokens_details=True,
        get_chat_response_role=lambda _request, role, _params: role,
    )
    serving.enable_force_include_usage = False
    serving.enable_prompt_tokens_details = details
    serving.enable_log_outputs = False
    serving.enable_per_request_metrics = False
    serving.system_fingerprint = None

    conversation = [{"role": "assistant", "content": "Echo me"}]
    request = ChatCompletionRequest(
        model="muse",
        messages=conversation,
        stream=True,
        echo=echo,
        stream_options={"include_usage": True, "continuous_usage_stats": True}
        if usage
        else None,
    )

    async def outputs():
        if pause is not None:
            await pause()
        yield RequestOutput(
            "request",
            "prompt",
            list(range(10)),
            None,
            [],
            False,
            num_cached_tokens=cached,
            num_cache_creation_tokens=created,
        )
        if pause is not None:
            await pause()
        output = CompletionOutput(0, "Generated", [10], None, None, finish_reason="stop")
        yield RequestOutput("request", None, None, None, [output], True)

    return serving, (
        request,
        outputs(),
        "request",
        "muse",
        conversation,
        None,
        RequestResponseMetadata(request_id="request"),
    )


@pytest.mark.parametrize(
    "usage, details, cached, created, mm_tokens",
    [
        (True, True, 4, 2, {"image": 1}),
        (True, True, 0, None, None),
        (True, True, None, None, None),
        (True, False, 4, 2, {"image": 1}),
        (False, True, 4, 2, {"image": 1}),
    ],
)
def test_chat_streamed_echo_prompt_tokens_details(
    usage, details, cached, created, mm_tokens
):
    async def collect():
        serving, args = chat_stream_args(
            echo=True, usage=usage, details=details, cached=cached, created=created
        )
        return [
            frame
            async for frame in serving.chat_completion_stream_generator(
                *args, mm_token_counts=mm_tokens
            )
        ]

    *frames, done = asyncio.run(collect())
    assert done == "data: [DONE]\n\n"
    role, echo, generated, *tail = [
        json.loads(frame.removeprefix("data: ")) for frame in frames
    ]
    assert role["choices"][0]["delta"]["role"] == "assistant"
    assert echo["choices"][0]["delta"]["content"] == "Echo me"
    assert generated["choices"][0]["delta"]["content"] == "Generated"
    if not usage:
        assert "usage" not in echo
        assert not tail
        return

    (final_usage,) = tail
    assert final_usage["choices"] == []
    assert echo["usage"]["prompt_tokens"] == 10
    assert echo["usage"]["completion_tokens"] == 0
    assert echo["usage"]["completion_tokens_details"] == {"reasoning_tokens": 0}
    assert final_usage["usage"]["completion_tokens"] == 1
    if details and cached is not None:
        expected = role["usage"]["prompt_tokens_details"]
        assert echo["usage"]["prompt_tokens_details"] == expected
        assert expected["cached_tokens"] == cached
        assert expected["created_cache_tokens"] == created
        assert expected["multimodal_tokens"] == mm_tokens
        assert final_usage["usage"]["prompt_tokens_details"] == {
            key: value for key, value in expected.items() if value is not None
        }
    else:
        assert "prompt_tokens_details" not in echo["usage"]


@pytest.mark.parametrize("interval", [None, 0, 0.001])
def test_anthropic_keep_alive_stream_decodes_with_sdk(interval):
    async def run():
        app = FastAPI()
        attach_router(app)
        if interval is not None:
            app.state.args = SimpleNamespace(sse_keep_alive_interval=interval)
        keep_alive = asyncio.Event()

        async def pause():
            await keep_alive.wait()
            keep_alive.clear()

        async def create_messages(_request, _raw_request):
            serving, args = chat_stream_args(pause=pause if interval else None)
            converter = AnthropicServingMessages.__new__(AnthropicServingMessages)
            return converter.message_stream_converter(
                serving.chat_completion_stream_generator_raw(*args)
            )

        app.state.anthropic_serving_messages = SimpleNamespace(
            create_messages=create_messages
        )
        frames = []

        async def recording_app(scope, receive, send):
            async def record(message):
                if message["type"] == "http.response.body" and message.get("body"):
                    frame = message["body"]
                    frames.append(frame)
                    if frame == b": keep-alive\n\n":
                        keep_alive.set()
                await send(message)

            await app(scope, receive, record)

        transport = httpx2.ASGITransport(app=recording_app)
        async with AsyncAnthropic(
            api_key="test-key",
            base_url="http://test",
            http_client=httpx2.AsyncClient(transport=transport),
        ) as client, client.messages.stream(
            model="muse",
            max_tokens=8,
            messages=[{"role": "user", "content": "Hi"}],
        ) as stream:
            message = await stream.get_final_message()

        assert message.content[0].text == "Generated"
        assert message.stop_reason == "end_turn"
        assert message.usage.input_tokens == 4
        assert message.usage.cache_read_input_tokens == 4
        assert message.usage.cache_creation_input_tokens == 2
        assert message.usage.output_tokens == 1
        if interval:
            assert frames[0] == frames[2] == b": keep-alive\n\n"
            del frames[2]
            del frames[0]
        assert [frame.split(b"\n", 1)[0] for frame in frames] == [
            b"event: message_start",
            b"event: content_block_start",
            b"event: content_block_delta",
            b"event: content_block_stop",
            b"event: message_delta",
            b"event: message_stop",
        ]

    asyncio.run(asyncio.wait_for(run(), timeout=5))


@pytest.mark.parametrize("anthropic", [False, True])
def test_sse_streams_atem_input_before_the_invoke_closes(anthropic):
    from test_muse_parser_contract import EOM, PROMPT, TOKENIZER, TOOL, MuseParser, encode

    async def collect():
        serving, base_args = chat_stream_args()
        serving.online_renderer.parser = MuseParser
        serving.online_renderer.enable_auto_tools = True
        serving.online_renderer.effective_chat_params = lambda _: None
        req = ChatCompletionRequest(
            model="muse",
            messages=[{"role": "user", "content": "Find it."}],
            tools=[TOOL],
            tool_choice="auto",
            stream=True,
            stream_options={"include_usage": True, "continuous_usage_stats": True},
        )
        parser = MuseParser(TOKENIZER, req.tools)
        invoke_closed = False

        async def outputs():
            head = (
                ' to=lookup<|message|><atem:invoke name="lookup">'
                '<atem:parameter name="zip">079'
            )
            output = CompletionOutput(0, head, encode(head), None, None)
            yield RequestOutput("request", PROMPT, encode(PROMPT), None, [output], False)
            nonlocal invoke_closed
            invoke_closed = True
            tail = (
                "110</atem:parameter></atem:invoke>"
                + EOM + " to=self<|message|>Checked."
                + EOM + " to=user<|message|>Done.<|eot|>"
            )
            output = CompletionOutput(0, tail, encode(tail), None, None, finish_reason="stop")
            yield RequestOutput("request", None, None, None, [output], True)

        args = (req, outputs(), *base_args[2:5], TOKENIZER, base_args[-1])
        if anthropic:
            converter = AnthropicServingMessages.__new__(AnthropicServingMessages)
            frames = converter.message_stream_converter(
                serving.chat_completion_stream_generator_raw(*args, parser=parser)
            )
        else:
            frames = serving.chat_completion_stream_generator(*args, parser=parser)
        return [
            (invoke_closed, json.loads(data))
            async for frame in frames
            for line in frame.splitlines()
            if line.startswith("data: ") and (data := line[6:]) != "[DONE]"
        ]

    frames = asyncio.run(collect())
    if anthropic:
        assert not any(frame["type"] == "error" for _, frame in frames)
        starts = [
            frame["content_block"] for _, frame in frames
            if frame["type"] == "content_block_start"
        ]
        assert [block["type"] for block in starts] == ["tool_use", "thinking", "text"]
        assert starts[0]["name"] == "lookup"
        fragments = [
            (closed, frame["delta"]["partial_json"])
            for closed, frame in frames
            if frame.get("delta", {}).get("type") == "input_json_delta"
        ]
        assert any(frame.get("delta", {}).get("text") == "Done." for _, frame in frames)
    else:
        choices = [
            (closed, choice) for closed, frame in frames for choice in frame["choices"]
        ]
        fragments = [
            (closed, item["function"]["arguments"])
            for closed, choice in choices
            for item in choice["delta"].get("tool_calls", [])
        ]
        assert any(choice["delta"].get("content") == "Done." for _, choice in choices)
        assert any(choice["finish_reason"] == "tool_calls" for _, choice in choices)

    assert fragments == [(False, '{"zip": "079'), (True, '110"}')]


def test_responses_orders_atem_argument_tail_before_following_channels():
    from test_muse_parser_contract import EOM, TOOL, request, stream
    from vllm.entrypoints.openai.responses.streaming_events import split_delta

    req = request(tools=[TOOL], tool_choice="auto")
    opening = (
        ' to=lookup<|message|><atem:invoke name="lookup">'
        '<atem:parameter name="zip">0'
    )
    tail = (
        "10</atem:parameter></atem:invoke>"
        + EOM + " to=self<|message|>Checked."
        + EOM + " to=user<|message|>Done.<|eot|>"
    )
    _, combined = stream(req, [opening, tail])
    tool, reasoning, text = split_delta(combined)
    assert tool.tool_calls[0].function.arguments == '10"}'
    assert reasoning.reasoning == "Checked."
    assert text.content == "Done."
