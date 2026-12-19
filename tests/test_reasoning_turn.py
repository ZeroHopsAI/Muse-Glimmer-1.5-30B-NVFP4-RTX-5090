"""Run against the patched vLLM installation inside the serving image."""

import os
import random
from importlib.util import find_spec
from pathlib import Path
from unittest import SkipTest

MODEL_DIR = Path(os.environ.get("MODEL_DIR", Path.home() / "models/meta-models/Muse-Glimmer-1.5-30B-NVFP4"))
if find_spec("vllm") is None or not (MODEL_DIR / "tokenizer.json").is_file():
    raise SkipTest("requires the Muse Glimmer vLLM image and tokenizer")

import pytest
from transformers import AutoTokenizer
from vllm.reasoning.muse_glimmer_reasoning_parser import MuseGlimmerReasoningParser
from vllm.reasoning.muse_reasoning_parser import MuseReasoningParser
from vllm.v1.token_buffer import TokenIdsView

TOKENIZER = AutoTokenizer.from_pretrained(MODEL_DIR)
TEXT = [
    "<|start|>", "<|message|>", "<|eom|>", "<|eot|>", "assistant", "assistant\n", "user", "developer",
    " to=self", "to=self", "to=user", " to=browser.search", "to=tools.lookup", "<atem:function_calls>",
    '<atem:invoke name="lookup">', "</atem:invoke>", "plain words here", "\n", " ", "日本語", "é", "{\"code\": 1}",
]


def encode(text):
    return TOKENIZER(text, add_special_tokens=False)["input_ids"]


PARTS = [encode(text) for text in TEXT]
PARTS.append(encode("<") + encode("|start|>assistant"))
PARTS.append(encode("日本語")[:-1])
PARTS.append(encode("é")[:1] if len(encode("é")) > 1 else encode("😀")[:-1])
OPENER = encode("<|start|>assistant")


class Recorder:
    def __init__(self):
        self.lengths = []

    def __getattr__(self, name):
        return getattr(TOKENIZER, name)

    def decode(self, ids, *args, **kwargs):
        self.lengths.append(len(ids))
        return TOKENIZER.decode(ids, *args, **kwargs)


def parsers(cls, structured):
    recorder = Recorder()
    patched, stock = cls(recorder), cls(TOKENIZER)
    stock._turn_text = lambda ids: TOKENIZER.decode(list(ids))
    patched._for_structured_output = stock._for_structured_output = structured
    return patched, stock, recorder


def test_literal_opener_decodes_like_the_marker_token():
    assert TOKENIZER.decode(PARTS[len(TEXT)]) == "<|start|>assistant"
    assert TOKENIZER.convert_tokens_to_ids("<|start|>") not in PARTS[len(TEXT)]


@pytest.mark.parametrize("cls", [MuseGlimmerReasoningParser, MuseReasoningParser])
@pytest.mark.parametrize("structured", [False, True])
def test_matches_full_decode_on_random_turns(cls, structured):
    patched, stock, _ = parsers(cls, structured)
    rng = random.Random(11)
    seen = set()
    for _ in range(6000):
        ids = [token for part in rng.choices(PARTS, k=rng.randrange(1, 14)) for token in part]
        expected = stock.is_reasoning_end(ids)
        seen.add(expected)
        assert patched.is_reasoning_end(ids) is expected
        assert patched.is_reasoning_end_streaming(TokenIdsView(ids[:-1], ids[-1:]), ids[-1:]) is expected
    assert seen == {False, True}


@pytest.mark.parametrize("structured", [False, True])
@pytest.mark.parametrize(
    "tail,ended",
    [
        ("", (False, False)),
        (" to=self<|message|>thinking", (False, False)),
        (" to=self<|message|>done<|eom|> to=user<|message|>{", (False, True)),
        (' to=self<|message|>x<|eom|> to=tools.lookup<|message|><atem:function_calls><atem:invoke name="a">', (True, True)),
    ],
)
def test_long_prompt_decodes_only_the_current_turn(structured, tail, ended):
    patched, stock, recorder = parsers(MuseGlimmerReasoningParser, structured)
    history = encode("<|start|>user<|message|>" + "ledger window " * 30000 + "<|eot|>")
    history += encode('<|start|>assistant to=tools.lookup<|message|><atem:function_calls><atem:invoke name="a"><|eot|>')
    ids = history + OPENER + encode(tail)
    assert len(history) > 60000
    for candidate in (ids, tuple(ids), TokenIdsView(ids[:-1], ids[-1:])):
        recorder.lengths.clear()
        assert patched.is_reasoning_end(candidate) is ended[structured]
        assert max(recorder.lengths) == len(ids) - len(history)
    assert stock.is_reasoning_end(ids) is ended[structured]


def test_prompt_without_an_open_assistant_turn_is_decoded_whole():
    patched, stock, recorder = parsers(MuseGlimmerReasoningParser, False)
    ids = OPENER + encode(' to=tools.lookup<|message|><atem:invoke name="a"><|eot|><|start|>user<|message|>next')
    assert patched.is_reasoning_end(ids) is stock.is_reasoning_end(ids) is True
    assert recorder.lengths[-1] == len(ids)
    recorder.lengths.clear()
    plain = encode("no markers at all " * 2000)
    assert patched.is_reasoning_end(plain) is stock.is_reasoning_end(plain) is False
    assert recorder.lengths == [len(plain)]


def test_other_profile_and_decoders_keep_the_full_decode():
    patched, _, recorder = parsers(MuseReasoningParser, False)
    ids = encode("<|start|>user<|message|>hello<|eot|>") + OPENER
    patched.is_reasoning_end(ids)
    assert recorder.lengths == [len(ids)]

    class OtherDecoder(Recorder):
        backend_tokenizer = type("Backend", (), {"decoder": object()})()

    glimmer = MuseGlimmerReasoningParser(OtherDecoder())
    glimmer.is_reasoning_end(ids)
    assert glimmer.model_tokenizer.lengths == [len(ids)]


def test_decode_errors_still_mean_reasoning_is_open():
    patched, stock, _ = parsers(MuseGlimmerReasoningParser, False)
    stock._turn_text = lambda ids: TOKENIZER.decode(ids)
    assert patched.is_reasoning_end([None]) is stock.is_reasoning_end([None]) is False


@pytest.mark.parametrize("distance", [2, 4095, 4096, 4097, 4098, 8191, 8192, 8193])
def test_finds_the_opener_at_any_distance_from_the_end(distance):
    patched, stock, recorder = parsers(MuseGlimmerReasoningParser, False)
    filler = encode(" to=self<|message|>" + "amber " * 9000)
    ids = encode("<|start|>user<|message|>question<|eot|>") * 4000 + OPENER + filler[: distance - len(OPENER)]
    assert patched.is_reasoning_end(ids) is stock.is_reasoning_end(ids) is False
    assert max(recorder.lengths) == distance
