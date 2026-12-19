import importlib.util
import json
import os
import random
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = Path(os.environ.get("MODEL_DIR", Path.home() / "models/meta-models/Muse-Glimmer-1.5-30B-NVFP4"))

spec = importlib.util.spec_from_file_location("muse_token_cache", ROOT / "image/muse_token_cache.py")
cache_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cache_module)

WORDS = ["def", "return", " value", "\n\n", "    ", "naïve", "日本語", "🙂", "x=1;", "</tool>", "<", "|", ">", "<|",
         "|>", "<|eot|>", "<|start|>", "<|nope|>", " the", " of", "\t", "\r\n", "'s", "12345", " ", "A", "é"]


class Spy:
    """Forwards to the tokenizer and records how much text each call encoded."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.chars = []

    def __call__(self, text, **kwargs):
        self.chars.append(len(text) if isinstance(text, str) else sum(map(len, text)))
        return self.tokenizer(text, **kwargs)


def filler(rng, n):
    return "".join(rng.choice(WORDS) for _ in range(n))


class FakeBackend:
    def __init__(self, spec):
        self.spec = spec
        self.encode_special_tokens = False

    def to_str(self):
        return json.dumps(self.spec)


class FakeTokenizer:
    split_special_tokens = False

    def __init__(self, spec):
        self.backend_tokenizer = FakeBackend(spec)


class CommonPrefixTests(unittest.TestCase):
    def test_matches_naive_scan(self):
        rng = random.Random(5)
        base = "".join(rng.choice("ab<|>") for _ in range(200_000))
        for cut in (0, 1, 63, 64, 65, 65_535, 65_536, 65_537, 131_072, 199_999, 200_000):
            other = base[:cut] + "Z" + base[cut + 1:]
            self.assertEqual(cache_module.common_prefix(base, other), min(cut, len(base)))
            self.assertEqual(cache_module.common_prefix(base, base[:cut]), cut)
        self.assertEqual(cache_module.common_prefix(base, base), len(base))


class AnalyzeTests(unittest.TestCase):
    def spec(self, **token):
        added = {"content": "<|eot|>", "id": 7, "special": True, "lstrip": False, "rstrip": False,
                 "single_word": False, "normalized": False} | token
        return {"normalizer": None, "model": {"type": "BPE", "dropout": None}, "pre_tokenizer": None,
                "added_tokens": [added]}

    def test_unknown_pre_tokenizer_keeps_only_added_token_splits(self):
        rules = cache_module.analyze(FakeTokenizer(self.spec()))
        self.assertEqual(rules, (frozenset({"<|eot|>"}), False))
        cache = cache_module.PromptTokenCache(rules)
        self.assertFalse(cache._splits_at("a\nb", 2))
        self.assertTrue(cache._splits_at("a<|eot|>", 1))
        self.assertFalse(cache._splits_at("a<|eom|>", 1))

    def test_rejects_tokenizers_whose_pieces_can_interact(self):
        for change in ({"lstrip": True}, {"rstrip": True}, {"single_word": True}, {"normalized": True},
                       {"special": False}, {"content": "<eot>"}, {"content": "<|a<|b|>"}, {"content": "<|>"},
                       {"content": "<|a|>|>"}, {"content": "x<|a|>"}, {"content": "<|a\nb|>"}):
            with self.subTest(change=change):
                self.assertIsNone(cache_module.analyze(FakeTokenizer(self.spec(**change))))
        for key, value in (("normalizer", {"type": "NFC"}), ("model", {"type": "WordPiece"}),
                           ("model", {"type": "BPE", "dropout": 0.1}), ("added_tokens", [])):
            with self.subTest(key=key):
                self.assertIsNone(cache_module.analyze(FakeTokenizer(self.spec() | {key: value})))
        split = FakeTokenizer(self.spec())
        split.split_special_tokens = True
        self.assertIsNone(cache_module.analyze(split))


@unittest.skipUnless((MODEL_DIR / "tokenizer.json").is_file(), "Muse tokenizer is not installed")
class MuseTokenizerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            from transformers import AutoTokenizer
        except ImportError as error:
            raise unittest.SkipTest("transformers is not installed") from error

        cls.tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
        cls.rules = cache_module.analyze(cls.tokenizer)

    def setUp(self):
        self.spy = Spy(self.tokenizer)
        self.cache = cache_module.PromptTokenCache(self.rules)

    def check(self, text, **kwargs):
        kwargs = {"truncation": True, "max_length": 1_048_577, "add_special_tokens": False} | kwargs
        expected = self.tokenizer(text, **kwargs)["input_ids"]
        before = len(self.spy.chars)
        self.assertEqual(self.cache.encode(self.spy, text, kwargs), expected)
        return sum(self.spy.chars[before:])

    def render(self, messages, **kwargs):
        return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **kwargs)

    def test_pinned_tokenizer_enables_both_split_rules(self):
        self.assertEqual(len(self.rules.added), 2048)
        self.assertTrue(self.rules.after_line_feed)

    def test_question_changed_at_the_end_of_one_long_message(self):
        rng = random.Random(8)
        document = "\n\n".join("Record " + filler(rng, 400) for _ in range(40))
        first = self.render([{"role": "user", "content": document + "\n\nReply with the code for record A."}])
        second = self.render([{"role": "user", "content": document + "\n\nReply with the code for record B."}])
        self.check(first)
        self.assertLess(self.check(second), len(second) // 4)

    def test_every_candidate_position_splits_exactly(self):
        rng = random.Random(9)
        nasty = ["\n", "\r\n", "\n\n", " \n", "\n ", "\t\n", ".\n", ";\n\n", "/\n", "'s\n", "'\n", "1\n", "A", "b", "Zz",
                 "é", "日", " ", "  ", "'ll", "<|eot|>", "<|start|>", "<|", "|>", "<", "x<|nope|>", "\u00a0", "\u2028", "9"]
        self.addCleanup(setattr, cache_module, "PIECE_CHARS", cache_module.PIECE_CHARS)
        cache_module.PIECE_CHARS = 1
        for _ in range(60):
            text = "".join(rng.choice(nasty) for _ in range(6000))
            self.setUp()
            self.check(text)
            start = rng.randrange(len(text))
            self.check(text[:start] + rng.choice(nasty) + text[start + rng.randrange(3):])

    def test_growing_conversation_encodes_only_new_turns(self):
        rng = random.Random(1)
        messages = [{"role": "system", "content": filler(rng, 300)}]
        for turn in range(8):
            messages.append({"role": "user", "content": filler(rng, 2500)})
            prompt = self.render(messages)
            encoded = self.check(prompt)
            if turn:
                self.assertLess(encoded, len(prompt) // 2)
            self.assertEqual(self.check(prompt), 0)
            messages.append({"role": "assistant", "content": filler(rng, 400)})

    def test_edits_branches_and_tools(self):
        rng = random.Random(2)
        tools = [{"type": "function", "function": {"name": "lookup", "description": filler(rng, 40),
                                                   "parameters": {"type": "object", "properties": {}}}}]
        messages = [{"role": "user", "content": filler(rng, 3000)}, {"role": "assistant", "content": filler(rng, 500)},
                    {"role": "user", "content": filler(rng, 3000)}, {"role": "assistant", "content": filler(rng, 500)},
                    {"role": "user", "content": "first question"}]
        self.check(self.render(messages, tools=tools))
        for index in (4, 2, 0):
            edited = [dict(m) for m in messages]
            edited[index]["content"] = filler(rng, 5) + edited[index]["content"][7:]
            self.check(self.render(edited, tools=tools))
        self.check(self.render(messages[:3], tools=tools))
        self.check(self.render(messages))
        self.check(self.render(messages, tools=tools, reasoning_effort="low"))

    def test_special_first_and_length_limit(self):
        rng = random.Random(3)
        base = self.render([{"role": "user", "content": filler(rng, 4000)}])
        longer = base + filler(rng, 50) + "<|eot|><|start|>user<|message|>" + filler(rng, 500)
        for special in (False, True):
            self.setUp()
            self.check(base, add_special_tokens=special)
            self.check(longer, add_special_tokens=special)
            self.check(longer, add_special_tokens=special)
        count = len(self.tokenizer(longer, add_special_tokens=False)["input_ids"])
        for limit in (count - 1, count, count + 1):
            self.check(longer, max_length=limit)
            self.setUp()
            self.check(base)
            self.check(longer, max_length=limit)
        self.check(longer, truncation=False, max_length=None)

    def test_shared_text_ending_inside_a_special_token(self):
        rng = random.Random(7)
        head = self.render([{"role": "user", "content": filler(rng, 4000)}])
        tail = filler(rng, 200)
        for first, second in (("<|eot|>", "<|eom|>"), ("<|eom|>", "<|eot|>"), ("<|start|>", "<|start|><|eot|>")):
            self.setUp()
            self.check(head + first + tail)
            self.check(head + second + tail)

    def test_text_that_only_looks_like_a_special_token(self):
        rng = random.Random(4)
        head = "<|begin_of_text|><|start|>user<|message|>" + filler(rng, 3000).replace("<|", "< |")
        cases = [head + "<|eo", head + "<|eot|>", head + "<|eot|", head + "<|nope|>tail", head + "<", head + "<|",
                 head + "<|eot|><|eot|>", head + " \n\n ", head + " \n\n <|eot|>", head + "<|eot|>x<|nope|>y<|eot|>z"]
        for text in cases + cases[::-1] + [c + filler(rng, 30) for c in cases]:
            self.check(text)

    def test_random_edits_match_stock_tokenization(self):
        rng = random.Random(6)
        text = self.render([{"role": "user", "content": filler(rng, 1500)},
                            {"role": "assistant", "content": filler(rng, 300)},
                            {"role": "user", "content": filler(rng, 1500)}])
        saved = 0
        for _ in range(400):
            start = rng.randrange(len(text))
            patch = filler(rng, rng.randrange(4))
            candidate = (text[:start] + patch + text[start + rng.randrange(4):]) if rng.random() < 0.7 \
                else text + "<|eot|>" + filler(rng, 20)
            saved += len(candidate) - self.check(candidate)
            if rng.random() < 0.5:
                text = candidate
        self.assertGreater(saved, 0)


if __name__ == "__main__":
    unittest.main()
