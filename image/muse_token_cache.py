"""Encode long chat prompts in independent pieces and reuse unchanged ones.

Two kinds of position split a prompt into pieces whose token IDs concatenate
to the IDs of the whole text, whatever surrounds them:

* The start of an added token. The tokenizer extracts added tokens first and
  encodes the text between them separately.
* A letter that follows a line feed. No alternative of the pinned Muse
  pre-tokenizer pattern can match a line feed and then a letter, the pattern
  has no lookbehind, and each alternative stops at that letter after reading
  it. BPE then encodes every match on its own.

`analyze` checks the tokenizer properties each rule depends on. A new prompt
keeps the cached IDs up to the last such position inside the text it shares
with an earlier prompt, and the pieces after it are encoded as one batch.
"""

import bisect
import hashlib
import json
import re
import threading
from typing import Any, NamedTuple

import numpy as np

OPEN = "<|"
CLOSE = "|>"
MIN_CHARS = 8192
PIECE_CHARS = 16384
MAX_ENTRIES = 8
MAX_TOTAL_CHARS = 32 << 20
PRE_TOKENIZER_SHA256 = "d1420876e3d1d70585959d00f922d7499eacbddbd93fedfa90ba533532a90e2b"
_COMPARE_CHARS = 1 << 16
_CANDIDATE = re.compile(r"\n[A-Za-z]|<\|")
_LETTERS = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ")


class Rules(NamedTuple):
    added: frozenset[str]
    after_line_feed: bool


def analyze(tokenizer: Any) -> Rules | None:
    """Return the split rules that are exact for this tokenizer, if any."""
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if (
        backend is None
        or getattr(tokenizer, "split_special_tokens", False) is not False
        or getattr(backend, "encode_special_tokens", False)
    ):
        return None
    try:
        spec = json.loads(backend.to_str())
    except Exception:  # noqa: BLE001 - custom Python components can raise anything.
        return None
    model = spec.get("model") or {}
    if spec.get("normalizer") is not None or model.get("type") != "BPE" or model.get("dropout"):
        return None
    added = set()
    for token in spec.get("added_tokens") or []:
        text = token["content"]
        if (
            not token["special"]
            or token["lstrip"]
            or token["rstrip"]
            or token["single_word"]
            or token["normalized"]
            or len(text) < 5
            or not text.startswith(OPEN)
            or not text.endswith(CLOSE)
            or text.count("<") != 1
            or text.count(CLOSE) != 1
            or "\n" in text
        ):
            return None
        added.add(text)
    if not added:
        return None
    pre = json.dumps(spec.get("pre_tokenizer"), sort_keys=True).encode()
    return Rules(frozenset(added), hashlib.sha256(pre).hexdigest() == PRE_TOKENIZER_SHA256)


def common_prefix(a: str, b: str) -> int:
    limit = min(len(a), len(b))
    pos = 0
    while pos < limit and a[pos : pos + _COMPARE_CHARS] == b[pos : pos + _COMPARE_CHARS]:
        pos += _COMPARE_CHARS
    if pos >= limit:
        return limit
    low, high = pos, min(pos + _COMPARE_CHARS, limit)
    while low < high:
        mid = (low + high + 1) // 2
        if a[low:mid] == b[low:mid]:
            low = mid
        else:
            high = mid - 1
    return low


class _Entry(NamedTuple):
    text: str
    ids: np.ndarray
    piece_chars: list[int]
    piece_tokens: list[int]


class PromptTokenCache:
    def __init__(self, rules: Rules):
        self._rules = rules
        self._entries: list[_Entry] = []
        self._lock = threading.Lock()

    def encode(self, tokenizer: Any, text: str, kwargs: dict[str, Any]) -> list[int]:
        limit = kwargs.get("max_length") if kwargs.get("truncation") else None
        if not kwargs.get("add_special_tokens") and len(text) >= MIN_CHARS:
            ids = self._encode(tokenizer, text)
            if limit is None or len(ids) < limit:
                return ids.tolist()
        return tokenizer(text, **kwargs)["input_ids"]

    def _encode(self, tokenizer: Any, text: str) -> np.ndarray:
        entry, piece = self._lookup(text)
        if entry is not None and piece == len(entry.piece_chars):
            return entry.ids
        cut, kept = (entry.piece_chars[piece], entry.piece_tokens[piece]) if entry else (0, 0)
        starts = self._piece_starts(text, cut)
        pieces = [text[a:b] for a, b in zip(starts, starts[1:] + [len(text)])]
        encoded = tokenizer(pieces, add_special_tokens=False, truncation=False)["input_ids"]
        counts = [kept]
        for part in encoded[:-1]:
            counts.append(counts[-1] + len(part))
        parts = [np.asarray(part, dtype=np.int32) for part in encoded]
        if entry is not None:
            parts.insert(0, entry.ids[:kept])
            starts = entry.piece_chars[:piece] + starts
            counts = entry.piece_tokens[:piece] + counts
        ids = np.concatenate(parts)
        self._store(_Entry(text, ids, starts, counts))
        return ids

    def _lookup(self, text: str) -> tuple[_Entry | None, int]:
        """Pick the entry and the piece index from which `text` must be encoded."""
        with self._lock:
            entries = self._entries[::-1]
        best, shared = None, 0
        for entry in entries:
            if entry.text[:64] == text[:64]:
                length = common_prefix(entry.text, text)
                if length > shared:
                    best, shared = entry, length
        if best is None:
            return None, 0
        if shared == len(text) == len(best.text):
            self._store(best)
            return best, len(best.piece_chars)
        piece = bisect.bisect_right(best.piece_chars, shared - 1) - 1
        while piece > 0 and not self._splits_at(text, best.piece_chars[piece]):
            piece -= 1
        return (best, piece) if piece > 0 else (None, 0)

    def _splits_at(self, text: str, pos: int) -> bool:
        if not 0 < pos < len(text):
            return False
        if self._rules.after_line_feed and text[pos - 1] == "\n" and text[pos] in _LETTERS:
            return True
        if text.startswith(OPEN, pos):
            close = text.find(CLOSE, pos + len(OPEN))
            return close != -1 and text[pos : close + len(CLOSE)] in self._rules.added
        return False

    def _piece_starts(self, text: str, start: int) -> list[int]:
        starts = [start]
        search = start + PIECE_CHARS
        while search < len(text):
            match = _CANDIDATE.search(text, search)
            if match is None:
                break
            pos = match.start() + (text[match.start()] == "\n")
            if self._splits_at(text, pos):
                starts.append(pos)
                search = pos + PIECE_CHARS
            else:
                search = match.start() + 1
        # The next turn usually extends this prompt, so also split at its last added token.
        last = text.rfind(OPEN)
        for _ in range(8):
            if last <= starts[-1]:
                break
            if self._splits_at(text, last):
                starts.append(last)
                break
            last = text.rfind(OPEN, 0, last + 1)
        return starts

    def _store(self, entry: _Entry) -> None:
        with self._lock:
            self._entries = [e for e in self._entries if e.text != entry.text]
            self._entries.append(entry)
            total = sum(len(e.text) for e in self._entries)
            while len(self._entries) > MAX_ENTRIES or (total > MAX_TOTAL_CHARS and len(self._entries) > 1):
                total -= len(self._entries.pop(0).text)
