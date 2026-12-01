"""
Two tokenizers:

* CharTokenizer  - one token per character (simplest possible, vocab ~ 65-100)
* BPETokenizer   - byte-level Byte-Pair Encoding as on the slide "Tokenisation:
                   Byte-Pair Encoding" (GPT-2 style, vocab chosen by the user)
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

# GPT-2 style pre-tokenisation: split into words / numbers / punctuation / spaces,
# merges never cross these boundaries ("dog." and "dog!" share the token "dog").
_PRETOKEN = re.compile(
    r"""'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-zÀ-ÖØ-öø-ÿ]+| ?\d+| ?[^\sA-Za-zÀ-ÖØ-öø-ÿ\d]+|\s+(?!\S)|\s+"""
)


class CharTokenizer:
    kind = "char"

    def __init__(self, chars: list[str]):
        self.chars = chars
        self.stoi = {c: i for i, c in enumerate(chars)}

    @classmethod
    def train(cls, text: str) -> "CharTokenizer":
        return cls(sorted(set(text)))

    @property
    def vocab_size(self) -> int:
        return len(self.chars)

    def encode(self, text: str) -> list[int]:
        return [self.stoi[c] for c in text if c in self.stoi]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.chars[i] for i in ids)

    def token_str(self, i: int) -> str:
        return self.chars[i]

    def to_dict(self) -> dict:
        return {"kind": self.kind, "chars": self.chars}


class BPETokenizer:
    kind = "bpe"

    def __init__(self, merges: list[tuple[int, int]]):
        self.merges = [tuple(m) for m in merges]
        self.ranks = {pair: i for i, pair in enumerate(self.merges)}
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        for i, (a, b) in enumerate(self.merges):
            self.vocab[256 + i] = self.vocab[a] + self.vocab[b]
        self._cache: dict[str, list[int]] = {}

    @staticmethod
    def _merge(seq: tuple[int, ...], pair: tuple[int, int], new_id: int) -> tuple[int, ...]:
        out, i = [], 0
        while i < len(seq):
            if i < len(seq) - 1 and seq[i] == pair[0] and seq[i + 1] == pair[1]:
                out.append(new_id)
                i += 2
            else:
                out.append(seq[i])
                i += 1
        return tuple(out)

    @classmethod
    def train(cls, text: str, vocab_size: int = 512, verbose: bool = True) -> "BPETokenizer":
        assert vocab_size >= 256
        # count each distinct pre-token once (much faster than working on the raw text)
        words = Counter(tuple(w.encode("utf-8")) for w in _PRETOKEN.findall(text))
        merges: list[tuple[int, int]] = []
        for k in range(vocab_size - 256):
            pairs: Counter = Counter()
            for w, c in words.items():
                for a, b in zip(w, w[1:]):
                    pairs[(a, b)] += c
            if not pairs:
                break
            best = max(pairs, key=pairs.get)  # most frequent adjacent pair
            new_id = 256 + k
            merges.append(best)
            words = Counter({cls._merge(w, best, new_id): c for w, c in words.items()})
            if verbose and (k % 50 == 0 or k == vocab_size - 257):
                tok = cls(merges).vocab[new_id]
                print(f"  merge {k + 1:4d}: {best} -> {new_id}  {tok!r}  (count {pairs[best]})")
        return cls(merges)

    @property
    def vocab_size(self) -> int:
        return 256 + len(self.merges)

    def _encode_chunk(self, chunk: str) -> list[int]:
        if chunk in self._cache:
            return self._cache[chunk]
        seq = tuple(chunk.encode("utf-8"))
        while len(seq) > 1:
            # apply the merge that was learned first (lowest rank)
            pair = min(zip(seq, seq[1:]), key=lambda p: self.ranks.get(p, float("inf")))
            if pair not in self.ranks:
                break
            seq = self._merge(seq, pair, 256 + self.ranks[pair])
        self._cache[chunk] = list(seq)
        return self._cache[chunk]

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        for chunk in _PRETOKEN.findall(text):
            ids.extend(self._encode_chunk(chunk))
        return ids

    def decode(self, ids: list[int]) -> str:
        return b"".join(self.vocab[i] for i in ids).decode("utf-8", errors="replace")

    def token_str(self, i: int) -> str:
        return self.vocab[i].decode("utf-8", errors="replace")

    def to_dict(self) -> dict:
        return {"kind": self.kind, "merges": self.merges}


def tokenizer_from_dict(d: dict):
    if d["kind"] == "char":
        return CharTokenizer(d["chars"])
    if d["kind"] == "bpe":
        return BPETokenizer(d["merges"])
    raise ValueError(f"unknown tokenizer kind {d['kind']}")


def save_tokenizer(tok, path: str | Path) -> None:
    Path(path).write_text(json.dumps(tok.to_dict(), ensure_ascii=False))


def load_tokenizer(path: str | Path):
    return tokenizer_from_dict(json.loads(Path(path).read_text()))
