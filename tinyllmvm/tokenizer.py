"""Minimal byte-level BPE tokenizer (inference only): load, encode, decode."""
from __future__ import annotations

import json
import re

_PAT = re.compile(r"""'(?:s|t|re|ve|m|ll|d)| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+""")


class BPETokenizer:
    def __init__(self, merges, vocab_size):
        self.merges = [tuple(m) for m in merges]
        self.vocab_size = vocab_size
        self.special_id = vocab_size - 1            # <|endoftext|> = 1023
        self.rank = {p: i for i, p in enumerate(self.merges)}
        self._bytes = [bytes([i]) for i in range(256)]
        for a, b in self.merges:
            self._bytes.append(self._bytes[a] + self._bytes[b])
        self._bytes.append(b"")                     # special token decodes to ""
        self._cache = {}

    @classmethod
    def load(cls, path: str) -> "BPETokenizer":
        with open(path) as f:
            d = json.load(f)
        return cls(d["merges"], d["vocab_size"])

    def _encode_chunk(self, ids):
        ids = tuple(ids)
        while len(ids) >= 2:
            best_i, best_r = -1, None
            for i in range(len(ids) - 1):
                r = self.rank.get((ids[i], ids[i + 1]))
                if r is not None and (best_r is None or r < best_r):
                    best_i, best_r = i, r
            if best_i < 0:
                break
            ids = ids[:best_i] + (256 + best_r,) + ids[best_i + 2:]
        return list(ids)

    def encode(self, text: str) -> list[int]:
        out: list[int] = []
        for chunk in _PAT.findall(text):
            hit = self._cache.get(chunk)
            if hit is None:
                hit = self._encode_chunk(tuple(chunk.encode("utf-8")))
                self._cache[chunk] = hit
            out.extend(hit)
        return out

    def decode(self, ids) -> str:
        return b"".join(self._bytes[i] for i in ids if 0 <= i < len(self._bytes)).decode("utf-8", "replace")
