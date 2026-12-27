"""Byte-level BPE trainer (from scratch) - produces the vocab-1024 tokenizer tiny-serve's base model uses.

    python pretrain/bpe_train.py <corpus.txt> <tokenizer.json> [vocab_size=1024]

Same algorithm as the original tiny-llm tokenizer:
  * regex pre-tokenisation into word-ish chunks (merges never cross chunk boundaries)
  * start from the 256 byte values; greedily merge the most frequent adjacent pair
    (ties -> smallest ids) vocab_size - 256 - 1 = 767 times
  * the last id (1023) is the <|endoftext|> special token
Deterministic: the same corpus gives the same merges.
"""
from __future__ import annotations

import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tinyserve.tokenizer import _PAT


def _merge_word(word, pair, new_id):
    out, i, n = [], 0, len(word)
    while i < n:
        if i < n - 1 and word[i] == pair[0] and word[i + 1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(word[i])
            i += 1
    return tuple(out)


def train_bpe(text: str, vocab_size: int = 1024, verbose: bool = False):
    """returns the list of (a, b) merge pairs"""
    num_merges = vocab_size - 256 - 1
    chunks = _PAT.findall(text)
    assert "".join(chunks) == text, "regex pre-tokenizer dropped characters"
    words = {tuple(c.encode("utf-8")): f for c, f in Counter(chunks).items()}
    pair_counts = Counter()
    for w, f in words.items():
        for p in zip(w, w[1:]):
            pair_counts[p] += f
    merges = []
    for i in range(num_merges):
        if not pair_counts:
            break
        best, cnt = max(pair_counts.items(), key=lambda kv: (kv[1], -kv[0][0], -kv[0][1]))
        if cnt < 2:
            break
        new_id = 256 + i
        merges.append(best)
        touched = [w for w in words if best[0] in w and
                   any(w[j] == best[0] and j + 1 < len(w) and w[j + 1] == best[1] for j in range(len(w) - 1))]
        for w in touched:
            f = words.pop(w)
            for p in zip(w, w[1:]):
                pair_counts[p] -= f
            nw = _merge_word(w, best, new_id)
            words[nw] = f
            for p in zip(nw, nw[1:]):
                pair_counts[p] += f
        pair_counts = Counter({p: c for p, c in pair_counts.items() if c > 0})
        if verbose and (i + 1) % 100 == 0:
            print(f"  merge {i + 1}/{num_merges}: {best} -> {new_id} (freq {cnt})")
    return merges


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)
    with open(sys.argv[1], encoding="utf-8") as f:
        text = f.read()
    vocab = int(sys.argv[3]) if len(sys.argv) > 3 else 1024
    merges = train_bpe(text, vocab, verbose=True)
    with open(sys.argv[2], "w") as f:
        json.dump({"vocab_size": 256 + len(merges) + 1, "merges": [list(m) for m in merges]}, f)
    print(f"wrote {sys.argv[2]}: {len(merges)} merges, vocab {256 + len(merges) + 1}")
