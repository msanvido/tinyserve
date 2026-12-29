"""Token-picking policies. A controller implements bind(engine, seed) and next_token(logits, new, mask) -> int.

The engine passes an optional boolean mask of structurally valid ISA tokens; any controller can
use it or ignore it (or read `engine.interp` for execution-aware guards).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def _apply_mask(logits: torch.Tensor, mask):
    if mask is None:
        return logits
    return logits.masked_fill(~mask.to(logits.device), float("-inf"))


class GreedyController:
    """Argmax over the (optionally masked) logits."""

    def bind(self, engine, seed: int = 0):
        self.engine = engine

    def next_token(self, logits: torch.Tensor, new: list[int], mask=None) -> int:
        return int(_apply_mask(logits, mask).argmax())


class SamplingController:
    """Temperature + top-k + optional top-p + repetition penalty."""

    def __init__(self, temp: float = 0.8, top_k: int = 50, top_p: float | None = None,
                 repetition_penalty: float = 1.0):
        self.temp, self.top_k, self.top_p, self.repetition_penalty = temp, top_k, top_p, repetition_penalty

    def bind(self, engine, seed: int = 0):
        self.engine = engine
        self.g = torch.Generator().manual_seed(seed)

    def next_token(self, logits: torch.Tensor, new: list[int], mask=None) -> int:
        lg = logits.clone()
        if self.repetition_penalty != 1.0 and new:
            for tid in set(int(t) for t in new):
                lg[tid] = lg[tid] / self.repetition_penalty if lg[tid] > 0 else lg[tid] * self.repetition_penalty
        lg = _apply_mask(lg, mask) / self.temp
        v, idx = torch.topk(lg, min(self.top_k, lg.numel()))
        probs = F.softmax(v, dim=-1)
        if self.top_p is not None and self.top_p < 1.0:
            cum = probs.cumsum(0)
            keep = (cum - probs) < self.top_p          # always keep the first token
            keep[0] = True
            probs = probs * keep
            probs = probs / probs.sum()
        j = int(torch.multinomial(probs, 1, generator=self.g)[0])
        return int(idx[j])
