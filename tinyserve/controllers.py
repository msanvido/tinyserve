"""Token-picking policies. A controller implements next_token(logits, new, mask) -> token id.

The engine also accepts an optional boolean mask (valid tokens for the ISA interpreter); any
controller can use it or ignore it. Plug in anything: greedy, sampling, goal-aware, MPC, ...
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .isa import ACTION_ID


def _apply_mask(logits: torch.Tensor, mask):
    if mask is None:
        return logits
    return logits.masked_fill(~mask.to(logits.device), float("-inf"))


class GreedyController:
    """argmax over the (optionally masked) logits."""

    def bind(self, engine, seed: int = 0):
        self.engine = engine

    def next_token(self, logits: torch.Tensor, new: list[int], mask=None) -> int:
        return int(_apply_mask(logits, mask).argmax())


class SamplingController:
    """temperature + top-k + optional top-p + repetition penalty."""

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


class MustPrintGuard:
    """Goal-aware guard wrapping any controller: it may not emit <end> until the interpreter has
    printed at least one value (the goal is enforced by masking). Reads engine.interp (the live
    interpreter of the current stream) — an example of the controller using engine state."""

    def __init__(self, inner=None):
        self.inner = inner or GreedyController()

    def bind(self, engine, seed: int = 0):
        self.engine = engine
        self.inner.bind(engine, seed)

    def next_token(self, logits: torch.Tensor, new: list[int], mask=None) -> int:
        interp = self.engine.interp
        if interp is not None and not interp.out and not interp.frames:   # goal not reached, and <end> would terminate
            logits = logits.clone()
            logits[ACTION_ID["<end>"]] = float("-inf")     # (inside an <if>, <end> closes the block — allowed)
        return self.inner.next_token(logits, new, mask)


class GoalGreedyController:
    """H=1 goal-aware controller (the MPC hook): if the next needed goal token is in the top-M of
    the (masked) distribution, take it; otherwise take argmax. Goal = a token sequence."""

    def __init__(self, goal, M: int = 6):
        self.goal = list(goal)
        self.M = M

    def bind(self, engine, seed: int = 0):
        self.engine = engine

    @staticmethod
    def _progress(new: list[int], goal: list[int]) -> int:
        k = min(len(goal), len(new))
        while k > 0 and list(new[-k:]) != list(goal[:k]):
            k -= 1
        return k

    def next_token(self, logits: torch.Tensor, new: list[int], mask=None) -> int:
        lg = _apply_mask(logits, mask)
        k = self._progress(new, self.goal)
        if k < len(self.goal):
            top = torch.topk(lg, self.M).indices.tolist()
            if int(self.goal[k]) in top:
                return int(self.goal[k])
        return int(lg.argmax())
