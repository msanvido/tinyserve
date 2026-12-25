"""Two tiny token-picking policies. A controller only has to implement next_token(logits, new).

Swap in anything (goal-aware, lookahead, MPC, ...) — the engine does not care.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


class GreedyController:
    def bind(self, engine, seed: int = 0):
        self.engine = engine

    def next_token(self, logits: torch.Tensor, new: list[int]) -> int:
        return int(logits.argmax())


class SamplingController:
    def __init__(self, temp: float = 0.8, top_k: int = 50):
        self.temp, self.top_k = temp, top_k

    def bind(self, engine, seed: int = 0):
        self.engine = engine
        self.g = torch.Generator().manual_seed(seed)

    def next_token(self, logits: torch.Tensor, new: list[int]) -> int:
        l = logits / self.temp
        v, idx = torch.topk(l, self.top_k)
        probs = F.softmax(v, dim=-1)
        j = int(torch.multinomial(probs, 1, generator=self.g)[0])
        return int(idx[j])
