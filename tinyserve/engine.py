"""tinyserve.engine — a ~200-line inference engine whose tokens can be commands.

    prefill(prompt) -> KV cache (O(T) decode per token after that)
    loop: controller picks the next token -> if it is an ACTION token (id >= 1024) the
          Interpreter executes it IMMEDIATELY (<call:*> runs the tool, <print> records the
          observation, <end> stops the program) -> decode next token through the cache.

Deliberately small: batch = 1, one contiguous KV cache, plain PyTorch, no kernels.
The point is that actionable tokens are first-class citizens of the decode loop.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .isa import BASE, ID_ACTION, Interpreter
from .model import Config, Transformer, apply_rope
from .tokenizer import BPETokenizer


class KVCache:
    __slots__ = ("k", "v", "pos")

    def __init__(self, k, v, pos):
        self.k, self.v, self.pos = k, v, pos


@dataclass
class GenResult:
    text: str                 # decoded stream; action tokens shown as <names>
    new_ids: list[int]
    output: list[int]         # values printed by <print>
    trace: list[str]          # tool calls and prints, in order
    success: bool             # program terminated with <end> and no interpreter error
    error: str | None
    cost: int                 # forward positions processed (batch * seq_len)
    calls: int                # forward calls


class TinyEngine:
    def __init__(self, weights_dir: str = "weights", device: str = "cpu"):
        ck = torch.load(f"{weights_dir}/fc.pt", map_location=device, weights_only=False)
        self.cfg = Config(**{k: v for k, v in ck["config"].items() if k in Config.__dataclass_fields__})
        self.model = Transformer(self.cfg).to(device)
        self.model.load_state_dict(ck["model"])
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.tok = BPETokenizer.load(f"{weights_dir}/tokenizer.json")
        self.device = device
        self.H = self.cfg.n_heads
        self.D = self.cfg.d_model // self.H
        self.cost = 0
        self.calls = 0

    # ------------------------------------------------------------------ pieces / text
    def piece(self, tid: int) -> str:
        tid = int(tid)
        return ID_ACTION[tid] if tid >= BASE else self.tok.decode([tid])

    def decode(self, ids) -> str:
        return "".join(self.piece(int(i)) for i in ids)

    # ------------------------------------------------------------------ KV-cached prefill / decode
    @torch.no_grad()
    def _prefill(self, ids: list[int]):
        m = self.model.model
        H, D, C = self.H, self.D, self.cfg.d_model
        L = len(ids)
        x = m.embed_tokens(torch.tensor([ids], dtype=torch.long))
        cos, sin = m.rope_cos[:L], m.rope_sin[:L]
        mask = torch.ones(L, L, dtype=torch.bool).tril()
        ks, vs = [], []
        for layer in m.layers:
            xn = layer.input_layernorm(x)
            a = layer.self_attn
            q = apply_rope(a.q_proj(xn).view(1, L, H, D).transpose(1, 2), cos, sin)
            k = apply_rope(a.k_proj(xn).view(1, L, H, D).transpose(1, 2), cos, sin)
            v = a.v_proj(xn).view(1, L, H, D).transpose(1, 2)
            ks.append(k)
            vs.append(v)
            probs = F.softmax(((q @ k.transpose(-2, -1)) / math.sqrt(D)).masked_fill(~mask, float("-inf")), dim=-1)
            x = x + a.o_proj((probs @ v).transpose(1, 2).contiguous().view(1, L, C))
            x = x + layer.mlp(layer.post_attention_layernorm(x))
        logits = self.model.lm_head(m.norm(x))[0, -1]
        self.cost += L
        self.calls += 1
        return logits, KVCache(ks, vs, L)

    @torch.no_grad()
    def _decode_one(self, token_id: int, cache: KVCache):
        pos = cache.pos
        m = self.model.model
        H, D, C = self.H, self.D, self.cfg.d_model
        x = m.embed_tokens(torch.tensor([[token_id]], dtype=torch.long))       # (1,1,C)
        cos, sin = m.rope_cos[pos:pos + 1], m.rope_sin[pos:pos + 1]
        for li, layer in enumerate(m.layers):
            xn = layer.input_layernorm(x)
            a = layer.self_attn
            q = apply_rope(a.q_proj(xn).view(1, 1, H, D).transpose(1, 2), cos, sin)      # (1,H,1,D)
            kn = apply_rope(a.k_proj(xn).view(1, 1, H, D).transpose(1, 2), cos, sin)
            vn = a.v_proj(xn).view(1, 1, H, D).transpose(1, 2)
            K = torch.cat([cache.k[li], kn], dim=2)                                      # (1,H,pos+1,D)
            V = torch.cat([cache.v[li], vn], dim=2)
            cache.k[li], cache.v[li] = K, V
            probs = F.softmax((q @ K.transpose(-2, -1)) / math.sqrt(D), dim=-1)           # (1,H,1,pos+1)
            x = x + a.o_proj((probs @ V).transpose(1, 2).contiguous().view(1, 1, C))
            x = x + layer.mlp(layer.post_attention_layernorm(x))
        cache.pos = pos + 1
        logits = self.model.lm_head(m.norm(x))[0, -1]
        self.cost += 1
        self.calls += 1
        return logits

    # ------------------------------------------------------------------ the decode loop
    def generate(self, prompt: str, controller=None, max_new: int = 64, seed: int = 0, on_token=None,
                 stop_on_end: bool = True) -> GenResult:
        """prompt -> (probably) a program in action tokens, executed as it is generated.

        on_token(tid, piece, interp, logits) is called after each committed token (for demos).
        """
        from .controllers import GreedyController
        controller = controller or GreedyController()
        ids = self.tok.encode(prompt) if isinstance(prompt, str) else list(prompt)
        if len(ids) + max_new > self.cfg.max_seq_len:
            max_new = self.cfg.max_seq_len - len(ids)
        self.cost, self.calls = 0, 0
        logits, cache = self._prefill(ids)
        interp = Interpreter(self.tok)
        controller.bind(self, seed)
        new: list[int] = []
        while len(new) < max_new:
            t = int(controller.next_token(logits, new))
            new.append(t)
            # the point of the whole thing: an action token is interpreted THE MOMENT it is generated
            stop = interp.feed(t)
            if on_token is not None:
                on_token(t, self.piece(t), interp)
            if stop_on_end and (stop or t == self.tok.special_id):   # <end>, error, or <|endoftext|>
                break
            logits = self._decode_one(t, cache)
        res = interp.result()
        return GenResult(text=self.decode(new), new_ids=new, output=res["out"], trace=res["trace"],
                         success=bool(res["terminated"] and res["error"] is None), error=res["error"],
                         cost=self.cost, calls=self.calls)
