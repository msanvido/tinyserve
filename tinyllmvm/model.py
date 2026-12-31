"""The model: a Llama-style transformer in two presets (MODEL_PRESETS).

  tiny  (default): 988,160 params at vocab 1055 (128d, 4 layers, ctx 256) -> weights/
  large          : 10,500,096 params at vocab 1055 (256d, 12 layers, ctx 1024) -> weights_10m/

    token embedding -> N x [ RMSNorm -> causal self-attention (RoPE) -> residual
                             RMSNorm -> SwiGLU MLP -> residual ] -> RMSNorm -> lm_head -> logits

Vocab 1055 = 1024 BPE text tokens + 31 VM action tokens (see isa.py). Parameter names match
HuggingFace LlamaForCausalLM. Forward pass only — inference lives in engine.py.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


MODEL_PRESETS = {
    "tiny": dict(d_model=128, n_layers=4, n_heads=4, d_ff=384, max_seq_len=256),
    "large": dict(d_model=256, n_layers=12, n_heads=8, d_ff=768, max_seq_len=1024),
    "fifty": dict(d_model=512, n_layers=16, n_heads=8, d_ff=1344, max_seq_len=1024),
}


@dataclass
class Config:
    vocab_size: int = 1024
    d_model: int = 128          # hidden size
    n_layers: int = 4
    n_heads: int = 4            # 4 heads x 32 dims each
    d_ff: int = 384             # SwiGLU hidden size (~3 * d_model)
    max_seq_len: int = 256      # context length (RoPE can extrapolate a bit, but don't)
    rope_theta: float = 10000.0
    norm_eps: float = 1e-6
    tie_embeddings: bool = True  # lm_head shares weights with the token embedding


class RMSNorm(nn.Module):
    """LayerNorm without mean subtraction or bias: x / rms(x) * weight."""

    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # compute in float32 for fp16/bf16 inputs; keep float64 as-is (gradient checks)
        xf = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
        rms = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (xf * rms).to(x.dtype) * self.weight


def build_rope_cache(seq_len: int, head_dim: int, theta: float, device=None):
    """Precompute cos/sin tables for rotary position embeddings.

    For each pair of dimensions (2i, 2i+1) the frequency is theta^(-2i/head_dim).
    Note: we store them in the *split-half* layout that HuggingFace Llama uses
    (cos = [cos_0..cos_{d/2-1}, cos_0..cos_{d/2-1}]): rotate_half() pairs
    dimension i with dimension i + d/2. Same math, different memory layout.
    """
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    pos = torch.arange(seq_len, device=device).float()
    freqs = torch.outer(pos, inv_freq)              # (T, head_dim/2)
    emb = torch.cat([freqs, freqs], dim=-1)         # (T, head_dim)
    return emb.cos(), emb.sin()


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: (B, H, T, D); cos/sin: (T, D) broadcast over batch and heads."""
    return x * cos + rotate_half(x) * sin


class Attention(nn.Module):
    """Multi-head causal self-attention."""

    def __init__(self, cfg: Config):
        super().__init__()
        assert cfg.d_model % cfg.n_heads == 0
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.q_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.o_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        H, D = self.n_heads, self.head_dim
        q = self.q_proj(x).view(B, T, H, D).transpose(1, 2)  # (B, H, T, D)
        k = self.k_proj(x).view(B, T, H, D).transpose(1, 2)
        v = self.v_proj(x).view(B, T, H, D).transpose(1, 2)
        q = apply_rope(q, cos[:T], sin[:T])
        k = apply_rope(k, cos[:T], sin[:T])
        if x.device.type == "cuda" and torch.is_autocast_enabled():
            dt = v.dtype
            out = F.scaled_dot_product_attention(q.to(dt), k.to(dt), v.to(dt), is_causal=True)
            out = out.transpose(1, 2).contiguous().view(B, T, C)
            return self.o_proj(out)
        # scaled dot-product attention with a causal mask
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(D)     # (B, H, T, T)
        mask = torch.ones(T, T, dtype=torch.bool, device=x.device).tril()
        scores = scores.masked_fill(~mask, float("-inf"))
        probs = F.softmax(scores, dim=-1)
        out = probs @ v                                       # (B, H, T, D)
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.o_proj(out)


class SwiGLU(nn.Module):
    """Llama's MLP: down_proj(silu(gate_proj(x)) * up_proj(x))."""

    def __init__(self, cfg: Config):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.up_proj = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.down_proj = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Block(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.self_attn = Attention(cfg)
        self.post_attention_layernorm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.mlp = SwiGLU(cfg)

    def forward(self, x, cos, sin):
        x = x + self.self_attn(self.input_layernorm(x), cos, sin)  # pre-norm + residual
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class TransformerModel(nn.Module):
    """The `model.` part of LlamaForCausalLM (embedding + blocks + final norm)."""

    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.layers = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)])
        self.norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        cos, sin = build_rope_cache(cfg.max_seq_len, cfg.d_model // cfg.n_heads, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        x = self.embed_tokens(ids)
        for layer in self.layers:
            x = layer(x, self.rope_cos, self.rope_sin)
        return self.norm(x)


class Transformer(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.model = TransformerModel(cfg)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight
        self.apply(self._init_weights)
        # scale residual output projections down by 1/sqrt(2*n_layers) (GPT-2 trick)
        for name, p in self.named_parameters():
            if name.endswith("o_proj.weight") or name.endswith("down_proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layers))

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        h = self.model(ids)
        return self.lm_head(h)
