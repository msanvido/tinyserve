"""tinyllmvm.engine — a compact inference engine whose tokens can execute inline.

    prefill(prompt) -> KVCache (pre-allocated, O(T) decode per token)
    loop:
      1. controller picks the next token (optionally masked by static ISA grammar)
      2. Interpreter.feed(t) executes action tokens immediately:
           - <exec> switches from text mode into constrained ISA execution mode
           - arithmetic / locals / tools run on the scratchpad
           - <print> (or a runtime fault like div0/ovf) queues an observation ("=v;" or "=ERR:div0;")
           - top-level <end> closes the <exec> block back to text mode
      3. any queued observation tokens are fed into the KV cache (strictly bounded by max_seq_len)
         so the model's next tokens condition directly on what was just computed.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

from .isa import BASE, ID_ACTION, Interpreter
from .model import Config, Transformer, apply_rope
from .tokenizer import BPETokenizer


class KVCache:
    """Pre-allocated contiguous KV cache (zero per-token reallocations)."""
    __slots__ = ("k", "v", "pos", "max_len")

    def __init__(self, n_layers: int, n_heads: int, max_len: int, head_dim: int, device, dtype):
        self.k = [torch.empty(1, n_heads, max_len, head_dim, device=device, dtype=dtype) for _ in range(n_layers)]
        self.v = [torch.empty(1, n_heads, max_len, head_dim, device=device, dtype=dtype) for _ in range(n_layers)]
        self.pos = 0
        self.max_len = max_len


@dataclass
class GenResult:
    text: str                      # decoded model-emitted tokens (action tokens as <names>)
    full_text: str                 # full transcript including injected "=v;" / "=ERR:...;" observations
    new_ids: list[int]             # model-emitted token IDs
    full_ids: list[int]            # interleaved model + observation token IDs
    output: list[int]              # values printed by <print>
    trace: list[str]               # tool calls, prints, and faults in order
    observations: list[str] = field(default_factory=list)   # injected observation strings
    faults: list[str] = field(default_factory=list)         # runtime faults (e.g. ["div0"])
    blocks: int = 0                # number of <exec> blocks executed
    success: bool = False          # ended cleanly with no structural error or unclosed <exec>
    error: str | None = None
    truncated: bool = False        # True if max_seq_len was reached
    cost: int = 0                  # forward positions processed (batch * seq_len)
    calls: int = 0                 # forward calls
    elapsed_ms: float = 0.0        # wall-clock inference time in milliseconds
    context_text: str = ""         # final active context after ephemeral <exec> compaction
    context_pos: int = 0           # final KV-cache length after compaction
    compacted_tokens: int = 0      # total ISA tokens evicted from context on <end>


class TinyEngine:
    def __init__(self, weights_dir: str = "weights", device: str = "cpu", tools: dict | None = None):
        ck = torch.load(f"{weights_dir}/fc.pt", map_location=device, weights_only=False)
        self.cfg = Config(**{k: v for k, v in ck["config"].items() if k in Config.__dataclass_fields__})
        self.model = Transformer(self.cfg).to(device)
        self.model.load_state_dict(ck["model"])
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.tok = BPETokenizer.load(f"{weights_dir}/tokenizer.json")
        self.device = torch.device(device)
        self.tools = tools            # optional: override/add tools, e.g. {"probe": make_probe_oracle(17)}
        self.compact_exec = bool(ck.get("compact_exec", False))
        self.interp = None            # live Interpreter of the current stream() call
        self.H = self.cfg.n_heads
        self.D = self.cfg.d_model // self.H
        self.cost = 0
        self.calls = 0

    # ------------------------------------------------------------------ pieces / text
    def piece(self, tid: int) -> str:
        tid = int(tid)
        cache = getattr(self, "_piece_cache", None)
        if cache is None:
            cache = self._piece_cache = {}
        if tid not in cache:
            cache[tid] = ID_ACTION[tid] if tid >= BASE else self.tok.decode([tid])
        return cache[tid]

    def _cached_gpu_mask(self, interp: Interpreter):
        """Return (nonempty, mask_gpu_tensor) for current interp grammar state.

        Caches GPU boolean masks keyed by the static valid_ids tuple to avoid
        allocating a CPU tensor + pageable H2D transfer on every generated token.
        """
        ids = interp.valid_ids()
        if not ids:
            return False, None
        cache = getattr(self, "_gpu_mask_cache", None)
        if cache is None:
            cache = self._gpu_mask_cache = {}
        key = tuple(ids)
        m = cache.get(key)
        if m is None:
            m = torch.zeros(self.cfg.vocab_size, dtype=torch.bool, device=self.device)
            m[torch.tensor(ids, dtype=torch.long, device=self.device)] = True
            if len(cache) >= 4096:
                cache.clear()
            cache[key] = m
        return True, m

    def _encode_cached(self, s: str):
        if len(s) <= 32:
            cache = getattr(self, "_enc_cache", None)
            if cache is None:
                cache = self._enc_cache = {}
            r = cache.get(s)
            if r is None:
                r = self.tok.encode(s)
                if len(cache) >= 4096:
                    cache.clear()
                cache[s] = r
            return r
        return self.tok.encode(s)

    def decode(self, ids) -> str:
        return "".join(self.piece(int(i)) for i in ids)

    # ------------------------------------------------------------------ KV-cached prefill / decode
    @torch.no_grad()
    def _prefill(self, ids: list[int]):
        m = self.model.model
        H, D, C = self.H, self.D, self.cfg.d_model
        L = len(ids)
        if L == 0 or L > self.cfg.max_seq_len:
            raise ValueError(f"prompt length {L} must be in 1..{self.cfg.max_seq_len}")
        idx = torch.tensor([ids], dtype=torch.long, device=self.device)
        x = m.embed_tokens(idx)
        cos, sin = m.rope_cos[:L], m.rope_sin[:L]
        cache = KVCache(self.cfg.n_layers, H, self.cfg.max_seq_len, D, self.device, x.dtype)
        for li, layer in enumerate(m.layers):
            xn = layer.input_layernorm(x)
            a = layer.self_attn
            q = apply_rope(a.q_proj(xn).view(1, L, H, D).transpose(1, 2), cos, sin)
            k = apply_rope(a.k_proj(xn).view(1, L, H, D).transpose(1, 2), cos, sin)
            v = a.v_proj(xn).view(1, L, H, D).transpose(1, 2)
            cache.k[li][:, :, :L] = k
            cache.v[li][:, :, :L] = v
            ao = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            x = x + a.o_proj(ao.transpose(1, 2).contiguous().view(1, L, C))
            x = x + layer.mlp(layer.post_attention_layernorm(x))
        cache.pos = L
        logits = self.model.lm_head(m.norm(x))[0, -1]
        self.cost += L
        self.calls += 1
        return logits, cache

    @torch.no_grad()
    def _decode_one(self, token_id: int, cache: KVCache):
        pos = cache.pos
        if pos >= cache.max_len:
            raise ValueError(f"KV cache full ({pos}/{cache.max_len})")
        m = self.model.model
        H, D, C = self.H, self.D, self.cfg.d_model
        buf = getattr(self, "_tok_buf", None)
        if buf is None or buf.device != self.device:
            buf = self._tok_buf = torch.empty((1, 1), dtype=torch.long, device=self.device)
        buf.fill_(int(token_id))
        x = m.embed_tokens(buf)                                                   # (1, 1, C)
        cos, sin = m.rope_cos[pos:pos + 1], m.rope_sin[pos:pos + 1]
        for li, layer in enumerate(m.layers):
            xn = layer.input_layernorm(x)
            a = layer.self_attn
            q = apply_rope(a.q_proj(xn).view(1, 1, H, D).transpose(1, 2), cos, sin)
            kn = apply_rope(a.k_proj(xn).view(1, 1, H, D).transpose(1, 2), cos, sin)
            vn = a.v_proj(xn).view(1, 1, H, D).transpose(1, 2)
            cache.k[li][:, :, pos:pos + 1] = kn
            cache.v[li][:, :, pos:pos + 1] = vn
            K = cache.k[li][:, :, :pos + 1]                                       # (1, H, pos+1, D)
            V = cache.v[li][:, :, :pos + 1]
            ao = F.scaled_dot_product_attention(q, K, V, is_causal=False)
            x = x + a.o_proj(ao.transpose(1, 2).contiguous().view(1, 1, C))
            x = x + layer.mlp(layer.post_attention_layernorm(x))
        cache.pos = pos + 1
        logits = self.model.lm_head(m.norm(x))[0, -1]
        self.cost += 1
        self.calls += 1
        return logits

    # ------------------------------------------------------------------ streaming decode loop
    def _top5(self, logits: torch.Tensor, mask, temp: float = 1.0) -> list[dict]:
        lg = logits if mask is None else logits.masked_fill(~mask.to(logits.device), float("-inf"))
        if temp > 0 and temp != 1.0:
            lg = lg / temp
        probs = F.softmax(lg, dim=-1)
        k = min(5, int(mask.sum().item()) if mask is not None else logits.numel())
        if k <= 0:
            return []
        vals, idxs = torch.topk(probs, k)
        out = []
        for p, tid in zip(vals.tolist(), idxs.tolist()):
            piece = "<|endoftext|>" if tid == self.tok.special_id else self.piece(tid)
            out.append({"id": int(tid), "piece": piece, "prob": float(p)})
        return out

    def stream(self, prompt, controller=None, max_new: int = 220, seed: int = 0,
               constrained: bool = True, stop_on_end: bool = False, stop_on_eos: bool = True,
               tools: dict | None = None, start_in_exec: bool = False,
               include_top5: bool = True, compact_exec: bool | None = None):
        """Generator of live events:
             {"type": "token", "id", "piece", "was_exec", "in_exec", "top5",
              "stack", "locals", "out", "faults", "trace", "interp"}   one committed model token
             {"type": "observation", "id", "piece", "text", "is_err",
              "in_exec", "stack", "locals", "out", "faults", "trace"}  feedback injected after <print>/fault
             {"type": "compact", "evicted", "kept", "context_pos"}     ISA opcodes evicted on top-level <end>
             {"type": "done", "result": GenResult}                     last event

        Mode-switching & ephemeral execution:
          - Generation starts in TEXT mode, enters ISA mode on <exec>, returns to TEXT mode on
            top-level <end>, and stops on <|endoftext|> (1023).
          - <ref> <0..7> can be emitted in TEXT or EXEC mode to peek at a persistent local and
            inject "=locals[idx];" directly into context (no stack effect).
          - When compact_exec is True (default from checkpoint metadata), exiting a top-level
            <exec> block rewinds the KV cache back to before <exec> and keeps ONLY the injected
            observation tokens ("=v;" / "=ERR:...;"), evicting all transient ISA tokens from context.
        """
        from .controllers import GreedyController
        t0 = time.perf_counter()
        controller = controller or GreedyController()
        do_compact = self.compact_exec if compact_exec is None else bool(compact_exec)
        ids = self.tok.encode(prompt) if isinstance(prompt, str) else list(prompt)
        if not ids:
            ids = [self.tok.special_id]
        if len(ids) >= self.cfg.max_seq_len:
            ids = ids[:self.cfg.max_seq_len]
        self.cost, self.calls = 0, 0
        logits, cache = self._prefill(ids)
        merged_tools = dict(self.tools or {})
        if tools:
            merged_tools.update(tools)
        interp = Interpreter(self.tok, tools=merged_tools, start_in_exec=start_in_exec,
                             vocab_size=self.cfg.vocab_size)
        self.interp = interp
        controller.bind(self, seed)
        ctrl_temp = float(getattr(controller, "temp", 1.0) or 1.0)

        new: list[int] = []
        full: list[int] = []
        active_ctx: list[int] = list(ids)
        observations: list[str] = []
        exec_start_pos: int | None = None
        block_obs: list[str] = []
        compacted_tokens = 0
        truncated = False
        eos_hit = False

        while len(new) < max_new:
            if cache.pos >= self.cfg.max_seq_len:
                truncated = True
                break
            mask = None
            if constrained:
                nonempty, mask = self._cached_gpu_mask(interp)
                if not nonempty:
                    break
            top5 = self._top5(logits, mask, ctrl_temp) if include_top5 else []
            t = int(controller.next_token(logits, new, mask))
            new.append(t)
            full.append(t)
            piece = "<|endoftext|>" if t == self.tok.special_id else self.piece(t)
            was_exec = interp.in_exec
            if (not was_exec) and piece == "<exec>":
                exec_start_pos = cache.pos
                block_obs = []

            if t == self.tok.special_id:
                eos_hit = True
                if stop_on_eos:
                    yield {
                        "type": "token", "id": t, "piece": "<|endoftext|>",
                        "was_exec": was_exec, "in_exec": interp.in_exec, "top5": top5,
                        "stack": list(interp.stack), "locals": list(interp.locals),
                        "out": list(interp.out), "faults": list(interp.faults),
                        "trace": list(interp.trace), "interp": interp,
                    }
                    break

            block_or_err = interp.feed(t)
            yield {
                "type": "token", "id": t, "piece": piece,
                "was_exec": was_exec, "in_exec": interp.in_exec, "top5": top5,
                "stack": list(interp.stack), "locals": list(interp.locals),
                "out": list(interp.out), "faults": list(interp.faults),
                "trace": list(interp.trace), "interp": interp,
            }

            if interp.error is not None:
                break

            exited_exec = was_exec and (not interp.in_exec) and (interp.error is None)
            if exited_exec and do_compact and exec_start_pos is not None and block_obs:
                # Rewind KV cache to before <exec> and keep ONLY printed/fault observations
                old_pos = cache.pos
                cache.pos = exec_start_pos
                active_ctx = active_ctx[:exec_start_pos]
                kept_str = "".join(block_obs)
                for oid in self._encode_cached(kept_str):
                    if cache.pos >= self.cfg.max_seq_len:
                        truncated = True
                        break
                    active_ctx.append(oid)
                    logits = self._decode_one(oid, cache)
                evicted = (old_pos + 1) - cache.pos
                compacted_tokens += max(0, evicted)
                exec_start_pos = None
                block_obs = []
                yield {
                    "type": "compact",
                    "evicted": max(0, evicted),
                    "kept": kept_str,
                    "context_pos": cache.pos,
                }
                if stop_on_end or truncated:
                    break
                continue

            if exited_exec:
                exec_start_pos = None
                block_obs = []
            if stop_on_end and block_or_err:
                break

            if cache.pos >= self.cfg.max_seq_len:
                truncated = True
                break
            active_ctx.append(t)
            logits = self._decode_one(t, cache)

            # Inject observation feedback ("=v;" or "=ERR:...;") into context + KV cache
            for s, keep in interp.pop_observations_meta():
                observations.append(s)
                if interp.in_exec and keep:
                    block_obs.append(s)
                is_err = s.startswith("=ERR:")
                for oid in self._encode_cached(s):
                    if cache.pos >= self.cfg.max_seq_len:
                        truncated = True
                        break
                    full.append(oid)
                    active_ctx.append(oid)
                    logits = self._decode_one(oid, cache)
                    yield {
                        "type": "observation", "id": oid,
                        "piece": self.tok.decode([oid]), "text": s,
                        "is_err": is_err, "ephemeral": not keep,
                        "in_exec": interp.in_exec,
                        "stack": list(interp.stack), "locals": list(interp.locals),
                        "out": list(interp.out), "faults": list(interp.faults),
                        "trace": list(interp.trace),
                    }
                if truncated:
                    break
            if truncated:
                break

        res = interp.result()
        clean_done = (res["error"] is None) and (not res["in_exec"]) and (eos_hit or res["terminated"])
        result = GenResult(
            text=self.decode(new),
            full_text=self.decode(full),
            new_ids=new,
            full_ids=full,
            output=res["out"],
            trace=res["trace"],
            observations=observations,
            faults=res["faults"],
            blocks=res["blocks"],
            success=bool(clean_done),
            error=res["error"],
            truncated=truncated,
            cost=self.cost,
            calls=self.calls,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            context_text=self.decode(active_ctx),
            context_pos=cache.pos,
            compacted_tokens=compacted_tokens,
        )
        yield {"type": "done", "result": result}

    def generate(self, prompt, controller=None, max_new: int = 220, seed: int = 0, on_token=None,
                 constrained: bool = True, stop_on_end: bool = False, stop_on_eos: bool = True,
                 tools: dict | None = None, start_in_exec: bool = False,
                 compact_exec: bool | None = None) -> GenResult:
        """Consume stream(); on_token(event) is called for every token / observation / compact event."""
        result = None
        for ev in self.stream(prompt, controller, max_new, seed, constrained, stop_on_end,
                              stop_on_eos, tools=tools, start_in_exec=start_in_exec,
                              include_top5=(on_token is not None), compact_exec=compact_exec):
            if ev["type"] == "done":
                result = ev["result"]
            elif on_token is not None:
                on_token(ev)
        return result
