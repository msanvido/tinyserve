"""Verify stepwise multi-block compiler matches live TinyEngine compact_exec=True KV contexts exactly."""
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "gpu_50m"))

import torch

from tinyllmvm.tokenizer import BPETokenizer
from tinyllmvm.model import Config, Transformer
from tinyllmvm import TinyEngine
from tinyllmvm.stepwise_compiler import compile_stepwise_f32, make_stepwise_sft_dict
from tinyllmvm.isa import ACTION_ID as A, VOCAB_SIZE_F32
from f32_data import pack_ids_mask, expand_packed_trace


class ForcedGoldController:
    def __init__(self, model_tokens):
        self.tokens = list(model_tokens)
        self.i = 0

    def bind(self, engine, seed=0):
        self.engine = engine
        self.seen_kv_prefixes = []

    def next_token(self, logits, new, mask=None):
        eng = self.engine
        # Capture live KV buffer token sequence via engine._kv_probe if present
        t = self.tokens[self.i]
        self.i += 1
        if mask is not None:
            assert t in set(mask.nonzero().flatten().tolist()) if isinstance(mask, list) else bool(mask[t].item()), f"forced token {eng.piece(t)} masked out!"
        return t


def make_test_engine(tok, vocab_size):
    cfg = Config(vocab_size=vocab_size, d_model=64, n_layers=2, n_heads=4, d_ff=128, max_seq_len=1024)
    m = Transformer(cfg).eval()
    eng = TinyEngine.__new__(TinyEngine)
    eng.cfg, eng.model = cfg, m
    eng.tok = tok
    eng.device = torch.device("cpu")
    eng.tools = None
    eng.compact_exec = True
    eng.interp = None
    eng.H, eng.D = cfg.n_heads, cfg.d_model // cfg.n_heads
    eng.cost = eng.calls = 0
    # Probe: record KV token ids by position on every prefill/decode write
    eng._kv_seq = []

    orig_prefill = eng._prefill

    def prefill_wrap(ids):
        logits, cache = orig_prefill(ids)
        eng._kv_seq = list(ids)
        return logits, cache

    def decode_wrap(token_id, cache):
        # _decode_one writes at position cache.pos, so current KV before decode is _kv_seq[:cache.pos]
        pos = cache.pos
        eng._kv_seq = eng._kv_seq[:pos] + [int(token_id)]
        return orig_decode(token_id, cache)

    orig_decode = eng._decode_one
    eng._prefill = prefill_wrap
    eng._decode_one = decode_wrap
    return eng


def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    tok_path = os.path.join(root, "weights_50m_pretrain/tokenizer.json")
    tok = BPETokenizer.load(tok_path if os.path.exists(tok_path) else os.path.join(root, "weights_10m/tokenizer.json"))

    eng = make_test_engine(tok, VOCAB_SIZE_F32)
    rng = random.Random(77)

    code_pool = [
        ("Sarah buys 10 trays at $50 and 8 cases at $20. Total cost?",
         "def f():\n    a = 10 * 50\n    b = 8 * 20\n    total = a + b\n    return total\n"),
        ("A store sells 20 pens at $0.8 and 15 notebooks at $1.5. Total revenue?",
         "def f():\n    p1 = 0.8\n    p2 = 1.5\n    c1 = 25 * p1\n    c2 = 16 * p2\n    total = c1 + c2\n    return total\n"),
        ("Maya has 120 apples. She gives 2/5 to one friend and 1/3 of remaining to another. Apples left?",
         "def f():\n    t = 120\n    g1 = t * 2 // 5\n    r1 = t - g1\n    g2 = r1 // 3\n    result = r1 - g2\n    return result\n"),
        ("Rate is $120/hour, a visit is 30 minutes and there are 5 visits. Total cost?",
         "def f():\n    rate = 120\n    minutes = 30\n    visits = 5\n    per = rate * minutes / 60\n    result = per * visits\n    return result\n"),
    ]
    checked = 0
    multi_block_checked = 0
    for idx in range(40):
        q, code = code_pool[idx % len(code_pool)]
        # Vary numbers by generating fresh small variations via simple literal scaling for distinct contexts
        scale = (idx // 4) + 1
        code_s = code.replace("10 * 50", f"{10*scale} * 50").replace("25 * p1", f"{25*scale} * p1").replace("t = 120", f"t = {120*scale}").replace("visits = 5", f"visits = {5*scale}")
        p = compile_stepwise_f32(tok, q, code_s, max_seq_len=1024, min_ops=2)
        assert p is not None, code_s

        model_tokens = [t for t, m in zip(p.ids, p.loss_mask) if m == 1]
        ctrl = ForcedGoldController(model_tokens)
        res = eng.generate(p.prompt, ctrl, max_new=len(model_tokens) + 10, compact_exec=True)
        assert res.error is None, f"TinyEngine error: {res.error}"
        assert res.success, f"not clean finish: {res}"
        assert res.output[-1] == p.ans, (res.output, p.ans)
        assert ctrl.i == len(model_tokens), (ctrl.i, len(model_tokens))

        # Snapshot exact live KV sequence at every model token generation point
        ctrl2 = ForcedGoldController(model_tokens)
        orig_next = ctrl2.next_token
        kv_history = {}
        def next_snap(logits, new, mask=None):
            k = ctrl2.i
            kv_history[k] = list(eng._kv_seq)
            return orig_next(logits, new, mask)
        ctrl2.next_token = next_snap
        res2 = eng.generate(p.prompt, ctrl2, max_new=len(model_tokens) + 10, compact_exec=True)
        assert res2.success and ctrl2.i == len(model_tokens)

        segs = expand_packed_trace(pack_ids_mask(p.ids, p.loss_mask))
        cursor = 0
        for s_i, (seg_ids, seg_m) in enumerate(segs):
            sup_tokens = [t for t, m in zip(seg_ids, seg_m) if m == 1]
            first_sup = next(i for i, m in enumerate(seg_m) if m == 1)
            ctx_prefix = list(seg_ids[:first_sup])
            # Find contiguous model-token position of this segment's supervised tokens
            found = None
            for k in range(cursor, len(model_tokens) - len(sup_tokens) + 1):
                if model_tokens[k:k + len(sup_tokens)] == sup_tokens:
                    found = k
                    break
            assert found is not None, f"segment {s_i} supervised tokens not contiguous in model tokens"
            cursor = found + len(sup_tokens)
            assert kv_history[found] == ctx_prefix, (
                f"segment {s_i} KV prefix mismatch at token {found}:\n"
                f"  live KV: {tok.decode(kv_history[found])!r}\n"
                f"  seg ctx: {tok.decode(ctx_prefix)!r}"
            )

        checked += 1
        if p.n_blocks >= 2:
            multi_block_checked += 1

    print(f"[OK] {checked} traces (including {multi_block_checked} multi-block) verified in real TinyEngine compact_exec=True:")
    print(f"     - forced ground-truth tokens never masked out by grammar mask")
    print(f"     - clean finish, exact VM outputs, model tokens == ground truth")
    print(f"     - EVERY block's live post-compaction KV context == training segment prefix (token-identical!)")


if __name__ == "__main__":
    main()
