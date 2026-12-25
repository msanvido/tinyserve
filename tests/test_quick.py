"""Quick sanity checks: python tests/test_quick.py (run from the repo root)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from tinyserve import TinyEngine, GreedyController, SamplingController

eng = TinyEngine("weights")

# 1. KV cache == full forward
ids = eng.tok.encode("calc: 3 + 4")
lg_cached, cache = eng._prefill(ids)
with torch.no_grad():
    lg_full = eng.model(torch.tensor([ids]))[0, -1]
diff = (lg_cached - lg_full).abs().max().item()
assert diff < 1e-4, diff
t = int(lg_cached.argmax())
lg_c = eng._decode_one(t, cache)
with torch.no_grad():
    lg_f = eng.model(torch.tensor([ids + [t]]))[0, -1]
diff2 = (lg_c - lg_f).abs().max().item()
assert diff2 < 1e-4, diff2
print(f"kv cache vs full forward: {diff:.2e} / {diff2:.2e}  OK")

# 2. known tasks: action tokens executed by the engine while decoding
r = eng.generate("calc: 3 + 4", GreedyController(), max_new=48)
assert r.success and r.output == [7] and r.trace == ["print 7"], r
r2 = eng.generate("mem: sq(17) + 11", GreedyController(), max_new=48)
assert r2.success and r2.output == [300] and "<call:sq>(17) -> 289" in r2.trace, r2
print("tasks: calc -> [7], mem: sq(17)+11 -> [300], tools executed online  OK")

# 3. determinism
a = eng.generate("calc: 9 * 9", SamplingController(), max_new=48, seed=3)
b = eng.generate("calc: 9 * 9", SamplingController(), max_new=48, seed=3)
assert a.new_ids == b.new_ids
print("determinism  OK")
print("all quick tests passed")
