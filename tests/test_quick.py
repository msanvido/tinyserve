"""Quick sanity checks: python tests/test_quick.py (run from the repo root)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from tinyserve import (TinyEngine, GreedyController, SamplingController, MustPrintGuard,
                       GoalGreedyController, Interpreter, ACTION_ID, ACTION_NAMES, VOCAB_SIZE)

eng = TinyEngine("weights")
tok = eng.tok

# 1. KV cache == full forward
ids = tok.encode("calc: 3 + 4 =>")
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

# 2. known tasks: action tokens executed by the engine while decoding, observation injected
r = eng.generate("calc: 3 + 4 =>", GreedyController(), max_new=64)
assert r.success and r.output == [7] and r.trace == ["print 7"] and r.observations == ["=7;"], r
r = eng.generate("div: 25 / 3 =>", GreedyController(), max_new=64)
assert r.success and r.output == [8], r
r = eng.generate("bigger: 17 13 =>", GreedyController(), max_new=64)
assert r.success and r.output == [17] and "<if>" in r.text and "<else>" in r.text, r
print("tasks: calc -> [7], div -> [8], bigger (if/else) -> [17]  OK")

# 3. feedback loop: echo prints mix(a) and then re-reads the injected observation
r = eng.generate("echo: mix(72) =>", GreedyController(), max_new=64)
assert r.success and r.output == [22, 22] and r.observations == ["=22;", "=22;"], r
print("feedback: echo: mix(72) -> prints 22, reads injected '=22;', prints 22 again  OK")

# 4. constrained decoding: validator masks invalid tokens (no interpreter error even at temp 1.5)
r_hot = eng.generate("sum: 7 + 8 then sq =>", SamplingController(temp=1.5, top_k=200), max_new=64, seed=4)
assert r_hot.error is None and r_hot.success, r_hot
it = Interpreter(tok)
allowed = set(it.valid_ids())
assert ACTION_ID["<print>"] not in allowed       # nothing on stack -> print invalid
assert ACTION_ID["<i32.const>"] in allowed
assert not (allowed & set(range(48, 58)))         # no digits before an immediate is expected
it.feed(ACTION_ID["<i32.const>"])
allowed = set(it.valid_ids())
assert set(range(48, 58)) <= allowed              # digits allowed after <i32.const>
print("constrained decoding: invalid tokens masked, no interpreter errors at temp 1.5  OK")

# 5. determinism
a = eng.generate("calc: 9 * 9 =>", SamplingController(), max_new=64, seed=3)
b = eng.generate("calc: 9 * 9 =>", SamplingController(), max_new=64, seed=3)
assert a.new_ids == b.new_ids
print("determinism  OK")

# 6. external tool registry: override the <call:mix> tool
eng2 = TinyEngine("weights", tools={"mix": lambda x: 0})
r = eng2.generate("echo: mix(5) =>", GreedyController(), max_new=64)
assert r.success and r.output == [0, 0] and r.observations == ["=0;", "=0;"], r
print("tool registry: overriding mix() changes what the model sees and prints  OK")

# 7. controller hook: goal-aware guard (no <end> before a value was printed)
r = eng.generate("calc: 3 + 4 =>", MustPrintGuard(GoalGreedyController([ACTION_ID["<end>"]], M=6)), max_new=64)
assert r.success and r.output == [7], r
print("controller hook: MustPrintGuard(GoalGreedyController(...))  OK")

print("all quick tests passed")
