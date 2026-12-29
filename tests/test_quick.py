"""Sanity & invariant test suite: python tests/test_quick.py (run from repo root)."""
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from tinyllmvm import (
    TinyEngine, GreedyController, SamplingController, MustPrintGuard,
    GoalGreedyController, Interpreter, ACTION_ID, make_probe_oracle,
)
from tinyllmvm.isa import _trunc_div, VOCAB_SIZE
from tinyllmvm.tasks import EOS_ID
from train import expand_compacted_examples

eng = TinyEngine("weights")
tok = eng.tok

# 1. KV cache == full forward
ids = tok.encode("expr: 837 * 946 =>")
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
print(f"1. kv cache vs full forward: {diff:.2e} / {diff2:.2e}  OK")

# 2. Compositional expressions: 3-digit mul, negative numbers, remainder, nested parens
r = eng.generate("expr: 837 * 946 =>", GreedyController())
assert r.success and r.output == [791802] and r.observations == ["=791802;"], r
r = eng.generate("expr: -17 + 42 =>", GreedyController())
assert r.success and r.output == [25], r
r = eng.generate("expr: 25 % 4 =>", GreedyController())
assert r.success and r.output == [1], r
r = eng.generate("expr: (12 + 34) * (9 - 4) =>", GreedyController())
assert r.success and r.output == [230], r
print("2. compositional expressions (837*946=791802, -17+42=25, 25%4=1, depth-3 parens)  OK")

# 3. Observable runtime faults (no silent mutation of div-by-zero into <i32.lt>!)
r = eng.generate("expr: 10 / 0 =>", GreedyController())
assert r.success and r.output == [] and r.faults == ["div0"] and r.observations == ["=ERR:div0;"], r
print("3. observable runtime fault: 10 / 0 -> '=ERR:div0;' cleanly trapped  OK")

# 4. Zero speculative tool side effects during constrained decoding
tool_calls = 0
def tracked_mix(x):
    global tool_calls
    tool_calls += 1
    return (7 * x + 3) % 97

eng_track = TinyEngine("weights", tools={"mix": tracked_mix})
r = eng_track.generate("expr: 837 * 946 =>", GreedyController(), constrained=True)
assert r.success and tool_calls == 0, f"speculative tool call bug! calls={tool_calls}"
print("4. static validator: 0 speculative tool calls during unrelated program  OK")

# 5. ISA safety invariants: exact int div, i32 overflow fault, skipped-branch depth, local bounds, ctx overflow
assert _trunc_div(10**20 + 1, 1) == 10**20 + 1
it = Interpreter(tok, start_in_exec=True)
it.feed(ACTION_ID["<i32.const>"]); it.feed(ord("0")); it.feed(ACTION_ID["<if>"])
for _ in range(10):
    it.feed(ACTION_ID["<if>"])
assert it.error == "if: depth limit", it.error

it_loc = Interpreter(tok, start_in_exec=True)
it_loc.feed(ACTION_ID["<local.get>"])
assert ord("8") not in set(it_loc.valid_ids()) and ord("7") in set(it_loc.valid_ids())

it_ovf = Interpreter(tok, start_in_exec=True)
it_ovf.stack = [100000, 100000]
it_ovf.feed(ACTION_ID["<i32.mul>"])
assert it_ovf.faults == ["ovf"] and it_ovf.observations == ["=ERR:ovf;"], it_ovf.result()

# Context overflow guard: long prompt near max_seq_len must truncate cleanly, never crash
long_prompt = [32] * (eng.cfg.max_seq_len - 4)
r_trunc = eng.generate(long_prompt, GreedyController(), max_new=32, constrained=True, stop_on_eos=False)
assert r_trunc.truncated and r_trunc.error is None, r_trunc
print("5. ISA safety (exact div, i32 ovf trap, skipped-branch depth, local bounds, ctx guard)  OK")

# 6. Lossless <dup> tool tracing: works even for negative and >999 custom tool overrides
for custom_val in (-50, 123456):
    r = eng.generate("adapt: mix(72) + 5 =>", GreedyController(), tools={"mix": lambda x, v=custom_val: v})
    assert r.success and r.output == [custom_val, custom_val + 5], (custom_val, r)
print("6. lossless <dup> tool override: mix -> -50 and 123456 both exact  OK")

# 7. Causal multi-turn interactive binary search on held-out secrets (never seen returning =1; in train)
for secret in (1, 17, 41, 61):
    r = eng.generate("search: 0..63 =>", GreedyController(), tools={"probe": make_probe_oracle(secret)})
    assert r.success and r.output == [secret] and any(t.startswith("<call:probe>") for t in r.trace), (secret, r)
print("7. interactive binary search (held-out secrets 1, 17, 41, 61; clean output=[secret])  OK")

# 8. Mode-switched natural language + inline <exec>...<end>
r = eng.generate("Q: What is 837 times 946? A:", GreedyController())
assert r.success and r.output == [791802] and "791802" in r.text, r
r = eng.generate("Q: Share 24 apples among 0 friends. How many each? A:", GreedyController())
assert r.success and r.faults == ["div0"] and "Cannot divide by zero" in r.text, r
print("8. mode-switched prose + inline <exec>...<end> (incl. div0 recovery)  OK")

# 9. Hot sampling constrained safety, determinism, and controller guard hook
r_hot = eng.generate("expr: (12 + 34) * 5 =>", SamplingController(temp=1.5, top_k=200), seed=4)
assert r_hot.error is None, r_hot
a = eng.generate("expr: 9 * 9 =>", SamplingController(), seed=3)
b = eng.generate("expr: 9 * 9 =>", SamplingController(), seed=3)
assert a.new_ids == b.new_ids
r_guard = eng.generate("expr: 3 + 4 =>", MustPrintGuard(GoalGreedyController([ACTION_ID["<end>"]], M=6)))
assert r_guard.success and r_guard.output == [7], r_guard
print("9. constrained temp=1.5, determinism, MustPrintGuard controller hook  OK")

# 10. Prose retention (generative replay prevents catastrophic forgetting & spurious <exec>)
for prose_prompt in ("the quick fox jumped over", "Once upon a time"):
    r_p = eng.generate(prose_prompt, GreedyController(), max_new=24)
    assert r_p.error is None and r_p.blocks == 0 and r_p.output == [] and "<exec>" not in r_p.text, (prose_prompt, r_p)
print("10. prose retention: free English stays in TEXT mode (0 spurious <exec>)  OK")

# 11. Zero-shot verbal grounding (('twice', 'week') NEVER paired in training!), multi-exec, and i32 overflow
r_v = eng.generate("Q: the quick fox jumped over the fence twice per day, how many times did he jump in a week? A:", GreedyController())
assert r_v.success and r_v.output == [14] and "14" in r_v.text, r_v

r_m = eng.generate("Q: Maya buys 12 books at 15 each and 8 pens at 4 each. Total cost? A:", GreedyController())
assert r_m.success and r_m.blocks == 2 and r_m.output == [180, 212] and "212" in r_m.text, r_m

r_o = eng.generate("Q: What is sq(sq(500))? A:", GreedyController())
assert r_o.success and r_o.faults == ["ovf"] and "Overflow error." in r_o.text, r_o
print("11. verbal OOD (twice/day in a week=14), 2-block persistent scratchpad, i32 overflow recovery  OK")

# 12. Clean math/stack bundle + bare imperative prompts (<i32.sqrt>, <i32.pow>, <i32.abs>, <swap>, =ERR:neg;)
r_rt = eng.generate("compute the root of 4", GreedyController())
assert r_rt.success and r_rt.output == [2] and "2" in r_rt.text, r_rt
r_rn = eng.generate("compute the root of -9", GreedyController())
assert r_rn.success and r_rn.faults == ["neg"] and "Negative input error." in r_rn.text, r_rn
r_pw = eng.generate("compute 2 to the power of 10", GreedyController())
assert r_pw.success and r_pw.output == [1024], r_pw
r_sw = eng.generate("subtract 7 from 25", GreedyController())
assert r_sw.success and r_sw.output == [18] and "<swap>" in r_sw.text, r_sw
r_ab = eng.generate("compute abs(-42)", GreedyController())
assert r_ab.success and r_ab.output == [42], r_ab
print("12. imperative math/stack bundle (root of 4=2, root of -9=ERR:neg, 2^10=1024, <swap>, abs)  OK")

# 13. Zero-shot dynamic pluggable <call>name ('test', 'gizmo', 'zork', 'magic' NEVER seen in training!)
dyn_calls = 0
def my_test_fn():
    global dyn_calls
    dyn_calls += 1
    return 10

r_d1 = eng.generate(
    "<call:test>this function is called when a test value is requested</call> add 4 to the test value",
    GreedyController(),
    tools={"test": my_test_fn},
)
assert r_d1.success and r_d1.output == [14] and dyn_calls == 1 and "14" in r_d1.text, (dyn_calls, r_d1)

r_d2 = eng.generate(
    "<call:test>returns the test value</call><call:magic>returns the magic value</call> add the test value and the magic value",
    GreedyController(),
    tools={"test": lambda: 12, "magic": lambda: 23},
)
assert r_d2.success and r_d2.output == [35], r_d2

r_d3 = eng.generate(
    "<call:gizmo>computes gizmo on x</call> compute gizmo of 10 plus 5",
    GreedyController(),
    tools={"gizmo": lambda x: 3 * x + 2},
)
assert r_d3.success and r_d3.output == [37], r_d3
print("13. zero-shot dynamic <call> tools (0-arg 'test' called exactly once, 2-tool, 1-arg 'gizmo')  OK")

# 14. Modular stack algorithms (tinyllmvm/algos.py): gcd (incl. long OOD Fibonacci), quad (+ =ERR:neg;), sort3, collatz (long OOD)
r_g1 = eng.generate("gcd: 48 18 =>", GreedyController())
assert r_g1.success and r_g1.output == [6], r_g1
r_g2 = eng.generate("gcd: 89 55 =>", GreedyController())  # 9 iterations via <observe> (train capped at 4!)
assert r_g2.success and r_g2.output == [1] and sum(1 for t in r_g2.trace if t.startswith("observe ")) >= 9, r_g2

r_q1 = eng.generate("quad: 1 -5 6 =>", GreedyController())  # (x-2)(x-3)=0 -> [2, 3]
assert r_q1.success and r_q1.output == [2, 3], r_q1
r_q2 = eng.generate("quad: 1 0 4 =>", GreedyController())   # D = -16 < 0 -> =ERR:neg; -> 'No real roots.'
assert r_q2.success and r_q2.faults == ["neg"] and "No real roots." in r_q2.text, r_q2

r_s3 = eng.generate("sort3: 74 12 50 =>", GreedyController())
assert r_s3.success and r_s3.output == [12, 50, 74], r_s3

r_c = eng.generate("collatz: 13 =>", GreedyController())  # 9-step OOD (train capped at 8!)
assert r_c.success and r_c.output == [40, 20, 10, 5, 16, 8, 4, 2, 1], r_c
print("14. modular stack algos: gcd (9-step OOD Fibonacci), quad (roots + No real roots), sort3, collatz (9-step OOD)  OK")

# 15. Tightened skipped-branch validator (no stray digits like <print>3) + natural algorithm synonyms
it_skip = Interpreter(tok, start_in_exec=True)
it_skip.feed(ACTION_ID["<i32.const>"]); it_skip.feed(ord("0")); it_skip.feed(ACTION_ID["<if>"])
assert ord("3") not in set(it_skip.valid_ids()), "stray digit allowed in skipped branch!"
it_skip.feed(ACTION_ID["<i32.const>"])
assert ord("3") in set(it_skip.valid_ids()), "digit blocked after <i32.const> in skipped branch!"
it_skip.feed(ord("3")); it_skip.feed(ACTION_ID["<print>"])
assert ord("3") not in set(it_skip.valid_ids()), "stray digit allowed after <print> in skipped branch!"

r_syn1 = eng.generate("compute the greatest common denominator of 10 and 20", GreedyController())
assert r_syn1.success and r_syn1.output == [10] and "The gcd is 10." in r_syn1.text, r_syn1
r_syn2 = eng.generate("find the greatest common divisor of 48 and 18", GreedyController())
assert r_syn2.success and r_syn2.output == [6] and "The gcd is 6." in r_syn2.text, r_syn2
r_syn3 = eng.generate("sort 74, 12, and 50", GreedyController())
assert r_syn3.success and r_syn3.output == [12, 50, 74] and "Sorted: 12, 50, 74." in r_syn3.text, r_syn3
r_syn4 = eng.generate("solve quadratic 1 -5 6", GreedyController())
assert r_syn4.success and r_syn4.output == [2, 3] and "The roots are 2 and 3." in r_syn4.text, r_syn4
print("15. tightened skipped-branch validator + natural algorithm synonyms (gcd/divisor/denominator, sort, solve)  OK")

# 16. Python <-> JS engine & CLI parity (empty prompt, stream top-5 + snapshots, unified --tool syntax)
from tinyllmvm.cli import _parse_tool_spec

r_empty = eng.generate("", GreedyController(), max_new=8)
assert r_empty.error is None and r_empty.elapsed_ms > 0, r_empty

tok_events = []
obs_events = []
for ev in eng.stream("Q: Share 24 apples among 0 friends. How many each? A:", GreedyController()):
    if ev["type"] == "token":
        tok_events.append(ev)
    elif ev["type"] == "observation":
        obs_events.append(ev)
assert tok_events and obs_events
# Top-5 probabilities present, valid, and top-1 matches greedy token
for ev in tok_events:
    assert ev["top5"] and ev["top5"][0]["id"] == ev["id"]
    assert 0.0 < sum(x["prob"] for x in ev["top5"]) <= 1.0001
# Snapshots are immutable point-in-time copies (earlier empty stack wasn't mutated later)
assert any(len(ev["stack"]) > 0 for ev in tok_events) and tok_events[0]["stack"] == []
assert any(ev["is_err"] for ev in obs_events)

n0, f0 = _parse_tool_spec("test = 10")
n1, f1 = _parse_tool_spec("gizmo(x) = 3 * x + 2")
n2, f2 = _parse_tool_spec("fee=x: x // 4")
n3, f3 = _parse_tool_spec("half(x) = -x / 2")
assert (n0, f0()) == ("test", 10)
assert (n1, f1(10)) == ("gizmo", 32)
assert (n2, f2(20)) == ("fee", 5)
assert (n3, f3(7)) == ("half", -3)   # truncating toward zero, matching JS Math.trunc
print("16. Python <-> JS parity (empty prompt, top-5 + immutable snapshots, JS/Python --tool parser)  OK")

# 17. Ephemeral <exec> context compaction (evict ISA opcodes on <end>, keep ONLY injected observations)
assert eng.compact_exec is True
r_cmp = eng.generate("Q: Maya buys 12 and 34 apples at 5 each. Total cost? A:", GreedyController())
assert r_cmp.success and r_cmp.output == [230] and r_cmp.compacted_tokens > 0
assert "<exec>" not in r_cmp.context_text and "<i32." not in r_cmp.context_text
assert "=230;" in r_cmp.context_text and "Total cost is 230." in r_cmp.context_text

r_col = eng.generate("collatz: 13 =>", GreedyController())
assert r_col.success and r_col.output == [40, 20, 10, 5, 16, 8, 4, 2, 1]
assert r_col.compacted_tokens >= 150 and r_col.context_pos < 60, (r_col.context_pos, r_col.compacted_tokens)

r_2b = eng.generate("Q: Maya buys 12 books at 15 each and 8 pens at 4 each. Total cost? A:", GreedyController())
assert r_2b.success and r_2b.blocks == 2 and r_2b.output == [180, 212]
assert "<exec>" not in r_2b.context_text and "=180;" in r_2b.context_text and "=212;" in r_2b.context_text

r_gcd_cmp = eng.generate("gcd: 89 55 =>", GreedyController())
assert r_gcd_cmp.output == [1] and r_gcd_cmp.context_text == "gcd: 89 55 =>=1;" and r_gcd_cmp.compacted_tokens >= 120, r_gcd_cmp
print(f"17. ephemeral <exec> + <observe> compaction (gcd:89 55 -> '=1;' freed {r_gcd_cmp.compacted_tokens} tok; collatz freed {r_col.compacted_tokens} tok)  OK")

# 18. Scratchpad references: <ref> <0..7> peeks locals directly (TEXT or EXEC mode, no stack effect)
from tinyllmvm.isa import Interpreter, ACTION_ID as AID
it_ref = Interpreter(tok)
it_ref.locals[0] = 12345
it_ref.locals[2] = -7
assert AID["<ref>"] in set(it_ref.valid_ids()), "text mode must allow <ref>"
it_ref.feed(AID["<ref>"])
assert it_ref.valid_ids() == list(range(48, 56)), it_ref.valid_ids()
it_ref.feed(ord("0"))
assert it_ref.observations == ["=12345;"] and it_ref._obs_keep == [True]
assert it_ref.out == [] and it_ref.stack == [] and not it_ref.in_exec and it_ref.error is None
it_ref.pop_observations_meta()
it_ref.feed(AID["<ref>"]); it_ref.feed(ord("2"))
assert it_ref.observations == ["=-7;"] and it_ref.trace[-1] == "ref 2 -> -7", it_ref.result()

it_ref_ex = Interpreter(tok, start_in_exec=True)
it_ref_ex.stack = [99]
it_ref_ex.locals[2] = -7
assert AID["<ref>"] in set(it_ref_ex.valid_ids()), "exec mode must allow <ref> with empty stack"
it_ref_ex.feed(AID["<ref>"])
assert it_ref_ex.valid_ids() == list(range(48, 56))
it_ref_ex.feed(ord("2"))
assert it_ref_ex.observations == ["=-7;"] and it_ref_ex._obs_keep == [True]
assert it_ref_ex.stack == [99] and it_ref_ex.out == [] and it_ref_ex.error is None
# repeated refs can read multiple locals without touching stack
it_ref_ex.pop_observations_meta()
it_ref_ex.locals[1] = 7
it_ref_ex.feed(AID["<ref>"]); it_ref_ex.feed(ord("1"))
assert it_ref_ex.observations == ["=7;"] and it_ref_ex.stack == [99], it_ref_ex.result()

# skipped-branch immediate grammar still enforced for <ref>
it_ref_skip = Interpreter(tok, start_in_exec=True)
it_ref_skip.feed(AID["<i32.const>"]); it_ref_skip.feed(ord("0")); it_ref_skip.feed(AID["<if>"])
assert AID["<ref>"] in set(it_ref_skip.valid_ids())
it_ref_skip.feed(AID["<ref>"])
assert it_ref_skip.valid_ids() == list(range(48, 56))
it_ref_skip.feed(ord("3"))
assert it_ref_skip.observations == [] and it_ref_skip.error is None
assert it_ref_skip.skip_pending == "ref" and it_ref_skip.skip_buf == "3"

# Generated peek family: trainer traces execute cleanly and compaction segments retain ref observations
import random
from tinyllmvm.tasks import make_task
from train import expand_compacted_examples
prng = random.Random(19)
n_peek, saw_text_ref = 0, False
for _ in range(40):
    ex = make_task(tok, prng, fam="peek", split="train")
    it = Interpreter(tok, tools=ex["tools"])
    for tid, m in zip(ex["ids"], ex["loss_mask"]):
        if m == 0:
            continue
        assert tid in set(it.valid_ids()), (ex["prompt"], it.piece(tid), it.pending, it.error)
        if tid == 1023:
            break
        was_exec = it.in_exec
        it.feed(tid)
        if AID["<ref>"] == tid and not was_exec:
            saw_text_ref = True
        assert it.error is None, (ex["prompt"], it.error)
    res = it.result()
    assert res["out"] == ex["target"] and not res["in_exec"] and not res["faults"], (ex, res)
    assert all(o in it.observations for o in ex["expect_obs"]), (ex["expect_obs"], it.observations)
    segs = expand_compacted_examples([{"fam": "peek", "ids": ex["ids"], "loss_mask": ex["loss_mask"]}])
    assert segs and all(len(seg["ids"]) == len(seg["loss_mask"]) for seg in segs)
    n_peek += 1
assert saw_text_ref, "peek family must include TEXT-mode <ref> after top-level <end>"

# Engine-level: trained checkpoint emits <ref> and injects local values into context
r_ref = eng.generate("recall: 42 =>", GreedyController())
assert r_ref.success and r_ref.observations == ["=42;"] and "It is 42." in r_ref.text, r_ref
assert "<ref>0" in r_ref.text, r_ref.text
r_peek = eng.generate("peek: 12 34 =>", GreedyController())
assert r_peek.observations == ["=12;", "=34;"] and "Values are 12 and 34." in r_peek.text, r_peek
assert "<ref>0" in r_peek.text and "<ref>1" in r_peek.text, r_peek.text
r_sum = eng.generate("sum: 12 34 =>", GreedyController())
assert r_sum.output == [46] and r_sum.observations == ["=12;", "=34;", "=46;"], r_sum
print(f"18. scratchpad <ref> context peeks (TEXT/EXEC mode, no stack effect, repeated slots, skipped-branch grammar, {n_peek} generated peek traces + compaction expansion + trained model recall/peek/sum)  OK")

# 19. 256-deep stack (MAX_STACK=256, MAX_STEPS=2048) + deep-stack/1k-context task generator + large preset
from tinyllmvm.isa import MAX_STACK, MAX_STEPS
from tinyllmvm.deepstack import make_deep_task, make_vault_task
from tinyllmvm.model import MODEL_PRESETS
assert MAX_STACK == 256 and MAX_STEPS >= 1024, (MAX_STACK, MAX_STEPS)
it_deep = Interpreter(tok, start_in_exec=True)
peak_d = 0
for v in range(1, 257):
    it_deep.feed(ACTION_ID["<i32.const>"])
    for ch in str(v):
        it_deep.feed(ord(ch))
    peak_d = max(peak_d, len(it_deep.stack) + (1 if it_deep.pending == "const" else 0))
it_deep.feed(ACTION_ID["<print>"])  # flushes 256th const (stack hits 256) and prints 256
assert it_deep.error is None and it_deep.out == [256] and peak_d == 256 and len(it_deep.stack) == 255, it_deep.result()
for _ in range(254):
    it_deep.feed(ACTION_ID["<i32.add>"])
it_deep.feed(ACTION_ID["<print>"])
assert it_deep.error is None and sum(it_deep.out) == sum(range(1, 257)) and it_deep.steps > 400, it_deep.result()

it_full = Interpreter(tok, start_in_exec=True)
it_full.stack = list(range(256))
vfull = set(it_full.valid_ids())
assert ACTION_ID["<i32.const>"] not in vfull and ACTION_ID["<local.get>"] not in vfull and ACTION_ID["<dup>"] not in vfull
assert ACTION_ID["<i32.add>"] in vfull
try:
    it_full._push(1)
    raise AssertionError("expected stack overflow at 257 items")
except ValueError:
    pass

deep_seen = {"max_stack": 0, "long": 0}
rng_deep = random.Random(2026)
for _ in range(24):
    exd = make_deep_task(tok, rng_deep)
    itx = Interpreter(tok, vocab_size=VOCAB_SIZE)
    for tid, m in zip(exd["ids"], exd["loss_mask"]):
        if not m or tid == EOS_ID:
            continue
        assert tid in set(itx.valid_ids()), (exd["kind"], tid)
        itx.feed(tid)
        assert itx.error is None, (exd["kind"], itx.error)
        peak_d = max(peak_d, len(itx.stack))
        deep_seen["max_stack"] = max(deep_seen["max_stack"], len(itx.stack))
    resd = itx.result()
    assert resd["out"] == exd["target"] and resd["faults"] == [] and all(o in itx.observations for o in exd["expect_obs"]), (exd["kind"], resd)
    if len(exd["ids"]) > 256:
        deep_seen["long"] += 1
    for seg in expand_compacted_examples([exd]):
        assert len(seg["ids"]) <= 1024
assert deep_seen["max_stack"] > 16 and deep_seen["long"] > 0, deep_seen
vpos = []
for _ in range(12):
    tv = make_vault_task(tok, random.Random(300 + _))
    vpos.append(tv["marker_pos"])
    itv = Interpreter(tok, vocab_size=VOCAB_SIZE)
    for tid, m in zip(tv["ids"], tv["loss_mask"]):
        if not m or tid == EOS_ID: continue
        assert tid in set(itv.valid_ids())
        itv.feed(tid); assert itv.error is None
    assert itv.result()["out"] == tv["target"] and tv["marker_pos"] > 0 and len(tv["ids"]) <= 1024
assert max(vpos) > 256, vpos
cfg_large = MODEL_PRESETS["large"]
assert cfg_large["max_seq_len"] == 1024 and cfg_large["d_model"] == 256 and cfg_large["n_layers"] == 12
print(f"19. 256-deep stack (push/fold to 512 steps, overflow mask, generator peak depth {deep_seen['max_stack']}, {deep_seen['long']}/24 traces >256 ctx, large preset ctx 1024)  OK")

# RAM/bitwise VM extension generator check (opt-in 1055 vocab; default engine stays 1049)
from tinyllmvm.ramtasks import make_ram_task
from tinyllmvm.isa import EXT_VOCAB_SIZE, EXT_ACTION_NAMES, ALL_ACTION_ID
_ram_rng = random.Random(55)
for _sp in ("train", "test"):
    for _ in range(10):
        exr = make_ram_task(tok, _ram_rng, split=_sp, expand_fn=expand_compacted_examples)
        itr = Interpreter(tok, vocab_size=EXT_VOCAB_SIZE)
        for tid, m in zip(exr["ids"], exr["loss_mask"]):
            if not m or tid == EOS_ID:
                continue
            assert tid in set(itr.valid_ids())
            itr.feed(tid)
            assert itr.error is None
        rr = itr.result()
        assert rr["out"] == exr["target"] and not rr["in_exec"] and not rr["faults"], (exr, rr)
        for segr in expand_compacted_examples([exr]):
            assert len(segr["ids"]) <= 242
from tinyllmvm.isa import Interpreter as _Interp
_core_v_it = _Interp(tok, start_in_exec=True)
for _n in EXT_ACTION_NAMES:
    assert ALL_ACTION_ID[_n] not in set(_core_v_it.valid_ids())

print("\nAll 19 checks passed!")
