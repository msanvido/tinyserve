"""Unit tests for tinyllmvm.ast_sft (pure CPU, Interpreter-only, no torch/model needed)."""
from __future__ import annotations
import os, random, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tinyllmvm.isa import Interpreter, ACTION_ID as A
from tinyllmvm.tokenizer import BPETokenizer
from tinyllmvm.ast_sft import make_ast_sft_example


def run_policy_trace(tok, d):
    it = Interpreter(tok, tools=d.get("tools"), start_in_exec=False)
    for pid in d["prompt_ids"]:
        assert pid in it.valid_ids(), f"bad prompt token {pid}"
        it.feed(pid)
        assert it.error is None
    for tid in [t for t, m in zip(d["ids"], d["loss_mask"]) if m == 1]:
        assert tid in it.valid_ids(), (
            f"invalid policy token {it.piece(tid)!r} pending={it.pending} stack={it.stack} "
            f"prompt={d['prompt']}"
        )
        it.feed(tid)
        assert it.error is None, f"VM error {it.error} on {d['prompt']}"
        if not it.in_exec and tid != A["<end>"]:
            pass
    return it


def test_both_styles_and_profiles():
    tok = BPETokenizer.load("weights/tokenizer.json")
    combos = [
        (ts, sp, dp)
        for ts in ("rpn", "local_rpn")
        for sp in ("spaced", "tight")
        for dp in ("narrow", "standard", "heavy_multi")
    ]
    total = 0
    stats = {dp: 0 for dp in ("narrow", "standard", "heavy_multi")}
    max_pol = 0
    for ts, sp, dp in combos:
        n_ok = 0
        n = 180
        rng = random.Random(1234 + len(ts) * 17 + len(sp) * 31 + len(dp))
        n_leaves_tot = 0
        for _ in range(n):
            d = make_ast_sft_example(tok, rng, target_style=ts, spacing=sp, digit_profile=dp)
            assert d["target_style"] == ts and d["spacing"] == sp
            it = run_policy_trace(tok, d)
            assert it.out == d["target"], f"{ts}/{sp}/{dp} mismatch out={it.out} target={d['target']} prompt={d['prompt']}"
            assert it.stack == [], f"stack not empty after <print>: {it.stack}"
            assert not it.in_exec and it.terminated, "outer <end> did not cleanly exit exec"
            assert it.faults == [], f"unexpected faults {it.faults}"
            n_ok += 1
            max_pol = max(max_pol, sum(d["loss_mask"]))
            n_leaves_tot += d["n_leaves"]
        assert n_ok == n
        stats[dp] += n
        total += n
    print(f"[OK] {total} examples across 12 (style, spacing, profile) cells executed 100% cleanly.")


def test_deterministic_distributions_and_fixed_stride():
    tok = BPETokenizer.load("weights/tokenizer.json")
    rng = random.Random(99)
    heavy_4plus_share = []
    for _ in range(300):
        d = make_ast_sft_example(tok, rng, target_style="local_rpn", digit_profile="heavy_multi")
        # count literals >= 1000 in prompt vs total numeric literal runs
        import re
        nums = [int(x) for x in re.findall(r"\d+", d["prompt"].replace("expr", "").rstrip("=>")) if x != "0"]
        # exclude trailing format numbers (none in expr prompt except literals)
        big = sum(1 for x in nums if x >= 1000)
        if nums:
            heavy_4plus_share.append(big / len(nums))
        # verify local_rpn <local.get> immediates: check emitted code after prompt ends before <print>
        pol = [t for t, m in zip(d["ids"], d["loss_mask"]) if m == 1]
        # after last <local.set>, only <local.get> + opcodes until <print>
        last_set = max(i for i, t in enumerate(pol) if t == A["<local.set>"])
        tail = pol[last_set + 2:]
        # tail is alternating (local.get, digit) and pure action ops (no local.set / i32.const digits)
        j = 0
        gets = 0
        while j < len(tail) and tail[j] != A["<print>"]:
            if tail[j] == A["<local.get>"]:
                assert j + 1 < len(tail) and 48 <= tail[j + 1] <= 55
                j += 2; gets += 1
            else:
                assert tail[j] in (A["<i32.add>"], A["<i32.sub>"], A["<i32.mul>"], A["<i32.div>"], A["<i32.rem>"])
                j += 1
        assert gets == d["n_leaves"]
    mean_big = sum(heavy_4plus_share) / len(heavy_4plus_share)
    print(f"[OK] local_rpn fixed-stride verified (every RPN operand = 2 tokens); "
          f"heavy_multi 4-5 digit leaf fraction ≈ {100*mean_big:.1f}%")


if __name__ == "__main__":
    test_both_styles_and_profiles()
    test_deterministic_distributions_and_fixed_stride()
    print("ALL AST SFT TESTS PASSED")
