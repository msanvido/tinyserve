"""Unit tests for tinyllmvm.rl_tasks (pure CPU, no model weights or torch required).

Run directly:
    python tests/test_rl_tasks.py
Or with pytest:
    pytest tests/test_rl_tasks.py
"""
from __future__ import annotations

import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from tinyllmvm.isa import Interpreter
from tinyllmvm.rl_tasks import _HAS_WORDMATH
from tinyllmvm.rl_tasks import (
    END, EX, NEW_FAMILIES, RLTask, make_rl_task, score_rollout,
)
from tinyllmvm.tokenizer import BPETokenizer

_TOK = None


def get_tok():
    global _TOK
    if _TOK is None:
        _TOK = BPETokenizer.load(os.path.join(ROOT, "weights", "tokenizer.json"))
    return _TOK


def run_ref_trace(tok, task: RLTask) -> Interpreter:
    """Simulate engine token execution on reference traces: feed prompt in TEXT mode, then each block,
    checking valid_ids() at every committed action/immediate token."""
    it = Interpreter(tok, tools=task.tools, start_in_exec=False)
    for tid in tok.encode(task.prompt):
        assert tid in it.valid_ids(), f"prompt token rejected for {task.fam}: {it.piece(tid)}"
        it.feed(tid)
        assert it.error is None, f"prompt feed error {task.fam}: {it.error}"

    for bi, block in enumerate(task.ref_blocks):
        assert block[0] == EX, f"{task.fam} block {bi} does not start with <exec>"
        for tid in block:
            vid = it.valid_ids()
            assert tid in vid, (
                f"{task.fam} invalid token {it.piece(tid)!r} in block {bi}, "
                f"pending={it.pending} buf={it.buf!r} stack={it.stack} "
                f"in_exec={it.in_exec} executing={it.executing()}"
            )
            it.feed(tid)
            assert it.error is None, f"{task.fam} runtime error in block {bi}: {it.error}"
        assert not it.in_exec, f"{task.fam} block {bi} left interpreter in_exec=True"
        it.pop_observations_meta()  # engine drains observations into KV after each block
    return it


def test_gold_execution_and_labels():
    tok = get_tok()
    fams = list(NEW_FAMILIES) + [
        "gcd", "quad", "sort3", "collatz", "ram0", "ram2", "ram4", "ram7",
    ] + (["wordmath"] if _HAS_WORDMATH else [])
    checked = 0
    max_block_tokens = {}
    for fam_idx, fam in enumerate(fams):
        maxb = 0
        for level in (0, 1, 2):
            for seed in range(12):
                rng = random.Random(100_000 * (level + 1) + seed * 97 + fam_idx * 13)
                task = make_rl_task(tok, rng, fam=fam, level=level)
                it = run_ref_trace(tok, task)
                sc = score_rollout(task, it.out, ram=it.ram, faults=it.faults,
                                   finished=not it.in_exec, calls=it.calls)
                assert sc["correct"], (
                    f"{fam} L{level} seed {seed}: gold trace failed verifier! "
                    f"out={it.out} gold={task.gold} exp_prints={task.expected_prints} "
                    f"faults={it.faults} expect_faults={task.expect_faults} "
                    f"ram_match={sc['reward']}"
                )
                assert sc["reward"] >= 0.7, f"{fam} gold reward too low: {sc}"
                maxb = max(maxb, max(len(b) for b in task.ref_blocks))
                checked += 1
        max_block_tokens[fam] = maxb
    print(f"[OK] {checked} reference traces passed valid_ids() + Interpreter + full reward.")
    print(f"     max tokens in a single block per family: {max_block_tokens}")


def test_verifier_rejects_wrong_and_fake():
    tok = get_tok()
    all_fams = list(NEW_FAMILIES) + ["gcd", "quad", "sort3", "collatz", "ram0", "ram2"]
    for fam in all_fams:
        for level in (0, 2):
            rng = random.Random(777 + level * 31)
            task = make_rl_task(tok, rng, fam=fam, level=level)
            # 1. empty output (except fault-only gold=None tasks which require exact faults)
            sc_empty = score_rollout(task, [], ram=[0] * 256, faults=[], finished=True)
            assert not sc_empty["correct"], f"{fam} gave correct on empty output with no faults"
            assert sc_empty["reward"] < 0.5

            if task.gold is not None:
                # 2. wrong final answer +1 (with gold RAM so we test output check independently)
                it = run_ref_trace(tok, task)
                wrong_out = list(it.out[:-1]) + [it.out[-1] + 1] if it.out else [int(task.gold) + 1]
                sc_wrong = score_rollout(task, wrong_out, ram=it.ram, faults=it.faults, finished=True)
                assert not sc_wrong["correct"], f"{fam} accepted wrong answer+1: {sc_wrong}"
                assert sc_wrong["reward"] < 0.5

                # 3. fake answer without expected RAM updates
                if task.expect_ram is not None:
                    sc_fake = score_rollout(task, list(it.out), ram=[0] * 256,
                                           faults=it.faults, finished=True)
                    # (caveat: RAM slice could theoretically be all zeros in pathological case; skip if all-zero expected)
                    flat = []
                    sls = task.expect_ram if isinstance(task.expect_ram, list) else [task.expect_ram]
                    for _, vals in sls:
                        flat.extend(vals)
                    if any(v != 0 for v in flat):
                        assert not sc_fake["correct"], f"{fam} accepted fake RAM without computing!"
                        assert sc_fake["reward"] < 0.5

                # 4. unexpected fault on clean tasks -> not correct
                if not task.expect_faults:
                    sc_flt = score_rollout(task, list(it.out), ram=it.ram, faults=["div0"], finished=True)
                    assert not sc_flt["correct"], f"{fam} accepted unexpected runtime fault"
    print(f"[OK] verifier anti-hacking checks passed across {len(all_fams)} families.")


def test_factory_mix_and_speed():
    import time
    tok = get_tok()
    t0 = time.time()
    rng = random.Random(2026)
    counts = {}
    for _ in range(400):
        t = make_rl_task(tok, rng, pool="mixed", level=rng.choice([0, 1, 2]))
        assert isinstance(t.prompt, str) and len(tok.encode(t.prompt)) < 350, f"prompt too long: {t.prompt}"
        counts[t.fam] = counts.get(t.fam, 0) + 1
    dt = time.time() - t0
    print(f"[OK] generated 400 mixed RL tasks in {dt:.2f}s ({len(counts)} distinct families hit).")


if __name__ == "__main__":
    test_gold_execution_and_labels()
    test_verifier_rejects_wrong_and_fake()
    test_factory_mix_and_speed()
    print("ALL RL TASK TESTS PASSED")
