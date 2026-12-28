"""Deep-stack and 1k-context task generator for the large (10M) model.

Stack depth is raised from 16 to 256 in the ISA (`MAX_STACK = 256`) and context from 256 to
1024 tokens (`max_seq_len = 1024` on the large preset). Neither capability is exercised by the
short depth<=8 programs in the core 13 families, so this module supplies SFT traces that:
  - push 16..110 items onto the stack before reducing them (peak depth far above the old 16 cap),
  - execute long pure-stack RPN programs (40..160 opcodes),
  - combine deep stack + `<local.set>` + text-mode `<ref>` scratchpad peeks,
  - span 400..980 tokens of prompt + bytecode so RoPE positions beyond 256 are trained, and
    top-level `<end>` compaction reclaims the long transient trace.

Kept separate from `tasks.FAMILIES` so the small 1M model's training mixture and 260-task
in-distribution benchmark remain unchanged.
"""
from __future__ import annotations

import random

from .algos import _AlgoBuilder, _digits, _push_const
from .isa import ACTION_ID, _trunc_rem

A = ACTION_ID
DEEP_FAMILIES = ["deep_stack"]
MAX_DEEP_LEN = 990  # leave headroom below 1024 max_seq_len for inference


def _build(tok, prompt: str, exec_ops: list[int], sum_val: int, tail_text: str,
           ref_idx: int | None = None, ref_val: int | None = None) -> tuple[list[int], list[int]]:
    EX, END = A["<exec>"], A["<end>"]
    b = _AlgoBuilder(tok)
    b.prompt(prompt).emit([EX] + exec_ops).obs(f"={sum_val};").emit([END])
    if ref_idx is not None:
        b.emit([A["<ref>"]]).emit(_digits(ref_idx)).obs(f"={ref_val};")
    b.emit_text(tail_text)
    return b.finish()


def make_deep_task(tok, rng: random.Random, kind: int | None = None) -> dict:
    """Return one deep-stack / long-context SFT example in the standard train.py dict format."""
    if kind is None:
        kind = rng.randrange(4)

    if kind == 0:  # sumlist: push k items deep onto the stack, then fold with <i32.add>
        k = rng.randint(16, 104)
        vals = [rng.randint(1, 40) for _ in range(k)]
        while True:
            s = sum(vals)
            prompt = f"sumlist: {' '.join(str(v) for v in vals)} =>"
            ops = [t for v in vals for t in _push_const(v)] + [A["<i32.add>"]] * (k - 1) + [A["<print>"]]
            ids, mask = _build(tok, prompt, ops, s, f" The sum is {s}.")
            if len(ids) <= MAX_DEEP_LEN or k <= 16:
                break
            k -= 8
            vals = vals[:k]
        return dict(
            fam="deep_stack", kind="sumlist", prompt=prompt, target=[s], faults=[], tools=None,
            expect_text=f"The sum is {s}.", expect_obs=[f"={s};"],
            prompt_ids=tok.encode(prompt), ids=ids, loss_mask=mask,
        )

    if kind == 1:  # rpn: pure RPN program reaching stack peak 12..72, mixed + - * %
        peak = rng.randint(12, 72)
        code: list[int] = []
        toks: list[str] = []
        st: list[int] = []
        pushes = 0
        max_pushes = peak + rng.randint(0, 16)
        ops_done = 0
        while True:
            can_op = len(st) >= 2 and ops_done < max_pushes + 80
            do_push = (len(st) < peak and (not can_op or rng.random() < 0.62)) and pushes < max_pushes
            if do_push:
                v = rng.randint(1, 30)
                st.append(v)
                code += _push_const(v)
                toks.append(str(v))
                pushes += 1
            elif can_op:
                b_v, a_v = st.pop(), st.pop()
                op_sym, tok_name = rng.choice([("+", "<i32.add>"), ("-", "<i32.sub>"), ("*", "<i32.mul>"), ("%", "<i32.rem>")])
                if op_sym == "*":
                    cand = a_v * b_v
                    if abs(cand) > 20000:
                        op_sym, tok_name, cand = "+", "<i32.add>", a_v + b_v
                elif op_sym == "%":
                    if b_v == 0:
                        op_sym, tok_name = "+", "<i32.add>"
                        cand = a_v + b_v
                    else:
                        cand = _trunc_rem(a_v, b_v)
                elif op_sym == "+":
                    cand = a_v + b_v
                else:
                    cand = a_v - b_v
                st.append(cand)
                code.append(A[tok_name])
                toks.append(op_sym)
                ops_done += 1
            else:
                if len(st) == 1:
                    break
            # once we've pushed enough and reduced close to 1, finish reducing
            if pushes >= max_pushes and len(st) <= max(1, peak // 3) and rng.random() < 0.4:
                while len(st) > 1:
                    b_v, a_v = st.pop(), st.pop()
                    cand = a_v + b_v
                    st.append(cand)
                    code.append(A["<i32.add>"])
                    toks.append("+")
            if len(toks) > 150:
                break
        while len(st) > 1:
            b_v, a_v = st.pop(), st.pop()
            st.append(a_v + b_v)
            code.append(A["<i32.add>"])
            toks.append("+")
        final = st[0]
        code.append(A["<print>"])
        prompt = f"rpn: {' '.join(toks)} =>"
        ids, mask = _build(tok, prompt, code, final, f" Result is {final}.")
        return dict(
            fam="deep_stack", kind="rpn", prompt=prompt, target=[final], faults=[], tools=None,
            expect_text=f"Result is {final}.", expect_obs=[f"={final};"],
            prompt_ids=tok.encode(prompt), ids=ids, loss_mask=mask,
        )

    if kind == 2:  # deep_ref: deep stack sum, <print>, then TEXT-mode <ref> to recall saved local 2
        k = rng.randint(18, 76)
        vals = [rng.randint(1, 40) for _ in range(k)]
        while True:
            s = sum(vals)
            first = vals[0]
            prompt = f"peeksum: {' '.join(str(v) for v in vals)} =>"
            prefix = _push_const(first) + [A["<local.set>"], ord("2")]
            ops = prefix + [t for v in vals for t in _push_const(v)] + [A["<i32.add>"]] * (k - 1) + [A["<print>"]]
            ids, mask = _build(tok, prompt, ops, s, f" Total {s}, first {first}.", ref_idx=2, ref_val=first)
            if len(ids) <= MAX_DEEP_LEN or k <= 18:
                break
            k -= 8
            vals = vals[:k]
        return dict(
            fam="deep_stack", kind="deep_ref", prompt=prompt, target=[s], faults=[], tools=None,
            expect_text=f"Total {s}, first {first}.", expect_obs=[f"={s};", f"={first};"],
            prompt_ids=tok.encode(prompt), ids=ids, loss_mask=mask,
        )

    # kind == 3: acclist: accumulate k values in local 1 (long trace spanning positions >256)
    k = rng.randint(40, 108)
    vals = [rng.randint(1, 50) for _ in range(k)]
    while True:
        s = sum(vals)
        prompt = f"acclist: {' '.join(str(v) for v in vals)} =>"
        ops = _push_const(0) + [A["<local.set>"], ord("1")]
        for v in vals:
            ops += _push_const(v) + [A["<local.get>"], ord("1"), A["<i32.add>"], A["<local.set>"], ord("1")]
        ops += [A["<local.get>"], ord("1"), A["<print>"]]
        ids, mask = _build(tok, prompt, ops, s, f" Total is {s}.")
        if len(ids) <= MAX_DEEP_LEN or k <= 30:
            break
        k -= 8
        vals = vals[:k]
    return dict(
        fam="deep_stack", kind="acclist", prompt=prompt, target=[s], faults=[], tools=None,
        expect_text=f"Total is {s}.", expect_obs=[f"={s};"],
        prompt_ids=tok.encode(prompt), ids=ids, loss_mask=mask,
    )
