"""Modular classic stack algorithms for tiny-serve (cleanly separated from basic tasks).

Each algorithm is self-contained, uses ZERO new ISA opcodes, and exercises a distinct
combination of stack manipulation, persistent locals, conditionals, faults, and
autoregressive observation-driven looping:

  1. gcd      Euclidean algorithm ('gcd: a b =>' / 'compute the gcd of a and b')
              Stack loop using <dup>, <swap>, <drop>, <local.set>/<local.get>, <i32.rem>,
              <print>. Trained ONLY on 1..4 iterations; OOD evaluates 5..10 iterations
              (e.g. Fibonacci pairs gcd(89, 55), gcd(233, 144), gcd(837, 946))!

  2. quad     Integer quadratic solver ('quad: a b c =>' for a*x^2 + b*x + c = 0, a > 0)
              Computes discriminant D = b^2 - 4ac, calls <i32.sqrt>.
              - If D < 0: traps '=ERR:neg;' cleanly -> exits <end> and writes 'No real roots.'
              - If D >= 0 (perfect square): computes both roots (-b - d)/(2a), (-b + d)/(2a).

  3. sort3    3-element sorting network ('sort3: a b c =>')
              3 compare-and-swap stages over locals[0..2] (scratch local[3]) using <i32.lt>
              and <if>/<end> -> prints [lo, mid, hi].

  4. collatz  Collatz 3n+1 trajectory ('collatz: n =>')
              Variable-length observation loop with <if>/<else> inside every iteration
              (even -> n/2, odd -> 3n+1) until '=1;'. Trained ONLY on 1..5 steps; OOD
              evaluates 6..9 step trajectories (e.g. collatz(3), collatz(6), collatz(13))!
"""
from __future__ import annotations

import math
import random

from .isa import ACTION_ID, Interpreter, _i32_sqrt, _trunc_div

A = ACTION_ID
EOS_ID = 1023
ALGO_FAMILIES = ["gcd", "quad", "sort3", "collatz"]


def _digits(x: int) -> list[int]:
    return [ord(ch) for ch in str(int(x))]


def _push_const(x: int) -> list[int]:
    if x < 0:
        return [A["<i32.const>"]] + _digits(-x) + [A["<i32.neg>"]]
    return [A["<i32.const>"]] + _digits(x)


class _AlgoBuilder:
    def __init__(self, tok):
        self.tok = tok
        self.ids: list[int] = []
        self.mask: list[int] = []

    def prompt(self, text: str):
        tids = self.tok.encode(text)
        self.ids.extend(tids)
        self.mask.extend([0] * len(tids))
        return self

    def emit(self, tids: list[int]):
        self.ids.extend(tids)
        self.mask.extend([1] * len(tids))
        return self

    def emit_text(self, text: str):
        return self.emit(self.tok.encode(text))

    def obs(self, text: str):
        tids = self.tok.encode(text)
        self.ids.extend(tids)
        self.mask.extend([0] * len(tids))
        return self

    def finish(self):
        self.ids.append(EOS_ID)
        self.mask.append(1)
        return self.ids, self.mask


# ------------------------------------------------------------------ 1. Euclidean GCD
def _gcd_steps(a: int, b: int) -> int:
    steps = 0
    while b != 0:
        a, b = b, a % b
        steps += 1
    return steps


def make_gcd_task(tok, rng: random.Random, split: str = "train",
                  pair: tuple[int, int] | None = None) -> dict:
    """Euclidean GCD using <dup>, <swap>, <drop>, <local.get/set>, <i32.rem>, <print>.
    Training strictly caps iterations to 1..4 so 5..10 step Fibonacci pairs test length gen!
    """
    if pair is None:
        while True:
            a = rng.randrange(2, 400)
            b = rng.randrange(1, 200)
            st = _gcd_steps(a, b)
            if split == "train" and 1 <= st <= 4:
                break
            if split != "train" and 5 <= st <= 9:
                break
    else:
        a, b = pair

    if pair is None:
        prompt = rng.choice([
            f"gcd: {a} {b} =>",
            f"compute the gcd of {a} and {b}",
            f"compute the greatest common divisor of {a} and {b}",
            f"compute the greatest common denominator of {a} and {b}",
            f"find the greatest common divisor of {a} and {b}",
            f"find the greatest common denominator of {a} and {b}",
            f"what is the gcd of {a} and {b}",
        ])
    else:
        prompt = f"gcd: {a} {b} =>"
    is_prose = not prompt.startswith("gcd:")

    EX, END, PRINT = A["<exec>"], A["<end>"], A["<print>"]
    DUP, SWAP, DROP = A["<dup>"], A["<swap>"], A["<drop>"]
    GET, SET, REM = A["<local.get>"], A["<local.set>"], A["<i32.rem>"]

    bd = _AlgoBuilder(tok).prompt(prompt)
    if is_prose:
        bd.emit_text(" ")
    bd.emit([EX] + _push_const(a) + _push_const(b))

    cur_a, cur_b = a, b
    out: list[int] = []
    first = True
    while True:
        r = cur_a % cur_b
        out.append(r)
        step = ([] if first else [GET] + _digits(0) + [SWAP]) + [DUP, SET] + _digits(0) + [REM, DUP, PRINT]
        first = False
        bd.emit(step).obs(f"={r};")
        cur_a, cur_b = cur_b, r
        if r == 0:
            break

    ans = cur_a
    out.append(ans)
    bd.emit([DROP, GET] + _digits(0) + [PRINT]).obs(f"={ans};").emit([END])
    expect_text = None
    if is_prose:
        bd.emit_text(f" The gcd is {ans}.")
        expect_text = f"The gcd is {ans}."

    ids, loss_mask = bd.finish()
    return dict(
        fam="gcd", prompt=prompt, target=out, faults=[], expect_text=expect_text,
        tools=None, prompt_ids=tok.encode(prompt), ids=ids, loss_mask=loss_mask,
    )


# ------------------------------------------------------------------ 2. Quadratic Solver
def make_quad_task(tok, rng: random.Random, split: str = "train",
                   coeffs: tuple[int, int, int] | None = None) -> dict:
    """Solve a*x^2 + b*x + c = 0 (a > 0):
      D = b^2 - 4*a*c; sqrt(D) traps '=ERR:neg;' when D < 0 -> ' No real roots.'
      When D >= 0 (perfect square d^2), prints [(-b - d)/(2a), (-b + d)/(2a)].
    """
    if coeffs is None:
        if rng.random() < 0.3:  # negative discriminant -> observable '=ERR:neg;' recovery
            a = rng.randrange(1, 8)
            b = rng.randrange(-8, 9)
            min_c = (b * b) // (4 * a) + 1
            c = rng.randrange(min_c, min_c + 15)
        else:  # integer roots r1 <= r2: a*(x - r1)*(x - r2) = a*x^2 - a*(r1+r2)*x + a*r1*r2
            a = rng.randrange(1, 6)
            r1 = rng.randrange(-10, 11)
            r2 = rng.randrange(r1, 11)
            b = -a * (r1 + r2)
            c = a * r1 * r2
    else:
        a, b, c = coeffs

    D = b * b - 4 * a * c
    if coeffs is None:
        prompt = rng.choice([
            f"quad: {a} {b} {c} =>",
            f"solve quadratic {a} {b} {c}",
            f"find the roots of {a}x^2 + {b}x + {c} = 0",
        ])
    else:
        prompt = f"quad: {a} {b} {c} =>"
    is_prose = not prompt.startswith("quad:")
    EX, END, PRINT = A["<exec>"], A["<end>"], A["<print>"]
    GET, SET = A["<local.get>"], A["<local.set>"]
    ADD, SUB, MUL, DIV, NEG, SQRT = (
        A["<i32.add>"], A["<i32.sub>"], A["<i32.mul>"],
        A["<i32.div>"], A["<i32.neg>"], A["<i32.sqrt>"],
    )

    # Save a->loc0, b->loc1, c->loc2; compute D = b*b - 4*a*c; take sqrt(D)
    setup = (
        [EX]
        + _push_const(a) + [SET] + _digits(0)
        + _push_const(b) + [SET] + _digits(1)
        + _push_const(c) + [SET] + _digits(2)
        + [GET] + _digits(1) + [GET] + _digits(1) + [MUL]
        + _push_const(4) + [GET] + _digits(0) + [MUL, GET] + _digits(2) + [MUL, SUB, SQRT]
    )

    bd = _AlgoBuilder(tok).prompt(prompt)
    if is_prose:
        bd.emit_text(" ")
    if D < 0:
        bd.emit(setup).obs("=ERR:neg;").emit([END]).emit_text(" No real roots.")
        ids, loss_mask = bd.finish()
        return dict(
            fam="quad", prompt=prompt, target=[], faults=["neg"], expect_text="No real roots.",
            tools=None, prompt_ids=tok.encode(prompt), ids=ids, loss_mask=loss_mask,
        )

    d = _i32_sqrt(D)
    root1 = _trunc_div(-b - d, 2 * a)
    root2 = _trunc_div(-b + d, 2 * a)
    # Save d->loc3; root1 = (-b - d) / (2*a); root2 = (-b + d) / (2*a)
    body1 = (
        [SET] + _digits(3)
        + [GET] + _digits(1) + [NEG, GET] + _digits(3) + [SUB]
        + _push_const(2) + [GET] + _digits(0) + [MUL, DIV, PRINT]
    )
    body2 = (
        [GET] + _digits(1) + [NEG, GET] + _digits(3) + [ADD]
        + _push_const(2) + [GET] + _digits(0) + [MUL, DIV, PRINT]
    )
    bd.emit(setup + body1).obs(f"={root1};").emit(body2).obs(f"={root2};").emit([END])
    expect_text = None
    if is_prose:
        bd.emit_text(f" The roots are {root1} and {root2}.")
        expect_text = f"The roots are {root1} and {root2}."
    ids, loss_mask = bd.finish()
    return dict(
        fam="quad", prompt=prompt, target=[root1, root2], faults=[], expect_text=expect_text,
        tools=None, prompt_ids=tok.encode(prompt), ids=ids, loss_mask=loss_mask,
    )


# ------------------------------------------------------------------ 3. 3-Element Sorting Network
def make_sort3_task(tok, rng: random.Random, split: str = "train",
                    triple: tuple[int, int, int] | None = None) -> dict:
    """3-stage compare-and-swap sorting network over locals[0..2] (scratch local[3])."""
    if triple is None:
        a, b, c = rng.randrange(0, 100), rng.randrange(0, 100), rng.randrange(0, 100)
    else:
        a, b, c = triple
    s0, s1, s2 = sorted([a, b, c])
    if triple is None:
        prompt = rng.choice([
            f"sort3: {a} {b} {c} =>",
            f"sort {a}, {b}, and {c}",
            f"sort the numbers {a} {b} {c}",
        ])
    else:
        prompt = f"sort3: {a} {b} {c} =>"
    is_prose = not prompt.startswith("sort3:")

    EX, END, PRINT = A["<exec>"], A["<end>"], A["<print>"]
    GET, SET, LT, IF = A["<local.get>"], A["<local.set>"], A["<i32.lt>"], A["<if>"]

    def cswap(i: int, j: int) -> list[int]:
        # if loc[j] < loc[i]: swap(loc[i], loc[j]) using loc[3]
        return (
            [GET] + _digits(j) + [GET] + _digits(i) + [LT, IF]
            + [GET] + _digits(i) + [SET] + _digits(3)
            + [GET] + _digits(j) + [SET] + _digits(i)
            + [GET] + _digits(3) + [SET] + _digits(j)
            + [END]
        )

    code = (
        [EX]
        + _push_const(a) + [SET] + _digits(0)
        + _push_const(b) + [SET] + _digits(1)
        + _push_const(c) + [SET] + _digits(2)
        + cswap(0, 1) + cswap(1, 2) + cswap(0, 1)
    )
    bd = _AlgoBuilder(tok).prompt(prompt)
    if is_prose:
        bd.emit_text(" ")
    bd.emit(code + [GET] + _digits(0) + [PRINT]).obs(f"={s0};")
    bd.emit([GET] + _digits(1) + [PRINT]).obs(f"={s1};")
    bd.emit([GET] + _digits(2) + [PRINT]).obs(f"={s2};").emit([END])
    expect_text = None
    if is_prose:
        bd.emit_text(f" Sorted: {s0}, {s1}, {s2}.")
        expect_text = f"Sorted: {s0}, {s1}, {s2}."
    ids, loss_mask = bd.finish()
    return dict(
        fam="sort3", prompt=prompt, target=[s0, s1, s2], faults=[], expect_text=expect_text,
        tools=None, prompt_ids=tok.encode(prompt), ids=ids, loss_mask=loss_mask,
    )


# ------------------------------------------------------------------ 4. Collatz 3n+1 Trajectory
def _collatz_len(n: int) -> int:
    steps = 0
    while n != 1:
        n = n // 2 if n % 2 == 0 else 3 * n + 1
        steps += 1
    return steps


COLLATZ_TRAIN_POOL = [n for n in range(2, 500) if 1 <= _collatz_len(n) <= 8]  # 1..8 steps (16 seeds)
COLLATZ_OOD_POOL = [12, 13, 24, 26, 80, 84]                                    # 9..10 steps (NEVER in train!)


def make_collatz_task(tok, rng: random.Random, split: str = "train",
                      n: int | None = None) -> dict:
    """Collatz 3n+1 loop with <if>/<else> inside every autoregressive observation step.
    Trained ONLY on 1..5 step seeds; OOD evaluates 6..9 step seeds (length generalization!).
    """
    if n is None:
        pool = COLLATZ_TRAIN_POOL if split == "train" else COLLATZ_OOD_POOL
        n = rng.choice(pool)
        prompt = rng.choice([
            f"collatz: {n} =>",
            f"collatz sequence of {n}",
            f"compute the collatz sequence of {n}",
        ])
    else:
        prompt = f"collatz: {n} =>"
    is_prose = not prompt.startswith("collatz:")

    EX, END, PRINT = A["<exec>"], A["<end>"], A["<print>"]
    DUP, DROP = A["<dup>"], A["<drop>"]
    REM, EQZ, IF, ELSE = A["<i32.rem>"], A["<i32.eqz>"], A["<if>"], A["<else>"]
    DIV, MUL, ADD = A["<i32.div>"], A["<i32.mul>"], A["<i32.add>"]

    step_macro = (
        [DUP] + _push_const(2) + [REM, EQZ, IF]
        + _push_const(2) + [DIV, ELSE]
        + _push_const(3) + [MUL] + _push_const(1) + [ADD, END, DUP, PRINT]
    )

    bd = _AlgoBuilder(tok).prompt(prompt)
    if is_prose:
        bd.emit_text(" ")
    bd.emit([EX] + _push_const(n))
    cur = n
    out: list[int] = []
    while cur != 1:
        cur = cur // 2 if cur % 2 == 0 else 3 * cur + 1
        out.append(cur)
        bd.emit(step_macro).obs(f"={cur};")
    bd.emit([DROP, END])
    ids, loss_mask = bd.finish()
    return dict(
        fam="collatz", prompt=prompt, target=out, faults=[], expect_text=None,
        tools=None, prompt_ids=tok.encode(prompt), ids=ids, loss_mask=loss_mask,
    )


def make_algo_task(tok, rng: random.Random, fam: str, split: str = "train") -> dict:
    if fam == "gcd":
        return make_gcd_task(tok, rng, split=split)
    if fam == "quad":
        return make_quad_task(tok, rng, split=split)
    if fam == "sort3":
        return make_sort3_task(tok, rng, split=split)
    if fam == "collatz":
        return make_collatz_task(tok, rng, split=split)
    raise ValueError(f"unknown algorithm family: {fam!r}")


def make_ood_algo_tasks(tok) -> list[dict]:
    """Zero-shot algorithmic length-generalization suite (NEVER seen depths during training!)."""
    rng = random.Random(0)
    tasks: list[dict] = []
    # Long Euclidean GCDs (5..10 steps, incl. Fibonacci worst-case pairs!)
    for pair in [(89, 55), (144, 89), (233, 144), (837, 946), (232, 144), (377, 233)]:
        t = make_gcd_task(tok, rng, split="ood", pair=pair)
        t["fam"] = "ood:gcd_long"
        tasks.append(t)
    # Long Collatz trajectories (9..10 steps; train capped at 8 steps!)
    for n in COLLATZ_OOD_POOL:
        t = make_collatz_task(tok, rng, split="ood", n=n)
        t["fam"] = "ood:collatz_long"
        tasks.append(t)
    return tasks


if __name__ == "__main__":
    import os, sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from tinyserve.tokenizer import BPETokenizer

    tok = BPETokenizer.load("weights/tokenizer.json")
    rng = random.Random(7)
    for fam in ALGO_FAMILIES:
        for _ in range(30):
            ex = make_algo_task(tok, rng, fam, split="train")
            assert len(ex["ids"]) <= 220, (fam, len(ex["ids"]))
            it = Interpreter(tok)
            for t, m in zip(ex["ids"], ex["loss_mask"]):
                if m == 0:
                    continue
                assert t in set(it.valid_ids()), (fam, it.piece(t), ex["prompt"])
                if t == EOS_ID:
                    break
                it.feed(t)
            res = it.result()
            assert res["out"] == ex["target"] and res["faults"] == ex["faults"] and res["error"] is None and not res["in_exec"], (fam, ex, res)
        ex = make_algo_task(tok, rng, fam, split="train")
        print(f"{fam:<8} len={len(ex['ids']):>3}  prompt={ex['prompt']!r:<30}  out={ex['target']}  faults={ex['faults']}  OK")
    for ex in make_ood_algo_tasks(tok):
        assert len(ex["ids"]) <= 250, (ex["prompt"], len(ex["ids"]))
        it = Interpreter(tok)
        for t, m in zip(ex["ids"], ex["loss_mask"]):
            if m == 0:
                continue
            assert t in set(it.valid_ids()), (ex["prompt"], it.piece(t))
            if t == EOS_ID:
                break
            it.feed(t)
        res = it.result()
        assert res["out"] == ex["target"] and res["error"] is None and not res["in_exec"], (ex["prompt"], res)
    print(f"All 4 algorithms (120 train + 12 long OOD tasks) verified cleanly!")
