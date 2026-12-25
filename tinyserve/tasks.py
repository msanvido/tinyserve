"""Synthetic function-calling tasks the model was trained on (5 families, 2 numbers, small ints).

  calc   "calc: a + b"            -> <i32.const>a<i32.const>b<i32.add><print><end>
  unary  "do: fn(a)"              -> <i32.const>a<call:fn><print><end>
  chain  "chain: fn1 fn2(a)"      -> <i32.const>a<call:fn1><call:fn2><print><end>
  mem    "mem: fn(a) + b"         -> ... <local.set>0 ... <local.get>0 ...   (scratchpad)
  sum    "sum: a + b then fn"     -> <i32.const>a<i32.const>b<i32.add><call:fn><print><end>
"""
from __future__ import annotations

import random

from .isa import ACTION_ID, FN_TOKEN

A = ACTION_ID
FAMILIES = ["calc", "unary", "chain", "mem", "sum"]


def _num(tok, x: int) -> list[int]:
    return tok.encode(str(x))


def _fn(fn: str, x: int) -> int:
    return {"double": 2 * x, "inc": x + 1, "sq": x * x}[fn]


def make_task(tok, rng: random.Random, fam: str | None = None) -> dict:
    """returns {fam, prompt, target, (and prog_ids, the reference answer program)}"""
    fam = fam or rng.choice(FAMILIES)
    a = rng.randrange(0, 21)
    b = rng.randrange(0, 21)
    fn = rng.choice(["double", "inc", "sq"])
    C, ADD, SUB, MUL = A["<i32.const>"], A["<i32.add>"], A["<i32.sub>"], A["<i32.mul>"]
    GET, SET, PRINT, END = A["<local.get>"], A["<local.set>"], A["<print>"], A["<end>"]
    call = {f: A[FN_TOKEN[f]] for f in ("double", "inc", "sq")}

    if fam == "calc":
        op = rng.choice(["+", "-", "*"])
        val = {"+": a + b, "-": a - b, "*": a * b}[op]
        prompt = f"calc: {a} {op} {b}"
        prog = [C] + _num(tok, a) + [C] + _num(tok, b) + [{"+": ADD, "-": SUB, "*": MUL}[op], PRINT, END]
    elif fam == "unary":
        prompt = f"do: {fn}({a})"
        val = _fn(fn, a)
        prog = [C] + _num(tok, a) + [call[fn], PRINT, END]
    elif fam == "chain":
        fn2 = rng.choice(["double", "inc", "sq"])
        val = _fn(fn2, _fn(fn, a))
        prompt = f"chain: {fn} {fn2}({a})"
        prog = [C] + _num(tok, a) + [call[fn], call[fn2], PRINT, END]
    elif fam == "mem":
        val = _fn(fn, a) + b
        prompt = f"mem: {fn}({a}) + {b}"
        prog = ([C] + _num(tok, a) + [call[fn], SET] + _num(tok, 0)
                + [C] + _num(tok, b) + [GET] + _num(tok, 0) + [ADD, PRINT, END])
    else:  # sum
        val = _fn(fn, a + b)
        prompt = f"sum: {a} + {b} then {fn}"
        prog = [C] + _num(tok, a) + [C] + _num(tok, b) + [ADD, call[fn], PRINT, END]
    return dict(fam=fam, prompt=prompt, target=int(val), prog_ids=prog)
