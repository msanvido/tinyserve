"""Synthetic function-calling tasks (v2, 11 families) over the action-token ISA.

Each task = prompt text + reference program in action tokens (+ the observation text "=v;" that
the engine injects after every <print>) + expected printed output(s).

  calc    "calc: a op b =>"           arithmetic  + - *
  div     "div: a / b =>"             <i32.div> (truncating)
  unary   "do: fn(a) =>"              tool call double / inc / sq
  chain   "chain: fn1 fn2(a) =>"      two tool calls
  mem     "mem: fn(a) + b =>"         scratchpad: <local.set>0 ... <local.get>0
  sum     "sum: a + b then fn =>"     arithmetic then tool
  lt      "lt: a b =>"                comparison <i32.lt>  -> 0/1
  zero    "zero: a =>"                comparison <i32.eqz> -> 0/1
  bigger  "bigger: a b =>"            <if>/<else>/<end> + locals -> max(a, b)
  junk    "junk: a =>"                <drop> a pushed constant
  echo    "echo: mix(a) =>"           prints mix(a), then RE-READS the injected observation "=v;"
                                      and prints v again -> only solvable from the feedback
  iris    "iris: sl sw pl pw =>"       the classic Iris decision tree (mm): if petal length < 25: 0
                                      elif petal width < 17: 1 else 2. The model writes the decision
                                      program (nested <if>/<else> + locals); the interpreter computes
                                      the class. Rule accuracy on the real 150-flower dataset: 144/150.
  sort2   "sort2: a b =>"            if/else + scratchpad: prints min(a,b) then max(a,b)
  plan    "plan: mix(a) + b =>"      tool call -> prints mix(a) -> reads the injected observation
                                      "=v;" -> prints v + b  (feedback + arithmetic in one program)
"""
from __future__ import annotations

import random

from .isa import ACTION_ID, FN_TOKEN

A = ACTION_ID
FAMILIES = ["calc", "div", "unary", "chain", "mem", "sum", "lt", "zero", "bigger", "junk", "echo", "iris",
            "sort2", "plan"]
CALLS = {f: A[FN_TOKEN[f]] for f in ("double", "inc", "sq", "mix")}


def _num(tok, x: int) -> list[int]:
    return tok.encode(str(x))


def _obs(tok, v: int) -> list[int]:
    return tok.encode(f"={v};")


def _fn(fn: str, x: int) -> int:
    return {"double": 2 * x, "inc": x + 1, "sq": x * x, "mix": (7 * x + 3) % 97}[fn]


def make_task(tok, rng: random.Random, fam: str | None = None) -> dict:
    """returns {fam, prompt, target (list of printed values), ids (prompt + program + obs + eos)}"""
    fam = fam or rng.choice(FAMILIES)
    C, ADD, SUB, MUL, DIV = A["<i32.const>"], A["<i32.add>"], A["<i32.sub>"], A["<i32.mul>"], A["<i32.div>"]
    EZQ, LT = A["<i32.eqz>"], A["<i32.lt>"]
    GET, SET, DROP = A["<local.get>"], A["<local.set>"], A["<drop>"]
    IF, ELSE, PRINT, END = A["<if>"], A["<else>"], A["<print>"], A["<end>"]

    if fam == "calc":
        a, b = rng.randrange(0, 1000), rng.randrange(0, 1000)     # 3-digit exact arithmetic
        op = rng.choice(["+", "-", "*"])
        val = {"+": a + b, "-": a - b, "*": a * b}[op]
        prompt = f"calc: {a} {op} {b} =>"
        seq = [C] + _num(tok, a) + [C] + _num(tok, b) + [{"+": ADD, "-": SUB, "*": MUL}[op], PRINT] + _obs(tok, val) + [END]
        target = [val]
    elif fam == "div":
        a, b = rng.randrange(0, 61), rng.randrange(1, 10)
        val = int(a / b)
        prompt = f"div: {a} / {b} =>"
        seq = [C] + _num(tok, a) + [C] + _num(tok, b) + [DIV, PRINT] + _obs(tok, val) + [END]
        target = [val]
    elif fam == "unary":
        a, fn = rng.randrange(0, 21), rng.choice(["double", "inc", "sq"])
        val = _fn(fn, a)
        prompt = f"do: {fn}({a}) =>"
        seq = [C] + _num(tok, a) + [CALLS[fn], PRINT] + _obs(tok, val) + [END]
        target = [val]
    elif fam == "chain":
        a = rng.randrange(0, 11)
        fn, fn2 = rng.choice(["double", "inc", "sq"]), rng.choice(["double", "inc", "sq"])
        val = _fn(fn2, _fn(fn, a))
        prompt = f"chain: {fn} {fn2}({a}) =>"
        seq = [C] + _num(tok, a) + [CALLS[fn], CALLS[fn2], PRINT] + _obs(tok, val) + [END]
        target = [val]
    elif fam == "mem":
        a, b, fn = rng.randrange(0, 16), rng.randrange(0, 21), rng.choice(["double", "inc", "sq"])
        val = _fn(fn, a) + b
        prompt = f"mem: {fn}({a}) + {b} =>"
        seq = ([C] + _num(tok, a) + [CALLS[fn], SET] + _num(tok, 0) + [C] + _num(tok, b)
               + [GET] + _num(tok, 0) + [ADD, PRINT] + _obs(tok, val) + [END])
        target = [val]
    elif fam == "sum":
        a, b, fn = rng.randrange(0, 16), rng.randrange(0, 16), rng.choice(["double", "inc", "sq"])
        val = _fn(fn, a + b)
        prompt = f"sum: {a} + {b} then {fn} =>"
        seq = [C] + _num(tok, a) + [C] + _num(tok, b) + [ADD, CALLS[fn], PRINT] + _obs(tok, val) + [END]
        target = [val]
    elif fam == "lt":
        a, b = rng.randrange(0, 31), rng.randrange(0, 31)
        val = 1 if a < b else 0
        prompt = f"lt: {a} {b} =>"
        seq = [C] + _num(tok, a) + [C] + _num(tok, b) + [LT, PRINT] + _obs(tok, val) + [END]
        target = [val]
    elif fam == "zero":
        a = 0 if rng.random() < 0.4 else rng.randrange(1, 13)
        val = 1 if a == 0 else 0
        prompt = f"zero: {a} =>"
        seq = [C] + _num(tok, a) + [EZQ, PRINT] + _obs(tok, val) + [END]
        target = [val]
    elif fam == "bigger":
        a, b = rng.randrange(0, 21), rng.randrange(0, 21)
        val = max(a, b)
        prompt = f"bigger: {a} {b} =>"
        # if a < b: locals[2] = b  else: locals[2] = a ; then print locals[2]
        seq = ([C] + _num(tok, a) + [SET] + _num(tok, 0) + [C] + _num(tok, b) + [SET] + _num(tok, 1)
               + [GET] + _num(tok, 0) + [GET] + _num(tok, 1) + [LT, IF]
               + [GET] + _num(tok, 1) + [SET] + _num(tok, 2)
               + [ELSE] + [GET] + _num(tok, 0) + [SET] + _num(tok, 2)
               + [END, GET] + _num(tok, 2) + [PRINT] + _obs(tok, val) + [END])
        target = [val]
    elif fam == "junk":
        a = rng.randrange(0, 31)
        prompt = f"junk: {a} =>"
        seq = [C] + _num(tok, a) + [C] + _num(tok, 7) + [DROP, PRINT] + _obs(tok, a) + [END]
        target = [a]
    elif fam == "echo":
        a = rng.randrange(0, 100)
        v = _fn("mix", a)
        prompt = f"echo: mix({a}) =>"
        seq = ([C] + _num(tok, a) + [CALLS["mix"], PRINT] + _obs(tok, v)
               + [C] + _num(tok, v) + [PRINT] + _obs(tok, v) + [END])
        target = [v, v]
    elif fam == "sort2":
        a, b = rng.randrange(0, 100), rng.randrange(0, 100)
        lo, hi = min(a, b), max(a, b)
        prompt = f"sort2: {a} {b} =>"
        seq = ([C] + _num(tok, a) + [SET] + _num(tok, 0) + [C] + _num(tok, b) + [SET] + _num(tok, 1)
               + [GET] + _num(tok, 0) + [GET] + _num(tok, 1) + [LT, IF]
               + [GET] + _num(tok, 0) + [SET] + _num(tok, 2) + [GET] + _num(tok, 1) + [SET] + _num(tok, 3)
               + [ELSE]
               + [GET] + _num(tok, 1) + [SET] + _num(tok, 2) + [GET] + _num(tok, 0) + [SET] + _num(tok, 3)
               + [END]
               + [GET] + _num(tok, 2) + [PRINT] + _obs(tok, lo)
               + [GET] + _num(tok, 3) + [PRINT] + _obs(tok, hi) + [END])
        target = [lo, hi]
    elif fam == "plan":
        a, b = rng.randrange(0, 100), rng.randrange(0, 21)
        v = _fn("mix", a)
        prompt = f"plan: mix({a}) + {b} =>"
        seq = ([C] + _num(tok, a) + [CALLS["mix"], PRINT] + _obs(tok, v)
               + [C] + _num(tok, v) + [C] + _num(tok, b) + [ADD, PRINT] + _obs(tok, v + b) + [END])
        target = [v, v + b]
    else:  # iris : classic decision tree over petal length / petal width (mm) -> class 0 / 1 / 2
        sl, sw = rng.randrange(40, 76), rng.randrange(20, 46)
        pl, pw = rng.randrange(5, 71), rng.randrange(1, 27)
        cls = 0 if pl < 25 else (1 if pw < 17 else 2)
        prompt = f"iris: {sl} {sw} {pl} {pw} =>"
        seq = ([C] + _num(tok, pl) + [SET] + _num(tok, 2) + [C] + _num(tok, pw) + [SET] + _num(tok, 3)
               + [GET] + _num(tok, 2) + [C] + _num(tok, 25) + [LT, IF]
               + [C] + _num(tok, 0) + [SET] + _num(tok, 4)
               + [ELSE] + [GET] + _num(tok, 3) + [C] + _num(tok, 17) + [LT, IF]
               + [C] + _num(tok, 1) + [SET] + _num(tok, 4)
               + [ELSE] + [C] + _num(tok, 2) + [SET] + _num(tok, 4)
               + [END, END]
               + [GET] + _num(tok, 4) + [PRINT] + _obs(tok, cls) + [END])
        target = [cls]

    prompt_ids = tok.encode(prompt)
    return dict(fam=fam, prompt=prompt, target=target, prompt_ids=prompt_ids, prog_ids=seq,
                ids=prompt_ids + seq + [1023])


def make_stream(tok, n: int, seed: int = 0):
    """flat training stream: each example = prompt + program(with obs) + eos."""
    rng = random.Random(seed)
    stream, examples = [], []
    for _ in range(n):
        ex = make_task(tok, rng)
        examples.append({k: ex[k] for k in ("fam", "prompt", "target", "prog_ids")})
        stream.extend(ex["ids"])
    return stream, examples


if __name__ == "__main__":
    import sys, os
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from tinyserve.tokenizer import BPETokenizer
    from tinyserve.isa import Interpreter

    tok = BPETokenizer.load("weights/tokenizer.json")
    rng = random.Random(7)
    for fam in FAMILIES:
        ex = make_task(tok, rng, fam)
        it = Interpreter(tok)
        for t in ex["prog_ids"]:
            if it.feed(t):
                break
        res = it.result()
        print(f"{fam:<7} {ex['prompt']!r:<28} out={res['out']} target={ex['target']} "
              f"ok={res['out'] == ex['target'] and res['terminated'] and res['error'] is None}")
