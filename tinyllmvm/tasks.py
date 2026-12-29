"""Compositional, interactive, verbal-grounding, imperative-math, and dynamic-tool dataset.

13 focused task families covering the full 25-opcode ISA:

  1. expr        Recursive random AST infix-to-RPN compiler (depth 1..5, arbitrary nesting of
                 +, -, *, /, %, ^, parens, unary -, sqrt, abs, and tools). Strictly holds out 3
                 patterns everywhere: mix(a)*b, sq(a-b), (a+b)*(c-d).
  2. div_err     Observable runtime faults: '=ERR:div0;', '=ERR:ovf;', and '=ERR:neg;'
                 (e.g. 10/0, sq(sq(500)), 2^40, sqrt(-9), 2^-3).
  3. sort2       Scratchpad locals (0..3) + <if>/<else> -> prints [min, max].
  4. clamp       Nested <if>/<else> + 3 locals -> clamps x into [lo, hi].
  5. iris        Classic Iris decision tree -> real 150-flower evaluation.
  6. adapt       Traceable tool execution via <dup> (lossless for negative & 6-digit overrides).
  7. search      Causal multi-turn binary search ('search: 0..63 =>') via <call>probe +
                 <dup>/<drop>. 16 held-out secrets (s % 4 == 1).
  8. word        Q:/A: word problems with inline <exec>...<end> (arithmetic, comparisons, faults).
  9. verbal      Lexical numbers ('once', 'twice', 'dozen', ...) + everyday units ('week=7d',
                 'day=24h', ...). Holds out ('twice', 'week') for zero-shot grounding eval!
 10. chain_exec  Two <exec>...<end> blocks separated by prose sharing persistent locals[0].
 11. imperative  Bare imperative English math WITHOUT Q:/A: or expr: ('compute the root of 4',
                 'subtract 7 from 25' using <swap>, 'compute 2 to the power of 10', 'abs(-17)').
 12. dyn_tool    Prompt-declared dynamic external tools via <call>name:
                 '<call:name>description</call> request' (0-arg, 1-arg, 2-tool, and distractor
                 prompts). Explicitly HOLDS OUT tool names 'test', 'gizmo', 'zork', 'magic'
                 from training to test true zero-shot dynamic tool calling!
 13. peek        Direct scratchpad references via <ref> <0..7> in EXEC and TEXT mode:
                 read persistent locals straight into context (no stack pop/push, not user
                 output; kept across <end> compaction), including multi-slot peeks.

Every example returns (ids, loss_mask) with loss_mask = 0 on prompts and injected observations.
"""
from __future__ import annotations

import math
import random

from .algos import ALGO_FAMILIES, EOS_ID, _AlgoBuilder as _Builder, _digits, _push_const, make_algo_task
from .isa import (
    ACTION_ID, Interpreter, _check_i32, _i32_pow, _i32_sqrt, _trunc_div, _trunc_rem,
    make_probe_oracle,
)

A = ACTION_ID
FAMILIES = [
    "expr", "div_err", "sort2", "clamp", "iris", "adapt",
    "search", "word", "verbal", "chain_exec", "imperative", "dyn_tool",
    "peek",
]
FAMILY_WEIGHTS = [0.1395, 0.0558, 0.0465, 0.0465, 0.0465, 0.0558, 0.1023, 0.1116, 0.0837, 0.0558, 0.0837, 0.1023, 0.07]

BIN_TOK = {
    "+": A["<i32.add>"], "-": A["<i32.sub>"], "*": A["<i32.mul>"],
    "/": A["<i32.div>"], "%": A["<i32.rem>"], "^": A["<i32.pow>"],
}


def _call_tool(tok, name: str) -> list[int]:
    return [A["<call>"]] + tok.encode(name)
TRAIN_SEARCH_SECRETS = [s for s in range(64) if s % 4 != 1]      # 48 train secrets
OOD_SEARCH_SECRETS = [s for s in range(64) if s % 4 == 1]        # 16 held-out secrets

NAMES = ["Maya", "Leo", "Sam", "Nora", "Eli", "Zoe"]
ITEMS = ["apples", "books", "marbles", "stickers", "pencils", "coins"]
ITEMS2 = ["pens", "cups", "hats", "balls", "cards", "boxes"]

# Dynamic external tool names (96 diverse train names; 'test', 'gizmo', 'zork', 'magic' strictly HELD OUT!)
DYN_TOOL_TRAIN_NAMES = [
    "alpha", "beta", "price", "bonus", "temp", "score", "rate", "tax",
    "val", "sensor", "item", "fee", "cost", "depth", "count", "speed",
    "level", "limit", "base", "delta", "num", "data", "key", "mass",
    "load", "gain", "size", "step", "watt", "volt", "unit", "gold",
    "rest", "best", "west", "nest", "chest", "quest", "guest", "crest",
    "metric", "fabric", "static", "public", "basic", "optic", "sonic", "logic",
    "widget", "budget", "offset", "margin", "factor", "radius", "height", "weight",
    "length", "width", "volume", "energy", "power", "charge", "flux", "pulse",
    "signal", "target", "cursor", "buffer", "cache", "queue", "stack", "index",
    "token", "frame", "block", "chunk", "shard", "layer", "graph", "route",
    "quota", "clock", "timer", "epoch", "phase", "drift", "slope", "grade",
    "scale", "ratio", "yield", "total", "batch", "gauge", "spark", "prime",
]
DYN_TOOL_OOD_NAMES = ["test", "gizmo", "zork", "magic"]
_DYN_FORBIDDEN = frozenset(DYN_TOOL_OOD_NAMES) | frozenset({"double", "inc", "sq", "mix", "probe"})


def _sample_dyn_name(rng: random.Random, pool: list[str], split: str) -> str:
    """Sample a dynamic tool name: 75% dictionary words + 25% random 3..6 letter identifiers
    during training so the 988K model learns general zero-shot <call> induction instead of
    memorizing a closed list (strictly excluding DYN_TOOL_OOD_NAMES and built-in tools)."""
    if split != "train" or rng.random() < 0.75:
        return rng.choice(pool)
    while True:
        cand = "".join(rng.choices("abcdefghijklmnopqrstuvwxyz", k=rng.randrange(3, 7)))
        if cand not in _DYN_FORBIDDEN:
            return cand

NUM_WORDS = [
    ("once", 1), ("one time", 1), ("twice", 2), ("three times", 3), ("four times", 4),
    ("five times", 5), ("six times", 6), ("seven times", 7), ("eight times", 8),
    ("nine times", 9), ("ten times", 10), ("twelve times", 12),
]
CARDINAL_WORDS = [
    ("one", 1), ("two", 2), ("three", 3), ("four", 4), ("five", 5), ("six", 6),
    ("seven", 7), ("eight", 8), ("nine", 9), ("ten", 10), ("eleven", 11), ("twelve", 12),
    ("a pair of", 2), ("half a dozen", 6), ("a dozen", 12), ("twenty", 20),
]
RATE_SUBJECTS = [
    ("the fox", "he"), ("the quick fox", "he"), ("the dog", "he"), ("the cat", "she"),
    ("the frog", "he"), ("a bird", "she"), ("Maya", "she"), ("Leo", "he"),
    ("Sam", "he"), ("Nora", "she"), ("the runner", "she"), ("the rabbit", "he"),
]
RATE_VERBS = [
    ("jumped over", "jump"), ("hopped", "hop"), ("ran", "run"), ("barked", "bark"),
    ("swam", "swim"), ("clapped", "clap"), ("skipped", "skip"), ("exercised", "exercise"),
]
UNIT_RATES = [
    ("per day", "a week", 7, "week"),
    ("per day", "one week", 7, "week"),
    ("a day", "a week", 7, "week"),
    ("per hour", "a day", 24, "day"),
    ("an hour", "a day", 24, "day"),
    ("per minute", "an hour", 60, "hour"),
    ("per month", "a year", 12, "year"),
    ("a month", "a year", 12, "year"),
]
UNIT_CONVERSIONS = [
    ("days", "week", "weeks", 7),
    ("hours", "day", "days", 24),
    ("minutes", "hour", "hours", 60),
    ("seconds", "minute", "minutes", 60),
    ("months", "year", "years", 12),
    ("items", "dozen", "dozen", 12),
    ("shoes", "pair", "pairs", 2),
]


def _rand_int_balanced(rng: random.Random, max_digits: int = 3) -> int:
    d = rng.randint(1, max_digits)
    lo = 0 if d == 1 else 10 ** (d - 1)
    return rng.randrange(lo, 10 ** d)


def _eval_fn(fn: str, x: int) -> int:
    if fn == "double":
        return _check_i32(2 * x)
    if fn == "inc":
        return _check_i32(x + 1)
    if fn == "sq":
        return _check_i32(x * x)
    if fn == "mix":
        return (7 * x + 3) % 97
    raise ValueError(fn)


def _eval_bin(op: str, a: int, b: int) -> int:
    if op == "+":
        return _check_i32(a + b)
    if op == "-":
        return _check_i32(a - b)
    if op == "*":
        return _check_i32(a * b)
    if op == "/":
        return _trunc_div(a, b)
    if op == "%":
        return _trunc_rem(a, b)
    if op == "^":
        return _i32_pow(a, b)
    raise ValueError(op)


def _ws_qa(prompt: str, rng: random.Random) -> str:
    """lm-evaluation-harness style Q/A whitespace variant: blank-line separated (40%) vs single-space."""
    if rng.random() < 0.4 and prompt.endswith("A:"):
        return chr(10) + chr(10) + prompt[:-2].rstrip() + chr(10) + chr(10) + "A:"
    return prompt
# ------------------------------------------------------------------ recursive AST expression compiler
_OP_PREC = {"+": 1, "-": 1, "*": 2, "/": 2, "%": 2, "^": 3}
_TOOL_FNS = ("double", "inc", "sq", "mix")


def _ast_leaf(rng: random.Random, max_digits: int = 2, allow_neg: bool = True):
    """Return an atomic integer AST node dict: {kind, txt, code, val, prec, leaves}."""
    if allow_neg and rng.random() < 0.18:
        v = -rng.randrange(1, 100 if max_digits >= 2 else 10)
    elif max_digits >= 3:
        v = _rand_int_balanced(rng, 3)
    elif max_digits == 2:
        v = rng.randrange(0, 80)
    else:
        v = rng.randrange(0, 15)
    return dict(kind="lit", op=None, txt=str(v), code=_push_const(v), val=v, prec=4, leaves=1)


def _is_heldout_ast(op: str, left: dict, right: dict | None) -> bool:
    """Block the 3 compositional OOD holdout patterns during training:
    mix(a) * b, sq(a - b), and (a + b) * (c - d)."""
    if right is None:  # unary
        return (op == "sq" and left["kind"] == "bin" and left["op"] == "-"
                and left["leaves"] == 2)
    if op == "*":
        if left["kind"] == "fn" and left["op"] == "mix" and left["leaves"] == 1 and right["kind"] == "lit":
            return True
        if (left["kind"] == "bin" and left["op"] == "+" and left["leaves"] == 2
                and right["kind"] == "bin" and right["op"] == "-" and right["leaves"] == 2):
            return True
    return False


def _gen_ast(tok, rng: random.Random, depth: int, budget: int, split: str,
             top_level: bool = False, tight_prob: float = 0.0) -> dict:
    """Recursively build a random valid i32 expression AST of exact target depth (1..5)."""
    if depth <= 0 or budget <= 1:
        return _ast_leaf(rng, max_digits=2)

    # Unary node: sqrt, abs, or built-in tool (double, inc, sq, mix)
    unary_p = 0.24 if depth == 1 else (0.20 if depth <= 3 else 0.14)
    if rng.random() < unary_p:
        for _ in range(16):
            fn = rng.choice(["sqrt", "abs", "double", "inc", "sq", "mix"])
            if fn == "sqrt" and depth == 1:
                a = rng.randrange(0, 32) ** 2 if rng.random() < 0.65 else _rand_int_balanced(rng, 3)
                child = dict(kind="lit", op=None, txt=str(a), code=_push_const(a), val=a, prec=4, leaves=1)
            elif fn == "abs" and depth == 1 and rng.random() < 0.5:
                a = rng.randrange(1, 100)
                child = dict(kind="lit", op=None, txt=f"-{a}", code=_push_const(-a), val=-a, prec=4, leaves=1)
            else:
                child = _gen_ast(tok, rng, depth - 1, budget, split, tight_prob=tight_prob)
            if split == "train" and _is_heldout_ast(fn, child, None):
                continue
            try:
                if fn == "sqrt":
                    if child["val"] < 0:
                        continue
                    val = _i32_sqrt(child["val"])
                    code = child["code"] + [A["<i32.sqrt>"]]
                elif fn == "abs":
                    val = _check_i32(abs(child["val"]))
                    code = child["code"] + [A["<i32.abs>"]]
                else:
                    if fn == "mix" and child["val"] < 0:
                        continue
                    val = _eval_fn(fn, child["val"])
                    code = child["code"] + _call_tool(tok, fn)
                return dict(kind="fn", op=fn, txt=f"{fn}({child['txt']})", code=code,
                            val=val, prec=4, leaves=child["leaves"])
            except (OverflowError, ValueError, ZeroDivisionError):
                continue

    # Binary node: +, -, *, /, %, ^
    op_choices = ["+", "-", "*", "/", "%", "^"]
    op_weights = [0.27, 0.27, 0.26, 0.09, 0.07, 0.04]
    for _ in range(24):
        op = rng.choices(op_choices, weights=op_weights, k=1)[0]
        if depth == 1:
            if op == "^":
                a = rng.randrange(2, 13)
                max_e = min(9, int(math.log(1_000_000, a)))
                b = rng.randrange(0, max_e + 1)
                left = dict(kind="lit", op=None, txt=str(a), code=_push_const(a), val=a, prec=4, leaves=1)
                right = dict(kind="lit", op=None, txt=str(b), code=_push_const(b), val=b, prec=4, leaves=1)
            elif op in ("/", "%"):
                a = rng.randrange(0, 250)
                b = rng.randrange(1, 25)
                left = dict(kind="lit", op=None, txt=str(a), code=_push_const(a), val=a, prec=4, leaves=1)
                right = dict(kind="lit", op=None, txt=str(b), code=_push_const(b), val=b, prec=4, leaves=1)
            else:
                maxd = 3 if (top_level and rng.random() < 0.65) else 2
                left = _ast_leaf(rng, max_digits=maxd)
                right = _ast_leaf(rng, max_digits=maxd)
        else:
            # Allocate depths & leaf budget across left and right subtrees (left-deep, right-deep, or balanced)
            mode = rng.randrange(3)
            if mode == 0:    # left-deep: e.g. ((a + b) * c) - d
                dl = depth - 1
                dr = rng.randrange(0, depth)
            elif mode == 1:  # right-deep: e.g. a + (b * (c - d))
                dl = rng.randrange(0, depth)
                dr = depth - 1
            else:            # balanced: e.g. (a + b) * (c - d)
                dl = depth - 1
                dr = depth - 1
            min_r = 1 if dr == 0 else 2
            max_l = max(1, budget - min_r)
            bl = rng.randint(1 if dl == 0 else min(2, max_l), max_l)
            br = max(1, budget - bl)
            if op == "^":
                # Keep exponent small so deep pow stays inside i32
                left = _gen_ast(tok, rng, min(dl, 2), min(bl, 3), split, tight_prob=tight_prob)
                e = rng.randrange(0, 5)
                right = dict(kind="lit", op=None, txt=str(e), code=_push_const(e), val=e, prec=4, leaves=1)
            else:
                left = _gen_ast(tok, rng, dl, bl, split, tight_prob=tight_prob)
                right = _gen_ast(tok, rng, dr, br, split, tight_prob=tight_prob)

        if split == "train" and _is_heldout_ast(op, left, right):
            continue
        try:
            if op in ("/", "%") and right["val"] == 0:
                continue
            val = _eval_bin(op, left["val"], right["val"])
        except (OverflowError, ValueError, ZeroDivisionError):
            continue

        prec = _OP_PREC[op]
        lt, rt = left["txt"], right["txt"]
        need_lp = (left["prec"] < prec) or (op == "^" and (left["prec"] <= prec or lt.startswith("-")))
        need_rp = (right["prec"] <= prec) or (op == "^" and rt.startswith("-"))
        if need_lp or (left["prec"] < 4 and rng.random() < 0.22):
            lt = f"({lt})"
        if need_rp or (right["prec"] < 4 and rng.random() < 0.22):
            rt = f"({rt})"

        tight = (rng.random() < tight_prob) and not (op == "-" and rt.startswith("-"))
        txt = f"{lt}{op}{rt}" if tight else f"{lt} {op} {rt}"
        code = left["code"] + right["code"] + [BIN_TOK[op]]
        return dict(kind="bin", op=op, txt=txt, code=code, val=val, prec=prec,
                    leaves=left["leaves"] + right["leaves"])

    # Safe fallback (depth 1 addition)
    left = _ast_leaf(rng, max_digits=2, allow_neg=False)
    right = _ast_leaf(rng, max_digits=2, allow_neg=False)
    return dict(kind="bin", op="+", txt=f"{left['txt']} + {right['txt']}",
                code=left["code"] + right["code"] + [BIN_TOK["+"]],
                val=left["val"] + right["val"], prec=1, leaves=2)


def _make_multistep4(rng: random.Random):
    """BBH-style 2-sided 4-term precedence chain: ((s1) op (s2))."""
    def _side():
        nums = [rng.choice([-1, 1]) * rng.randrange(0, 10) for _ in range(4)]
        ops = [rng.choice(["+", "-", "*"]) for _ in range(3)]
        txt = str(nums[0])
        terms = [(1, [nums[0]])]
        for i, o in enumerate(ops):
            txt += f" {o} {nums[i + 1]}"
            if o == "*":
                terms[-1][1].append(nums[i + 1])
            else:
                terms.append((1 if o == "+" else -1, [nums[i + 1]]))
        return txt, terms

    def _emit(terms):
        code = []
        for ti, (sign, fac) in enumerate(terms):
            for fi, f in enumerate(fac):
                code += _push_const(f)
                if fi > 0:
                    code.append(A["<i32.mul>"])
            if ti > 0:
                code.append(A["<i32.add>"] if sign > 0 else A["<i32.sub>"])
        return code

    def _val(terms):
        v = 0
        for sign, fac in terms:
            p_ = 1
            for f in fac:
                p_ *= f
            v += sign * p_
        return v

    lt, lterms = _side()
    rt, rterms = _side()
    op = rng.choice(["+", "-", "*"])
    txt = f"(({lt}) {op} ({rt}))"
    lv, rv = _val(lterms), _val(rterms)
    val = {"+": lv + rv, "-": lv - rv, "*": lv * rv}[op]
    return txt, _emit(lterms) + _emit(rterms) + [BIN_TOK[op]], _check_i32(val)


def _make_expr_node(tok, rng: random.Random, split: str):
    """Generate a random expression (90% recursive AST of depth 1..5, 10% 8-term flat precedence chain)."""
    if rng.random() < 0.10:
        return _make_multistep4(rng)
    depth = rng.choices([1, 2, 3, 4, 5], weights=[0.20, 0.24, 0.24, 0.20, 0.12], k=1)[0]
    budget = rng.randint(max(2, depth), min(8, depth + 4))
    tight_prob = 0.25 if rng.random() < 0.22 else 0.0
    node = _gen_ast(tok, rng, depth, budget, split, top_level=True, tight_prob=tight_prob)
    txt = f"({node['txt']})" if (node["prec"] < 4 and rng.random() < 0.08) else node["txt"]
    return txt, node["code"], node["val"]


def make_task(tok, rng: random.Random, fam: str | None = None, split: str = "train",
              secret: int | None = None) -> dict:
    if fam is None:
        fam = rng.choices(FAMILIES, weights=FAMILY_WEIGHTS, k=1)[0]
    if fam in ALGO_FAMILIES:
        return make_algo_task(tok, rng, fam, split=split)

    EX, END, PRINT = A["<exec>"], A["<end>"], A["<print>"]
    GET, SET, DUP, SWAP, CALL = A["<local.get>"], A["<local.set>"], A["<dup>"], A["<swap>"], A["<call>"]
    REF = A["<ref>"]
    LT, IF, ELSE = A["<i32.lt>"], A["<if>"], A["<else>"]

    b = _Builder(tok)
    tools = None
    faults: list[str] = []
    expect_text: str | None = None
    expect_obs: list[str] | None = None

    if fam == "expr":
        txt, code, val = _make_expr_node(tok, rng, split)
        prompt = f"expr: {txt} =>" if rng.random() < 0.88 else f"expr: {txt}"
        b.prompt(prompt).emit([EX] + code + [PRINT]).obs(f"={val};").emit([END])
        target = [val]

    elif fam == "div_err":
        mode = rng.randrange(5)
        if mode == 0:
            op = rng.choice(["/", "%"])
            a = rng.randrange(0, 200)
            prompt = f"expr: {a} {op} 0 =>"
            code = _push_const(a) + _push_const(0) + [BIN_TOK[op]]
            b.prompt(prompt).emit([EX] + code).obs("=ERR:div0;").emit([END])
            target, faults = [], ["div0"]
        elif mode == 1:
            op = rng.choice(["/", "%"])
            a, c = rng.randrange(0, 200), rng.randrange(1, 30)
            prompt = f"expr: {a} {op} ({c} - {c}) =>"
            code = _push_const(a) + _push_const(c) + _push_const(c) + [A["<i32.sub>"], BIN_TOK[op]]
            b.prompt(prompt).emit([EX] + code).obs("=ERR:div0;").emit([END])
            target, faults = [], ["div0"]
        elif mode == 2:
            a = rng.randrange(220, 999)
            if rng.random() < 0.5:
                prompt = f"expr: sq(sq({a})) =>"
                code = _push_const(a) + _call_tool(tok, "sq") + _call_tool(tok, "sq")
                b.prompt(prompt).emit([EX] + code).obs("=ERR:ovf;").emit([END])
                target, faults = [], ["ovf"]
            else:
                prompt = f"Q: What is sq(sq({a}))? A:"
                code = _push_const(a) + _call_tool(tok, "sq") + _call_tool(tok, "sq")
                b.prompt(prompt).emit_text(" Compute ").emit([EX] + code).obs("=ERR:ovf;").emit([END]).emit_text(" Overflow error.")
                target, faults, expect_text = [], ["ovf"], "Overflow error."
        elif mode == 3:
            a = rng.randrange(2, 10)
            e = rng.randrange(32, 60)
            prompt = f"expr: {a} ^ {e} =>"
            code = _push_const(a) + _push_const(e) + [A["<i32.pow>"]]
            b.prompt(prompt).emit([EX] + code).obs("=ERR:ovf;").emit([END])
            target, faults = [], ["ovf"]
        else:
            a = rng.randrange(1, 100)
            if rng.random() < 0.5:
                prompt = f"expr: sqrt(-{a}) =>"
                code = _push_const(-a) + [A["<i32.sqrt>"]]
                b.prompt(prompt).emit([EX] + code).obs("=ERR:neg;").emit([END])
                target, faults = [], ["neg"]
            else:
                prompt = f"compute the root of -{a}"
                code = _push_const(-a) + [A["<i32.sqrt>"]]
                b.prompt(prompt).emit_text(" ").emit([EX] + code).obs("=ERR:neg;").emit([END]).emit_text(" Negative input error.")
                target, faults, expect_text = [], ["neg"], "Negative input error."

    elif fam == "sort2":
        x, y = rng.randrange(0, 100), rng.randrange(0, 100)
        lo, hi = min(x, y), max(x, y)
        prompt = f"sort2: {x} {y} =>"
        b.prompt(prompt).emit(
            [EX]
            + _push_const(x) + [SET] + _digits(0)
            + _push_const(y) + [SET] + _digits(1)
            + [GET] + _digits(0) + [GET] + _digits(1) + [LT, IF]
            + [GET] + _digits(0) + [SET] + _digits(2)
            + [GET] + _digits(1) + [SET] + _digits(3)
            + [ELSE]
            + [GET] + _digits(1) + [SET] + _digits(2)
            + [GET] + _digits(0) + [SET] + _digits(3)
            + [END, GET] + _digits(2) + [PRINT]
        ).obs(f"={lo};").emit([GET] + _digits(3) + [PRINT]).obs(f"={hi};").emit([END])
        target = [lo, hi]

    elif fam == "clamp":
        lo = rng.randrange(0, 60)
        hi = rng.randrange(lo, 100)
        x = rng.randrange(0, 100)
        val = lo if x < lo else (hi if x > hi else x)
        prompt = f"clamp: {x} {lo} {hi} =>"
        b.prompt(prompt).emit(
            [EX]
            + _push_const(x) + [SET] + _digits(0)
            + _push_const(lo) + [SET] + _digits(1)
            + _push_const(hi) + [SET] + _digits(2)
            + [GET] + _digits(0) + [GET] + _digits(1) + [LT, IF]
            + [GET] + _digits(1) + [SET] + _digits(3)
            + [ELSE]
            + [GET] + _digits(2) + [GET] + _digits(0) + [LT, IF]
            + [GET] + _digits(2) + [SET] + _digits(3)
            + [ELSE]
            + [GET] + _digits(0) + [SET] + _digits(3)
            + [END, END, GET] + _digits(3) + [PRINT]
        ).obs(f"={val};").emit([END])
        target = [val]

    elif fam == "iris":
        sl, sw = rng.randrange(40, 80), rng.randrange(20, 46)
        pl, pw = rng.randrange(5, 71), rng.randrange(1, 27)
        cls = 0 if pl < 25 else (1 if pw < 17 else 2)
        prompt = f"iris: {sl} {sw} {pl} {pw} =>"
        b.prompt(prompt).emit(
            [EX]
            + _push_const(pl) + [SET] + _digits(2)
            + _push_const(pw) + [SET] + _digits(3)
            + [GET] + _digits(2) + _push_const(25) + [LT, IF]
            + _push_const(0) + [SET] + _digits(4)
            + [ELSE]
            + [GET] + _digits(3) + _push_const(17) + [LT, IF]
            + _push_const(1) + [SET] + _digits(4)
            + [ELSE]
            + _push_const(2) + [SET] + _digits(4)
            + [END, END, GET] + _digits(4) + [PRINT]
        ).obs(f"={cls};").emit([END])
        target = [cls]

    elif fam == "adapt":
        fn = rng.choice(["mix", "sq"])
        a = rng.randrange(0, 100) if fn == "mix" else _rand_int_balanced(rng, 3)
        c = _rand_int_balanced(rng, 2)
        op = rng.choice(["+", "-", "*"])
        v = _eval_fn(fn, a)
        v2 = _eval_bin(op, v, c)
        prompt = f"adapt: {fn}({a}) {op} {c} =>"
        b.prompt(prompt).emit(
            [EX] + _push_const(a) + _call_tool(tok, fn) + [DUP, PRINT]
        ).obs(f"={v};").emit(
            _push_const(c) + [BIN_TOK[op], PRINT]
        ).obs(f"={v2};").emit([END])
        target = [v, v2]

    elif fam == "search":
        if secret is None:
            pool = TRAIN_SEARCH_SECRETS if split == "train" else OOD_SEARCH_SECRETS
            secret = rng.choice(pool)
        prompt = "search: 0..63 =>"
        b.prompt(prompt).emit([EX])
        lo, hi = 0, 63
        first = True
        while lo <= hi:
            mid = (lo + hi) // 2
            res = 0 if mid < secret else (1 if mid == secret else 2)
            prefix = [] if first else [A["<drop>"]]
            first = False
            b.emit(prefix + _push_const(mid) + [DUP] + _call_tool(tok, "probe") + [A["<observe>"]]).obs(f"={res};")
            if res == 1:
                break
            elif res == 0:
                lo = mid + 1
            else:
                hi = mid - 1
        b.emit([PRINT]).obs(f"={secret};").emit([END])
        target = [secret]
        tools = {"probe": make_probe_oracle(secret)}

    elif fam == "word":
        tpl = rng.randrange(8)
        name = rng.choice(NAMES)
        item = rng.choice(ITEMS)
        if tpl == 0:
            x, y = rng.randrange(2, 30), rng.randrange(2, 40)
            z = rng.randrange(1, min(50, x * y))
            val = x * y - z
            prompt = f"Q: {name} has {x} boxes of {y} {item} and gives away {z}. How many left? A:"
            code = _push_const(x) + _push_const(y) + [A["<i32.mul>"]] + _push_const(z) + [A["<i32.sub>"], PRINT]
            b.prompt(_ws_qa(prompt, rng)).emit_text(" Compute ").emit([EX] + code).obs(f"={val};").emit([END]).emit_text(f" {val} {item} left.")
            target, expect_text = [val], f"{val} {item} left."
        elif tpl == 1:
            x, y, z = rng.randrange(1, 40), rng.randrange(1, 40), rng.randrange(2, 30)
            val = (x + y) * z
            prompt = f"Q: {name} buys {x} and {y} {item} at {z} each. Total cost? A:"
            code = _push_const(x) + _push_const(y) + [A["<i32.add>"]] + _push_const(z) + [A["<i32.mul>"], PRINT]
            b.prompt(_ws_qa(prompt, rng)).emit_text(" Compute ").emit([EX] + code).obs(f"={val};").emit([END]).emit_text(f" Total cost is {val}.")
            target, expect_text = [val], f"Total cost is {val}."
        elif tpl == 2:
            x = rng.randrange(5, 150)
            y = 0 if rng.random() < 0.25 else rng.randrange(1, 15)
            prompt = f"Q: Share {x} {item} among {y} friends. How many each? A:"
            if y == 0:
                code = _push_const(x) + _push_const(0) + [A["<i32.div>"]]
                b.prompt(_ws_qa(prompt, rng)).emit_text(" Compute ").emit([EX] + code).obs("=ERR:div0;").emit([END]).emit_text(" Cannot divide by zero.")
                target, faults, expect_text = [], ["div0"], "Cannot divide by zero."
            else:
                val = _trunc_div(x, y)
                code = _push_const(x) + _push_const(y) + [A["<i32.div>"], PRINT]
                b.prompt(_ws_qa(prompt, rng)).emit_text(" Compute ").emit([EX] + code).obs(f"={val};").emit([END]).emit_text(f" Each gets {val}.")
                target, expect_text = [val], f"Each gets {val}."
        elif tpl == 3:
            x, y = rng.randrange(10, 200), rng.randrange(2, 15)
            val = _trunc_rem(x, y)
            prompt = f"Q: Pack {x} {item} in groups of {y}. Left over? A:"
            code = _push_const(x) + _push_const(y) + [A["<i32.rem>"], PRINT]
            b.prompt(_ws_qa(prompt, rng)).emit_text(" Compute ").emit([EX] + code).obs(f"={val};").emit([END]).emit_text(f" {val} left over.")
            target, expect_text = [val], f"{val} left over."
        elif tpl == 4:
            op_word, op_sym = rng.choice([("plus", "+"), ("minus", "-"), ("times", "*")])
            maxd = 4 if op_sym == "*" else 5          # 4-5 digit + / -, 4 digit x (stays inside i32)
            x, y = _rand_int_balanced(rng, maxd), _rand_int_balanced(rng, maxd)
            val = _eval_bin(op_sym, x, y)
            prompt = f"Q: What is {x} {op_word} {y}? A:"
            code = _push_const(x) + _push_const(y) + [BIN_TOK[op_sym], PRINT]
            b.prompt(_ws_qa(prompt, rng)).emit_text(" Compute ").emit([EX] + code).obs(f"={val};").emit([END]).emit_text(f" The answer is {val}.")
            target, expect_text = [val], f"The answer is {val}."
        elif tpl == 5:
            x, y = rng.randrange(0, 50), rng.randrange(1, 80)
            val = x - y
            prompt = f"Q: Start at {x} and drop by {y}. New value? A:"
            code = _push_const(x) + _push_const(y) + [A["<i32.sub>"], PRINT]
            b.prompt(_ws_qa(prompt, rng)).emit_text(" Compute ").emit([EX] + code).obs(f"={val};").emit([END]).emit_text(f" New value is {val}.")
            target, expect_text = [val], f"New value is {val}."
        elif tpl == 6:
            x, y = _rand_int_balanced(rng, 3), _rand_int_balanced(rng, 3)
            val = max(x, y)
            prompt = f"Q: Which is bigger, {x} or {y}? A:"
            code = (
                _push_const(x) + [SET] + _digits(0)
                + _push_const(y) + [SET] + _digits(1)
                + [GET] + _digits(0) + [GET] + _digits(1) + [LT, IF]
                + [GET] + _digits(1) + [ELSE] + [GET] + _digits(0) + [END, PRINT]
            )
            b.prompt(_ws_qa(prompt, rng)).emit_text(" Compute ").emit([EX] + code).obs(f"={val};").emit([END]).emit_text(f" {val} is bigger.")
            target, expect_text = [val], f"{val} is bigger."
        else:  # tpl == 7: parenthesised three-operation arithmetic  "(9 + 8) * 2"
            a, b_, c = (rng.randrange(0, 10) if rng.random() < 0.8 else rng.randrange(0, 100) for _ in range(3))
            op1, op2 = rng.choice(["+", "-", "*"]), rng.choice(["+", "-", "*"])
            v1 = _eval_bin(op1, a, b_)
            val = _eval_bin(op2, v1, c)
            prompt = f"Q: What is ({a} {op1} {b_}) {op2} {c}? A:"
            code = _push_const(a) + _push_const(b_) + [BIN_TOK[op1]] + _push_const(c) + [BIN_TOK[op2], PRINT]
            b.prompt(_ws_qa(prompt, rng)).emit_text(" Compute ").emit([EX] + code).obs(f"={val};").emit([END]).emit_text(f" The answer is {val}.")
            target, expect_text = [val], f"The answer is {val}."

    elif fam == "verbal":
        tpl = rng.randrange(4)
        if tpl == 0:
            subj, pron = rng.choice(RATE_SUBJECTS)
            v_past, v_base = rng.choice(RATE_VERBS)
            while True:
                if rng.random() < 0.8:
                    r_txt, r_val = rng.choice(NUM_WORDS)
                else:
                    r_val = rng.randrange(2, 15)
                    r_txt = f"{r_val} times"
                per_u, period_txt, mult, p_tag = rng.choice(UNIT_RATES)
                if split == "train" and r_txt == "twice" and p_tag == "week":
                    continue
                break
            val = r_val * mult
            q_tail = rng.choice([
                f"how many times did {pron} {v_base} in {period_txt}?",
                f"how many times in {period_txt}?",
                f"how many times total in {period_txt}?",
            ])
            prompt = f"Q: {subj} {v_past} {r_txt} {per_u}, {q_tail} A:"
            code = _push_const(r_val) + _push_const(mult) + [A["<i32.mul>"], PRINT]
            b.prompt(prompt).emit_text(" Compute ").emit([EX] + code).obs(f"={val};").emit([END]).emit_text(f" The answer is {val}.")
            target, expect_text = [val], f"The answer is {val}."
        elif tpl == 1:
            subj, pron = rng.choice(RATE_SUBJECTS)
            v_past, v_base = rng.choice(RATE_VERBS)
            while True:
                if rng.random() < 0.7:
                    r_txt, r_val = rng.choice(NUM_WORDS)
                else:
                    r_val = rng.randrange(2, 12)
                    r_txt = f"{r_val} times"
                if split == "train" and r_txt == "twice":
                    continue
                break
            if rng.random() < 0.5:
                n_txt, n_val = rng.choice(CARDINAL_WORDS[:10])
            else:
                n_val = rng.randrange(2, 10)
                n_txt = str(n_val)
            val = r_val * n_val * 7
            prompt = f"Q: {subj} {v_past} {r_txt} per day, how many times in {n_txt} weeks? A:"
            code = _push_const(r_val) + _push_const(n_val) + [A["<i32.mul>"]] + _push_const(7) + [A["<i32.mul>"], PRINT]
            b.prompt(prompt).emit_text(" Compute ").emit([EX] + code).obs(f"={val};").emit([END]).emit_text(f" The answer is {val}.")
            target, expect_text = [val], f"The answer is {val}."
        elif tpl == 2:
            small_u, big_sg, big_pl, mult = rng.choice(UNIT_CONVERSIONS)
            if rng.random() < 0.65:
                n_txt, n_val = rng.choice(CARDINAL_WORDS)
            else:
                n_val = rng.randrange(1, 20)
                n_txt = str(n_val)
            u_word = big_sg if n_val == 1 else big_pl
            val = n_val * mult
            prompt = f"Q: How many {small_u} in {n_txt} {u_word}? A:"
            code = _push_const(n_val) + _push_const(mult) + [A["<i32.mul>"], PRINT]
            b.prompt(prompt).emit_text(" Compute ").emit([EX] + code).obs(f"={val};").emit([END]).emit_text(f" The answer is {val}.")
            target, expect_text = [val], f"The answer is {val}."
        else:
            w1, v1 = rng.choice(CARDINAL_WORDS)
            w2, v2 = rng.choice(CARDINAL_WORDS)
            op_word, op_sym = rng.choice([("plus", "+"), ("minus", "-"), ("times", "*")])
            val = _eval_bin(op_sym, v1, v2)
            prompt = f"Q: What is {w1} {op_word} {w2}? A:"
            code = _push_const(v1) + _push_const(v2) + [BIN_TOK[op_sym], PRINT]
            b.prompt(prompt).emit_text(" Compute ").emit([EX] + code).obs(f"={val};").emit([END]).emit_text(f" The answer is {val}.")
            target, expect_text = [val], f"The answer is {val}."

    elif fam == "chain_exec":
        name = rng.choice(NAMES)
        it1, it2 = rng.choice(ITEMS), rng.choice(ITEMS2)
        n1, p1 = rng.randrange(2, 25), rng.randrange(2, 30)
        n2, p2 = rng.randrange(2, 25), rng.randrange(2, 30)
        sub1 = n1 * p1
        total = sub1 + n2 * p2
        prompt = f"Q: {name} buys {n1} {it1} at {p1} each and {n2} {it2} at {p2} each. Total cost? A:"
        code1 = _push_const(n1) + _push_const(p1) + [A["<i32.mul>"], DUP, SET] + _digits(0) + [PRINT]
        code2 = _push_const(n2) + _push_const(p2) + [A["<i32.mul>"], GET] + _digits(0) + [A["<i32.add>"], PRINT]
        (b.prompt(prompt)
          .emit_text(" First ")
          .emit([EX] + code1).obs(f"={sub1};").emit([END])
          .emit_text(f" {sub1}. Next ")
          .emit([EX] + code2).obs(f"={total};").emit([END])
          .emit_text(f" Total is {total}."))
        target = [sub1, total]
        expect_text = f"Total is {total}."

    elif fam == "imperative":
        # Bare imperative English commands WITHOUT Q:/A: or expr:
        tpl = rng.randrange(5)
        lead = rng.choice(["compute", "calculate", "find", "what is"])
        if tpl == 0:  # square root ('compute the root of 4')
            a = rng.randrange(0, 32) ** 2 if rng.random() < 0.65 else _rand_int_balanced(rng, 3)
            val = _i32_sqrt(a)
            phr = rng.choice([
                f"{lead} the root of {a}",
                f"{lead} the square root of {a}",
                f"{lead} sqrt({a})",
            ])
            prompt = phr
            code = _push_const(a) + [A["<i32.sqrt>"], PRINT]
            b.prompt(prompt).emit_text(" ").emit([EX] + code).obs(f"={val};").emit([END]).emit_text(f" The answer is {val}.")
            target, expect_text = [val], f"The answer is {val}."
        elif tpl == 1:  # power ('compute 2 to the power of 10')
            a = rng.randrange(2, 13)
            max_e = min(10, int(math.log(1_000_000, a)))
            e = rng.randrange(0, max_e + 1)
            val = _i32_pow(a, e)
            prompt = rng.choice([
                f"{lead} {a} to the power of {e}",
                f"{lead} {a} ^ {e}",
            ])
            code = _push_const(a) + _push_const(e) + [A["<i32.pow>"], PRINT]
            b.prompt(prompt).emit_text(" ").emit([EX] + code).obs(f"={val};").emit([END]).emit_text(f" The answer is {val}.")
            target, expect_text = [val], f"The answer is {val}."
        elif tpl == 2:  # absolute value & distance
            if rng.random() < 0.5:
                a = rng.randrange(1, 200)
                val = a
                prompt = rng.choice([f"{lead} the absolute value of -{a}", f"{lead} abs(-{a})"])
                code = _push_const(-a) + [A["<i32.abs>"], PRINT]
            else:
                x, y = _rand_int_balanced(rng, 3), _rand_int_balanced(rng, 3)
                val = abs(x - y)
                prompt = f"{lead} the distance between {x} and {y}"
                code = _push_const(x) + _push_const(y) + [A["<i32.sub>"], A["<i32.abs>"], PRINT]
            b.prompt(prompt).emit_text(" ").emit([EX] + code).obs(f"={val};").emit([END]).emit_text(f" The answer is {val}.")
            target, expect_text = [val], f"The answer is {val}."
        elif tpl == 3:  # reverse subtraction using <swap> ('subtract 7 from 25')
            x, y = _rand_int_balanced(rng, 3), _rand_int_balanced(rng, 3)
            val = y - x
            prompt = rng.choice([f"subtract {x} from {y}", f"compute subtract {x} from {y}"])
            code = _push_const(x) + _push_const(y) + [SWAP, A["<i32.sub>"], PRINT]
            b.prompt(prompt).emit_text(" ").emit([EX] + code).obs(f"={val};").emit([END]).emit_text(f" The answer is {val}.")
            target, expect_text = [val], f"The answer is {val}."
        else:  # general bare arithmetic ('compute 837 * 946', 'calculate 12 plus 34')
            x, y = _rand_int_balanced(rng, 3), _rand_int_balanced(rng, 3)
            op_txt, op_sym = rng.choice([("+", "+"), ("-", "-"), ("*", "*"), ("plus", "+"), ("minus", "-"), ("times", "*")])
            val = _eval_bin(op_sym, x, y)
            prompt = f"{lead} {x} {op_txt} {y}"
            code = _push_const(x) + _push_const(y) + [BIN_TOK[op_sym], PRINT]
            b.prompt(prompt).emit_text(" ").emit([EX] + code).obs(f"={val};").emit([END]).emit_text(f" The answer is {val}.")
            target, expect_text = [val], f"The answer is {val}."

    elif fam == "peek":
        tpl = rng.randrange(4)
        if tpl == 0:
            a, c = rng.randrange(0, 100), rng.randrange(0, 100)
            op_sym = rng.choice(["+", "-", "*"])
            val = _eval_bin(op_sym, a, c)
            prompt = f"peek: {a} {op_sym} {c} =>"
            b.prompt(prompt).emit(
                [EX] + _push_const(a) + _push_const(c) + [BIN_TOK[op_sym], SET] + _digits(0)
                + [REF] + _digits(0)
            ).obs(f"={val};").emit([END]).emit_text(f" It is {val}.")
            target, expect_text, expect_obs = [], f"It is {val}.", [f"={val};"]
        elif tpl == 1:
            a, c = rng.randrange(0, 100), rng.randrange(0, 100)
            prompt = f"peek: {a} {c} =>"
            b.prompt(prompt).emit(
                [EX] + _push_const(a) + [SET] + _digits(0)
                + _push_const(c) + [SET] + _digits(1)
                + [REF] + _digits(0)
            ).obs(f"={a};").emit(
                [REF] + _digits(1)
            ).obs(f"={c};").emit([END]).emit_text(f" Values are {a} and {c}.")
            target, expect_text, expect_obs = [], f"Values are {a} and {c}.", [f"={a};", f"={c};"]
        elif tpl == 2:
            a = rng.randrange(0, 100)
            prompt = f"recall: {a} =>"
            b.prompt(prompt).emit(
                [EX] + _push_const(a) + [SET] + _digits(0) + [END]
            ).emit([REF] + _digits(0)).obs(f"={a};").emit_text(f" It is {a}.")
            target, expect_text, expect_obs = [], f"It is {a}.", [f"={a};"]
        else:
            a, c = rng.randrange(0, 100), rng.randrange(0, 100)
            val = a + c
            prompt = f"sum: {a} {c} =>"
            b.prompt(prompt).emit(
                [EX] + _push_const(a) + [SET] + _digits(0)
                + _push_const(c) + [SET] + _digits(1)
                + [REF] + _digits(0)
            ).obs(f"={a};").emit(
                [REF] + _digits(1)
            ).obs(f"={c};").emit([END]).emit_text(" Add them. ").emit(
                [EX] + [GET] + _digits(0) + [GET] + _digits(1) + [A["<i32.add>"], PRINT]
            ).obs(f"={val};").emit([END]).emit_text(f" Total is {val}.")
            target, expect_text, expect_obs = [val], f"Total is {val}.", [f"={a};", f"={c};", f"={val};"]

    else:  # dyn_tool: prompt-declared dynamic external tools via <call>name
        pool = DYN_TOOL_TRAIN_NAMES if split == "train" else DYN_TOOL_OOD_NAMES
        tpl = rng.randrange(7)
        sep = rng.choice(["", " "])
        if tpl in (0, 1):  # single 0-arg tool + arithmetic/math (incl. user's exact format!)
            tname = _sample_dyn_name(rng, pool, split)
            tval = rng.randrange(-30, 120)
            t_ids = tok.encode(tname)
            desc = rng.choice([
                f"this function is called when a {tname} value is requested",
                f"returns the {tname} value",
                f"returns the current {tname}",
                f"fetches the {tname} value",
            ])
            op_kind = rng.randrange(4)
            if op_kind == 0:
                k = _rand_int_balanced(rng, 2)
                val = tval + k
                add_w = rng.choice(["add", "add", "ad"])
                req = rng.choice([
                    f"{add_w} {k} to the {tname} value",
                    f"{add_w} {k} to {tname}",
                    f"what is the {tname} value plus {k}",
                ])
                code = [CALL] + t_ids + _push_const(k) + [A["<i32.add>"], PRINT]
            elif op_kind == 1:
                k = _rand_int_balanced(rng, 2)
                val = tval - k
                req = rng.choice([f"subtract {k} from the {tname} value", f"compute {tname} minus {k}"])
                code = [CALL] + t_ids + _push_const(k) + [A["<i32.sub>"], PRINT]
            elif op_kind == 2:
                k = rng.randrange(2, 15)
                val = tval * k
                req = rng.choice([f"multiply the {tname} value by {k}", f"compute {tname} times {k}"])
                code = [CALL] + t_ids + _push_const(k) + [A["<i32.mul>"], PRINT]
            else:
                tval = rng.randrange(0, 25) ** 2
                val = _i32_sqrt(tval)
                req = f"compute the root of the {tname} value"
                code = [CALL] + t_ids + [A["<i32.sqrt>"], PRINT]
            prompt = f"<call:{tname}>{desc}</call>{sep}{req}"
            b.prompt(prompt).emit_text(" ").emit([EX] + code).obs(f"={val};").emit([END]).emit_text(f" The answer is {val}.")
            target, expect_text = [val], f"The answer is {val}."
            tools = {tname: (lambda v=tval: v)}
        elif tpl in (2, 3):  # two 0-arg tools combined
            n1 = _sample_dyn_name(rng, pool, split)
            n2 = _sample_dyn_name(rng, pool, split)
            while n2 == n1:
                n2 = _sample_dyn_name(rng, pool, split)
            v1, v2 = rng.randrange(1, 100), rng.randrange(1, 100)
            op_w, op_s = rng.choice([("add", "+"), ("multiply", "*")])
            val = _eval_bin(op_s, v1, v2)
            prompt = (f"<call:{n1}>returns the {n1} value</call>"
                      f"<call:{n2}>returns the {n2} value</call>{sep}"
                      f"{op_w} the {n1} value and the {n2} value")
            code = [CALL] + tok.encode(n1) + [CALL] + tok.encode(n2) + [BIN_TOK[op_s], PRINT]
            b.prompt(prompt).emit_text(" ").emit([EX] + code).obs(f"={val};").emit([END]).emit_text(f" The answer is {val}.")
            target, expect_text = [val], f"The answer is {val}."
            tools = {n1: (lambda v=v1: v), n2: (lambda v=v2: v)}
        elif tpl == 4:  # distractor tool: 2 declared, only 1 requested!
            n1 = _sample_dyn_name(rng, pool, split)
            n2 = _sample_dyn_name(rng, pool, split)
            while n2 == n1:
                n2 = _sample_dyn_name(rng, pool, split)
            v1, v2 = rng.randrange(1, 100), rng.randrange(1, 100)
            k = rng.randrange(1, 30)
            pick_first = rng.random() < 0.5
            chosen, cval = (n1, v1) if pick_first else (n2, v2)
            val = cval + k
            prompt = (f"<call:{n1}>returns the {n1} value</call>"
                      f"<call:{n2}>returns the {n2} value</call>{sep}"
                      f"add {k} to the {chosen} value")
            code = [CALL] + tok.encode(chosen) + _push_const(k) + [A["<i32.add>"], PRINT]
            b.prompt(prompt).emit_text(" ").emit([EX] + code).obs(f"={val};").emit([END]).emit_text(f" The answer is {val}.")
            target, expect_text = [val], f"The answer is {val}."
            tools = {n1: (lambda v=v1: v), n2: (lambda v=v2: v)}
        elif tpl == 5:  # 1-arg dynamic external tool!
            tname = _sample_dyn_name(rng, pool, split)
            x = rng.randrange(1, 60)
            k = rng.randrange(1, 30)
            fn = lambda z: 3 * z + 2
            val = fn(x) + k
            prompt = f"<call:{tname}>computes {tname} on x</call>{sep}compute {tname} of {x} plus {k}"
            code = _push_const(x) + [CALL] + tok.encode(tname) + _push_const(k) + [A["<i32.add>"], PRINT]
            b.prompt(prompt).emit_text(" ").emit([EX] + code).obs(f"={val};").emit([END]).emit_text(f" The answer is {val}.")
            target, expect_text = [val], f"The answer is {val}."
            tools = {tname: fn}
        else:  # tpl == 6: BFCL-style: one declared compound tool + a natural-language request -> call that tool
            verbs = ["calculate", "compute", "find", "get", "check", "solve", "analyze", "measure", "convert", "estimate"]
            nouns = ["area", "price", "total", "average", "score", "length", "volume", "rate", "distance", "density"]
            doms = ["math", "geo", "hotel", "bank", "weather", "shop", "finance", "tax", "trip", "fit"]
            tname = rng.choice([
                f"{rng.choice(verbs)}_{rng.choice(nouns)}",
                f"{rng.choice(doms)}_{rng.choice(verbs)}_{rng.choice(nouns)}",
                f"{rng.choice(doms)}.{rng.choice(verbs)}_{rng.choice(nouns)}",
                f"{rng.choice(nouns)}_{rng.choice(verbs)}",
            ])
            tv = rng.randrange(0, 100)
            v0, n0 = rng.choice(verbs), rng.choice(nouns)
            desc = rng.choice([
                f"{v0.capitalize()} the {n0} for a given input.",
                f"{v0.capitalize()} the {n0} of the given {rng.choice(nouns)}.",
                f"Returns the {n0} for the specified {rng.choice(['value', 'item', 'place', 'case'])}.",
                f"A tool that can {v0} the {n0}.",
            ])
            x, y = rng.randrange(0, 50), rng.randrange(0, 50)
            question = rng.choice([
                f"{v0.capitalize()} the {n0}.",
                f"Find the {n0} of the {rng.choice(nouns)} with {x} units.",
                f"What is the {n0} when x is {x} and y is {y}?",
                f"Can you {v0} the {n0} for {rng.choice(['this', 'the given', 'the following'])} {rng.choice(['input', 'item', 'value', 'case'])}?",
                f"How much is the {n0} for {x} {rng.choice(['items', 'units', 'people', 'dogs'])}?",
                f"Please {v0} the {n0}.",
                f"Use the tool to {v0} the {n0} based on the {rng.choice(['description', 'input', 'data'])}.",
            ])
            prompt = f"<call:{tname}>{desc}</call>{sep}{question}"
            code = [CALL] + tok.encode(tname) + [PRINT]
            b.prompt(prompt).emit_text(" ").emit([EX] + code).obs(f"={tv};").emit([END]).emit_text(f" The answer is {tv}.")
            target, expect_text = [tv], f"The answer is {tv}."
            tools = {tname: (lambda v=tv: v)}

    ids, loss_mask = b.finish()
    return dict(
        fam=fam,
        prompt=prompt,
        target=target,
        faults=faults,
        expect_text=expect_text,
        expect_obs=expect_obs,
        tools=tools,
        prompt_ids=tok.encode(prompt),
        ids=ids,
        loss_mask=loss_mask,
    )


def make_ood_expr_tasks(n_per_pattern: int = 20, seed: int = 999) -> list[dict]:
    rng = random.Random(seed)
    tasks: list[dict] = []
    for _ in range(n_per_pattern):
        a, c = rng.randrange(0, 100), rng.randrange(1, 50)
        val = _eval_fn("mix", a) * c
        tasks.append(dict(fam="ood:mix*b", prompt=f"expr: mix({a}) * {c} =>", target=[val], faults=[], tools=None))
    for _ in range(n_per_pattern):
        a, c = rng.randrange(0, 40), rng.randrange(0, 40)
        val = (a - c) * (a - c)
        tasks.append(dict(fam="ood:sq(a-b)", prompt=f"expr: sq({a} - {c}) =>", target=[val], faults=[], tools=None))
    for _ in range(n_per_pattern):
        a, b, c, d = (rng.randrange(0, 40) for _ in range(4))
        val = (a + b) * (c - d)
        tasks.append(dict(fam="ood:(a+b)*(c-d)", prompt=f"expr: ({a} + {b}) * ({c} - {d}) =>", target=[val], faults=[], tools=None))
    return tasks


def make_ood_verbal_tasks() -> list[dict]:
    return [
        dict(fam="ood:twice+week", prompt="Q: the quick fox jumped over the fence twice per day, how many times did he jump in a week? A:", target=[14], faults=[], expect_text="14"),
        dict(fam="ood:twice+week", prompt="Q: Maya swam twice per day, how many times did she swim in a week? A:", target=[14], faults=[], expect_text="14"),
        dict(fam="ood:twice+week", prompt="Q: the dog barked twice a day, how many times in a week? A:", target=[14], faults=[], expect_text="14"),
        dict(fam="ood:twice+week", prompt="Q: Leo ran twice per day, how many times in 3 weeks? A:", target=[42], faults=[], expect_text="42"),
        dict(fam="ood:twice+week", prompt="Q: a bird hopped twice per day, how many times in four weeks? A:", target=[56], faults=[], expect_text="56"),
    ]


def make_ood_dyntool_tasks() -> list[dict]:
    """Held-out dynamic external tool names ('test', 'gizmo', 'zork', 'magic') NEVER seen in training!"""
    return [
        dict(
            fam="ood:dyn_tool",
            prompt="<call:test>this function is called when a test value is requested</call> add 4 to the test value",
            target=[14], faults=[], expect_text="14", tools={"test": lambda: 10},
        ),
        dict(
            fam="ood:dyn_tool",
            prompt="<call:gizmo>returns the gizmo value</call> multiply the gizmo value by 6",
            target=[42], faults=[], expect_text="42", tools={"gizmo": lambda: 7},
        ),
        dict(
            fam="ood:dyn_tool",
            prompt="<call:zork>returns the zork value</call> compute the root of the zork value",
            target=[9], faults=[], expect_text="9", tools={"zork": lambda: 81},
        ),
        dict(
            fam="ood:dyn_tool",
            prompt="<call:test>returns the test value</call><call:magic>returns the magic value</call> add the test value and the magic value",
            target=[35], faults=[], expect_text="35", tools={"test": lambda: 12, "magic": lambda: 23},
        ),
        dict(
            fam="ood:dyn_tool",
            prompt="<call:gizmo>computes gizmo on x</call> compute gizmo of 10 plus 5",
            target=[37], faults=[], expect_text="37", tools={"gizmo": lambda x: 3 * x + 2},
        ),
    ]


def make_dataset(tok, n: int, seed: int = 0, split: str = "train") -> list[dict]:
    rng = random.Random(seed)
    return [make_task(tok, rng, split=split) for _ in range(n)]


if __name__ == "__main__":
    import os, sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from tinyllmvm.tokenizer import BPETokenizer

    tok = BPETokenizer.load("weights/tokenizer.json")
    rng = random.Random(7)
    for fam in FAMILIES:
        ex = make_task(tok, rng, fam=fam, split="train")
        it = Interpreter(tok, tools=ex["tools"])
        for t, m in zip(ex["ids"], ex["loss_mask"]):
            if m == 0:
                continue
            assert t in set(it.valid_ids()), (fam, it.piece(t), ex["prompt"], it.pending, it.call_ids)
            if t == EOS_ID:
                break
            it.feed(t)
        res = it.result()
        ok = (res["out"] == ex["target"] and res["faults"] == ex["faults"]
              and res["error"] is None and not res["in_exec"])
        assert ok, (fam, ex, res)
        print(f"{fam:<10} len={len(ex['ids']):>2}  blk={res['blocks']}  "
              f"prompt={ex['prompt']!r:<68}  out={res['out']}  faults={res['faults']}  OK")
    print(f"All {len(FAMILIES)} task families verified cleanly!")
