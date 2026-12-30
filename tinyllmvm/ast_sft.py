"""Targeted SFT generator for symbolic AST -> VM compilation (pure RPN and local-RPN targets).

Designed to close two measured coverage gaps in the base `expr` SFT distribution (tasks.py):
  1. Nested AST leaves in _gen_ast were hardcoded to max_digits=2 (<80), so 4-5 digit leaves never
     appeared in nested trees. Here `digit_profile` controls leaf widths explicitly up to 5 digits
     (VM immediate limit is 0..99999).
  2. Tight spacing was ~5% of internal nodes. Here spacing is chosen cleanly per expression
     ('spaced' vs 'tight', default 50/50).

Two equivalent code lowerings of the SAME AST (no new opcodes):
  - target_style='rpn'        classic inline post-order RPN: push a, push b, <i32.add>, ...
  - target_style='local_rpn'  load all leaves (left-to-right) into locals 0..k-1 (k <= 8), then emit
                              RPN over <local.get> k only. Every operand in the RPN section is
                              exactly 2 tokens wide regardless of literal digit length -> uniform
                              fixed-stride token stream, separating constant copying from tree shape.

Output dict format matches tasks.make_task's `expr` family byte-for-byte
(`b.prompt(...).emit([EX]+code+[PRINT]).obs(f"={val};").emit([END])` + EOS), so lists produced here
can be concatenated directly into SFT datasets for `train.py`.
"""
from __future__ import annotations

import random

from .algos import _AlgoBuilder, _push_const
from .isa import ACTION_ID as A, _check_i32, _trunc_div, _trunc_rem

EX, END, PRINT = A["<exec>"], A["<end>"], A["<print>"]
OP_ACTION = {
    "+": A["<i32.add>"], "-": A["<i32.sub>"], "*": A["<i32.mul>"],
    "/": A["<i32.div>"], "%": A["<i32.rem>"],
}
OP_PREC = {"+": 1, "-": 1, "*": 2, "/": 2, "%": 2}

# digit profile -> list of (max_digits_upper, weight); actual digits chosen uniformly 1..D (or exact D)
DIGIT_PROFILES = {
    "narrow": [((1, 1), 0.25), ((1, 2), 0.75)],                            # matches legacy 1-2 digit leaves
    "standard": [((1, 2), 0.45), ((3, 3), 0.25), ((4, 4), 0.20), ((5, 5), 0.10)],
    "heavy_multi": [((2, 2), 0.15), ((3, 3), 0.20), ((4, 4), 0.40), ((5, 5), 0.25)],
}


def _eval_bin(op: str, a: int, b: int) -> int:
    if op == "+":
        return _check_i32(a + b)
    if op == "-":
        return _check_i32(a - b)
    if op == "*":
        return _check_i32(a * b)
    if op == "/":
        if b == 0:
            raise ZeroDivisionError("div0")
        return _trunc_div(a, b)
    if op == "%":
        if b == 0:
            raise ZeroDivisionError("div0")
        return _trunc_rem(a, b)
    raise ValueError(op)


def _sample_leaf_value(rng: random.Random, profile: str, neg_prob: float = 0.15) -> int:
    bins = DIGIT_PROFILES.get(profile, DIGIT_PROFILES["standard"])
    dlo, dhi = _weighted_choice(rng, bins)
    d = rng.randint(dlo, dhi)
    lo = 0 if d == 1 else 10 ** (d - 1)
    v = rng.randrange(lo, 10 ** d)
    if v != 0 and rng.random() < neg_prob:
        v = -v
    return v


def _weighted_choice(rng: random.Random, pairs):
    tot = sum(w for _, w in pairs)
    r = rng.random() * tot
    for item, w in pairs:
        r -= w
        if r <= 0:
            return item
    return pairs[-1][0]


def _leaf_count(node) -> int:
    if node[0] == "lit":
        return 1
    return _leaf_count(node[2]) + _leaf_count(node[3])


def _eval_node(node) -> int:
    if node[0] == "lit":
        return node[1]
    return _eval_bin(node[1], _eval_node(node[2]), _eval_node(node[3]))


def _fmt_tree(node, spacing: str) -> str:
    """Canonical infix formatting with explicit precedence parens; uniform 'spaced' or 'tight'."""
    if node[0] == "lit":
        return str(node[1])
    _, op, l, r = node
    prec = OP_PREC[op]
    lt = _fmt_tree(l, spacing)
    rt = _fmt_tree(r, spacing)
    lnode, rnode = l, r
    lp = 4 if lnode[0] == "lit" else OP_PREC[lnode[1]]
    rp = 4 if rnode[0] == "lit" else OP_PREC[rnode[1]]
    if lp < prec:
        lt = f"({lt})"
    if rp <= prec or (spacing == "tight" and op == "-" and rnode[0] == "lit" and rnode[1] < 0):
        rt = f"({rt})"
    return f"{lt} {op} {rt}" if spacing == "spaced" else f"{lt}{op}{rt}"


def emit_inline_rpn(node) -> list[int]:
    if node[0] == "lit":
        return _push_const(node[1])
    return emit_inline_rpn(node[2]) + emit_inline_rpn(node[3]) + [OP_ACTION[node[1]]]


def collect_leaves_left_to_right(node, out: list[int]) -> None:
    """Collect leaf values in exact left-to-right order as they appear in infix text."""
    if node[0] == "lit":
        out.append(node[1])
        return
    collect_leaves_left_to_right(node[2], out)
    collect_leaves_left_to_right(node[3], out)


def emit_local_rpn(node) -> list[int]:
    """Load leaves into locals 0..k-1 then emit fixed-stride local.get RPN (k <= 8)."""
    leaves: list[int] = []
    collect_leaves_left_to_right(node, leaves)
    assert 1 <= len(leaves) <= 8, f"local_rpn expects 1..8 leaves, got {len(leaves)}"

    code: list[int] = []
    for i, v in enumerate(leaves):
        code += _push_const(v) + [A["<local.set>"], 48 + i]

    # walk tree carrying running slot cursor so duplicate literal values map to distinct slots
    idx_cursor = [0]

    def emit_ops(n) -> list[int]:
        if n[0] == "lit":
            slot = idx_cursor[0]
            idx_cursor[0] += 1
            return [A["<local.get>"], 48 + slot]
        return emit_ops(n[2]) + emit_ops(n[3]) + [OP_ACTION[n[1]]]

    code += emit_ops(node)
    return code


def make_ast_sft_example(tok, rng: random.Random, *, target_style: str = "mixed",
                         spacing: str = "mixed", digit_profile: str = "standard",
                         depth: int | None = None, max_leaves: int = 8,
                         op_choices: list[str] | None = None,
                         prompt_variety: float = 0.12) -> dict:
    """Create one verified-format SFT dict compatible with `make_task` `expr` format."""
    if target_style == "mixed":
        target_style = "rpn" if rng.random() < 0.5 else "local_rpn"
    if spacing == "mixed":
        spacing = "spaced" if rng.random() < 0.5 else "tight"
    assert target_style in ("rpn", "local_rpn")
    assert spacing in ("spaced", "tight")

    if depth is None:
        depth = _weighted_choice(rng, [(1, 0.14), (2, 0.24), (3, 0.26), (4, 0.20), (5, 0.16)])

    ops = op_choices or ["+", "-", "*", "/", "%"]
    # custom weighted op chooser cleanly via op_choices filter
    def pick_op():
        weights = {"+": 0.31, "-": 0.28, "*": 0.28, "/": 0.07, "%": 0.06}
        return _weighted_choice(rng, [(o, weights.get(o, 1.0)) for o in ops])

    # Build tree with safe op sampler (reject div0/overflow, <= max_leaves leaves)
    node = _build_safe_tree(rng, depth, max_leaves, digit_profile, pick_op)
    val = _eval_node(node)
    txt = _fmt_tree(node, spacing)
    prompt = f"expr: {txt} =>" if rng.random() >= prompt_variety else f"expr: {txt}"

    if target_style == "rpn":
        code = emit_inline_rpn(node)
    else:
        code = emit_local_rpn(node)

    b = _AlgoBuilder(tok).prompt(prompt)
    b.emit([EX] + code + [PRINT]).obs(f"={val};").emit([END])
    ids, loss_mask = b.finish()
    return {
        "fam": "expr",
        "prompt": prompt,
        "target": [val],
        "faults": [],
        "expect_text": None,
        "expect_obs": [f"={val};"],
        "tools": None,
        "prompt_ids": tok.encode(prompt),
        "ids": ids,
        "loss_mask": loss_mask,
        # extra metadata (ignored by train.py) useful for curriculum slicing / analysis
        "target_style": target_style,
        "spacing": spacing,
        "digit_profile": digit_profile,
        "n_leaves": _leaf_count(node),
        "depth": depth,
    }


def _build_safe_tree(rng: random.Random, depth: int, max_leaves: int, digit_profile: str, pick_op):
    if depth <= 0 or max_leaves <= 1:
        return ("lit", _sample_leaf_value(rng, digit_profile))
    for _ in range(50):
        mode = rng.randrange(3)
        if mode == 0:
            dl = dr = depth - 1
        elif mode == 1:
            dl, dr = depth - 1, rng.randint(0, max(0, depth - 2))
        else:
            dl, dr = rng.randint(0, max(0, depth - 2)), depth - 1

        b_l = rng.randint(1, max_leaves - 1) if max_leaves >= 2 else 1
        b_r = max_leaves - b_l if rng.random() < 0.5 else max(1, max_leaves // 2)
        left = _build_safe_tree(rng, dl, b_l, digit_profile, pick_op)
        rem = max_leaves - _leaf_count(left)
        if rem < 1:
            continue
        right = _build_safe_tree(rng, dr, min(b_r, rem), digit_profile, pick_op)
        if _leaf_count(left) + _leaf_count(right) > max_leaves:
            continue
        op = pick_op()
        try:
            lv, rv = _eval_node(left), _eval_node(right)
            v = _eval_bin(op, lv, rv)
            if abs(v) > 20_000_000:
                continue
            return ("bin", op, left, right)
        except (OverflowError, ValueError, ZeroDivisionError):
            continue
    return ("lit", _sample_leaf_value(rng, "narrow"))


def make_ast_sft_dataset(tok, n: int, seed: int = 0, **kwargs) -> list[dict]:
    rng = random.Random(seed)
    return [make_ast_sft_example(tok, rng, **kwargs) for _ in range(n)]
