"""Convert GSM8K *train-split* calculator annotations into tiny-serve multi-block <exec> traces.

Used ONLY when train.py is explicitly passed --gsm8k_train <path>. The shipped zero-shot models
are never trained on this file's output. Official GSM8K train and test splits are disjoint.

Each `<<lhs=val>>` annotation becomes one <exec> RPN computation ending in <print><end> so the
interpreter injects a kept observation `=val;` and `<end>` compacts transient bytecode. Cleaned
gold rationale text between steps is supervised (loss_mask=1); prompts and `=val;` observations
are masked (loss_mask=0). Optional numeric augmentation remaps literal constants consistently
in the question text and in every calculator AST, recomputing all step values exactly in Python.
"""
from __future__ import annotations

import ast
import json
import random
import re

from .algos import _AlgoBuilder, _digits, _push_const
from .isa import ACTION_ID

A = ACTION_ID
_OP_MAP = {
    ast.Add: ("+", A["<i32.add>"]), ast.Sub: ("-", A["<i32.sub>"]),
    ast.Mult: ("*", A["<i32.mul>"]), ast.Div: ("/", A["<i32.div>"]),
    ast.FloorDiv: ("/", A["<i32.div>"]), ast.Mod: ("%", A["<i32.rem>"]),
}
NUM_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
    "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20,
}


def _eval_int_node(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        v = _eval_int_node(node.operand)
        return -v
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd):
        return _eval_int_node(node.operand)
    if isinstance(node, ast.BinOp) and type(node.op) in _OP_MAP:
        lv = _eval_int_node(node.left)
        rv = _eval_int_node(node.right)
        sym = _OP_MAP[type(node.op)][0]
        if sym == "+":
            return lv + rv
        if sym == "-":
            return lv - rv
        if sym == "*":
            return lv * rv
        if rv == 0:
            raise ValueError("div0")
        q = abs(lv) // abs(rv)
        if lv < 0:
            q = -q
        if sym == "%":
            return lv - q * rv
        if lv - q * rv != 0:
            raise ValueError("nonexact div")
        return q
    raise ValueError("unsupported node")


def _eval_lhs_int(lhs: str) -> int:
    s = lhs.strip().replace("$", "")
    tree = ast.parse(s, mode="eval")
    return _eval_int_node(tree.body)


def _collect_int_constants(node, out: set[int]):
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        out.add(node.value)
    elif isinstance(node, ast.UnaryOp):
        _collect_int_constants(node.operand, out)
    elif isinstance(node, ast.BinOp):
        _collect_int_constants(node.left, out)
        _collect_int_constants(node.right, out)


def _map_ast(node, mapping: dict[int, int]):
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        v = mapping.get(node.value, node.value)
        return ast.Constant(value=v)
    if isinstance(node, ast.UnaryOp):
        return ast.UnaryOp(op=node.op, operand=_map_ast(node.operand, mapping))
    if isinstance(node, ast.BinOp):
        return ast.BinOp(left=_map_ast(node.left, mapping), op=node.op, right=_map_ast(node.right, mapping))
    raise ValueError("bad ast node")


def _emit_rpn(node, isa: list[int]):
    if isinstance(node, ast.Constant) and isinstance(node.value, int):
        v = node.value
        if v < 0:
            isa.extend(_push_const(-v) + [A["<i32.neg>"]])
        else:
            isa.extend(_push_const(v))
    elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        _emit_rpn(node.operand, isa)
        isa.append(A["<i32.neg>"])
    elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd):
        _emit_rpn(node.operand, isa)
    elif isinstance(node, ast.BinOp) and type(node.op) in _OP_MAP:
        _emit_rpn(node.left, isa)
        _emit_rpn(node.right, isa)
        isa.append(_OP_MAP[type(node.op)][1])
    else:
        raise ValueError("unsupported rpn node")


def _emit_rpn_with_regs(node, prior_regs: dict[int, int], reg_of_node: dict[int, int], cur_reg: int, step_idx: int, isa: list[int]):
    # For leaf constants matching a prior step result (value >= 5 to avoid trivial 2s), load from local
    if isinstance(node, ast.Constant) and isinstance(node.value, int):
        v = node.value
        if v >= 5 and v in prior_regs:
            isa.extend([A["<local.get>"]] + _digits(prior_regs[v]))
            return
        if v < 0:
            isa.extend(_push_const(-v) + [A["<i32.neg>"]])
        else:
            isa.extend(_push_const(v))
        return
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        _emit_rpn_with_regs(node.operand, prior_regs, reg_of_node, cur_reg, step_idx, isa)
        isa.append(A["<i32.neg>"])
        return
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd):
        _emit_rpn_with_regs(node.operand, prior_regs, reg_of_node, cur_reg, step_idx, isa)
        return
    if isinstance(node, ast.BinOp) and type(node.op) in _OP_MAP:
        _emit_rpn_with_regs(node.left, prior_regs, reg_of_node, cur_reg, step_idx, isa)
        _emit_rpn_with_regs(node.right, prior_regs, reg_of_node, cur_reg, step_idx, isa)
        isa.append(_OP_MAP[type(node.op)][1])
        return
    raise ValueError("unsupported node")


def _clean_segment(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _extract_steps(rationale: str):
    """Return [(before_text, lhs_str), ...] and closing_text from GSM8K rationale string."""
    steps = []
    pos = 0
    for m in re.finditer(r"<<(.*?)=(.*?)>>", rationale):
        before = rationale[pos:m.start()]
        # strip trailing inline expression like '48/2 = ' or '$' right before annotation
        before = re.sub(r"\$?\s*[-+]?\d[\d\s\.\*/\+]*=\s*$", "", before)
        steps.append((_clean_segment(before), m.group(1).strip()))
        pos = m.end()
        # skip the literal result digits repeated immediately after '>>' (e.g. '>>24 clips')
        rest = rationale[pos:]
        val_txt = m.group(2).strip()
        m_val = re.match(r"\$?\s*" + re.escape(val_txt), rest)
        if m_val:
            pos += m_val.end()
    tail = _clean_segment(rationale[pos:])
    return steps, tail


def _build_one(tok, question: str, steps_ast: list, seg_texts: list[str], closing_text: str, lead: str, aug: bool = False):
    b = _AlgoBuilder(tok)
    b.prompt(question)
    t0 = _clean_segment(seg_texts[0])
    if t0 and not aug:
        b.emit_text(" " + t0 + " ")
    else:
        b.emit_text(lead)
    prior_regs: dict[int, int] = {}
    vals = []
    n_steps = len(steps_ast)
    for i, tree in enumerate(steps_ast):
        val = _eval_int_node(tree)
        isa = []
        _emit_rpn_with_regs(tree, prior_regs, {}, i % 8, i, isa)
        # stack holds result -> dup -> set local r (pops copy) -> print (pops kept copy)
        reg = i % 8
        isa.extend([A["<dup>"], A["<local.set>"]] + _digits(reg) + [A["<print>"]])
        b.emit([A["<exec>"]] + isa).obs(f"={val};").emit([A["<end>"]])
        prior_regs[val] = reg  # most recent register holding value `val`
        vals.append(val)
        if i + 1 < n_steps:
            tnext = _clean_segment(seg_texts[i + 1])
            if tnext and not aug:
                b.emit_text(" " + tnext + " ")
            else:
                b.emit_text(" Next, ")
    final_ans = vals[-1]
    tail = _clean_segment(closing_text)
    if tail and not aug:
        b.emit_text(" " + tail + f" The answer is {final_ans}.")
    else:
        b.emit_text(f" The answer is {final_ans}.")
    ids, loss_mask = b.finish()
    return dict(fam="gsm8k_sft", prompt=question, target=[final_ans], ids=ids, loss_mask=loss_mask)


def _ex_fits(ex, expand_fn=None) -> bool:
    if expand_fn is not None:
        segs = expand_fn([ex])
        return len(segs) > 0 and max(len(s["ids"]) for s in segs) <= 930
    return len(ex["ids"]) <= 950


def build_gsm8k_sft_examples(tok, train_path: str, n_aug: int = 2, seed: int = 2027, expand_fn=None, original_repeats: int = 3) -> list[dict]:
    raw = [json.loads(l) for l in open(train_path) if l.strip()]
    bases = []
    for g in raw:
        gold_str = g["answer"].split("####")[-1].strip().replace(",", "").replace("$", "")
        try:
            gold = float(gold_str)
        except ValueError:
            continue
        if int(gold) != gold:
            continue
        rationale = g["answer"].split("####")[0].strip()
        raw_steps, _ = _extract_steps(rationale)
        if not raw_steps or len(raw_steps) > 8:
            continue
        trees = []
        ok = True
        for _, lhs in raw_steps:
            try:
                tree = ast.parse(lhs.replace("$", "").strip(), mode="eval").body
                val = _eval_int_node(tree)
                if abs(val) > 2_000_000_000 or val < 0:
                    ok = False; break
                # check all int constants fit immediate range 0..99999
                consts: set[int] = set()
                _collect_int_constants(tree, consts)
                if any(abs(c) > 99_999 for c in consts):
                    ok = False; break
                trees.append(tree)
            except Exception:
                ok = False; break
        if not ok or abs(trees_val(trees) - int(gold)) > 1e-6:
            continue

        # Original (unaugmented) trace with human rationale text pieces
        pos = 0
        seg_texts = []
        for m in re.finditer(r"<<.*?>>", rationale):
            before = rationale[pos:m.start()]
            before = re.sub(r"\$?\s*[-+]?\d[\d\s\.\*/\+]*=\s*$", "", before)
            seg_texts.append(before)
            pos = m.end()
            rest = rationale[pos:]
            lhs_val_str = m.group(0).split("=")[-1][:-2].strip()
            m_val = re.match(r"\$?\s*" + re.escape(lhs_val_str), rest)
            if m_val:
                pos += m_val.end()
        seg_texts.append(rationale[pos:])
        lead = " Compute "
        orig_ex = _build_one(tok, "Q: " + g["question"] + " A:", trees, seg_texts, seg_texts[-1], lead)
        if _ex_fits(orig_ex, expand_fn):
            bases.append((g["question"], trees, seg_texts, orig_ex))

    out = [b[3] for b in bases for _ in range(original_repeats)]
    rng = random.Random(seed)
    num_word_set = set(NUM_WORDS.keys()) | {"dozen", "dozens"}

    for (question, trees, seg_texts, orig_ex) in bases:
        base_consts: set[int] = set()
        for t in trees:
            _collect_int_constants(t, consts_tmp := set())
            base_consts |= consts_tmp
        # eligible constants: >=3 (preserve structural halves /2 and unit 1), <= 9999, not spelled as number word in question
        q_low = question.lower()
        q_words = set(re.findall(r"[a-z]+", q_low))
        eligible = [
            c for c in base_consts
            if 3 <= c <= 9999 and c not in {NUM_WORDS.get(w) for w in q_words} and c != (12 if "dozen" in q_words else -1)
        ]
        if not eligible:
            continue
        produced = 0
        attempts = 0
        while produced < n_aug and attempts < n_aug * 4:
            attempts += 1
            mapping = {}
            for c in eligible:
                lo = max(2, int(c * 0.55))
                hi = min(9999, int(c * 1.5) + 3)
                if lo <= hi:
                    mapping[c] = rng.randint(lo, hi)
            if not mapping:
                continue
            # remap question digit runs atomically
            def repl(m):
                v = int(m.group(1))
                return str(mapping.get(v, v))
            new_q = re.sub(r"(?<![\d.,])(\d+)(?![\d.,])", repl, question)
            new_trees = []
            ok = True
            try:
                for t in trees:
                    nt = _map_ast(t, mapping)
                    val = _eval_int_node(nt)
                    if val < 0 or val > 2_000_000_000:
                        ok = False; break
                    new_trees.append(nt)
            except Exception:
                ok = False
            if not ok or not new_trees:
                continue
            new_final = _eval_int_node(new_trees[-1])
            if new_final < 0:
                continue
            # neutral connectors (no stale digits) with supervised short rationale-less glue
            neutral_segs = [""] * len(new_trees)
            closing = ""
            ex = _build_one(tok, "Q: " + new_q + " A:", new_trees, neutral_segs, closing, rng.choice([" Compute ", " "]), aug=True)
            if _ex_fits(ex, expand_fn):
                out.append(ex)
                produced += 1
    return out


def trees_val(trees):
    return _eval_int_node(trees[-1])
