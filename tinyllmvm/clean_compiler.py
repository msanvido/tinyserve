"""Variable-faithful Python -> tinyllmvm stack/local compiler (integer + exact rational literals).

Holds ONLY `variable -> local slot` mappings (never variable values), so it is structurally
impossible to push a Python-computed variable value via `<i32.const>`:
  - variable reads -> `<local.get> k` (2 tokens), variable writes -> `<local.set> k`,
  - `<i32.const>` immediates come ONLY from source integer literals and numerator/denominator parts
    of source decimal literals (e.g. `0.8 = 4/5` -> factors `4` and `5`).

Multiplicative/divisive chains are flattened so all numerators multiply on stack first, then all
denominators multiply, then ONE `<i32.div>` executes (`num * d1 * d2 / den1` never truncates early).
Every candidate program is verified end-to-end against executing the original Python function in
the real `Interpreter` under `valid_ids()` (zero faults, `out == [ans]`, empty stack).
"""
from __future__ import annotations

import ast
from dataclasses import dataclass
from fractions import Fraction
import random
import re

from .algos import _AlgoBuilder, _push_const
from .isa import ACTION_ID as A, Interpreter

EX, END, PRINT = A["<exec>"], A["<end>"], A["<print>"]
CONST_ID = A["<i32.const>"]
MAX_LOCALS = 8       # locals 0..7 for named variables
MAX_CONST = 99999    # VM immediate digit limit


class CompileReject(Exception):
    pass


def _lg(slot: int) -> list[int]:
    return [A["<local.get>"], 48 + slot]


def _ls(slot: int) -> list[int]:
    return [A["<local.set>"], 48 + slot]


@dataclass
class CleanProgram:
    question: str
    prompt: str
    ids: list[int]
    loss_mask: list[int]
    prompt_ids: list[int]
    ans: int
    n_ops: int
    n_locals: int


def _frac_parts(v: float) -> tuple[int, int]:
    fr = Fraction(str(v)).limit_denominator(200)
    if abs(fr.numerator) > MAX_CONST or fr.denominator > 5000:
        raise CompileReject("fraction too large")
    return int(fr.numerator), int(fr.denominator)


# Factor representation: ('lit', signed_int) or ('ast', ast_node)
def _collect_mul(node: ast.AST, slots: dict[str, int]):
    """Flatten a multiplicative/divisive AST into (num_factors, den_factors, op_count)."""
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Mult, ast.Div, ast.FloorDiv)):
        ln, ld, lc = _collect_mul(node.left, slots)
        rn, rd, rc = _collect_mul(node.right, slots)
        if isinstance(node.op, ast.Mult):
            return ln + rn, ld + rd, lc + rc + 1
        return ln + rd, ld + rn, lc + rc + 1
    # Leaf of multiplicative chain (could be rational float literal, Name, UnaryOp, or Add/Sub subtree)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        if isinstance(node.value, int):
            if abs(node.value) > MAX_CONST:
                raise CompileReject("const too large")
            return [('lit', int(node.value))], [], 0
        num, den = _frac_parts(node.value)
        return [('lit', num)], ([('lit', den)] if den != 1 else []), 0
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub) and isinstance(node.operand, ast.Constant) and isinstance(node.operand.value, float):
        num, den = _frac_parts(-node.operand.value)
        return [('lit', num)], ([('lit', den)] if den != 1 else []), 0
    # other AST subtree evaluated via normal _emit_expr (variable load or Add/Sub integer subexpr)
    sub_toks, n_ops = _emit_expr(node, slots)
    return [('raw', sub_toks)], [], n_ops


def _emit_factor_tokens(f, slots: dict[str, int]) -> list[int]:
    kind, payload = f
    if kind == 'lit':
        return _push_const(payload)
    return payload  # pre-emitted AST tokens


def _emit_mul_chain(node: ast.AST, slots: dict[str, int]) -> tuple[list[int], int]:
    nums, dens, n_ops = _collect_mul(node, slots)
    if not nums:
        nums = [('lit', 1)]
    # Numerator product on stack
    out = list(_emit_factor_tokens(nums[0], slots))
    for f in nums[1:]:
        out += _emit_factor_tokens(f, slots) + [A["<i32.mul>"]]
    if dens:
        # Build denominator product on top of stack without touching numerator product
        out += _emit_factor_tokens(dens[0], slots)
        for f in dens[1:]:
            out += _emit_factor_tokens(f, slots) + [A["<i32.mul>"]]
        out.append(A["<i32.div>"])
    return out, n_ops


def _emit_expr(node: ast.AST, slots: dict[str, int]) -> tuple[list[int], int]:
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Mult, ast.Div, ast.FloorDiv)):
        return _emit_mul_chain(node, slots)

    if isinstance(node, ast.Constant):
        v = node.value
        if isinstance(v, float) and not isinstance(v, bool):
            num, den = _frac_parts(v)
            if den != 1:
                raise CompileReject("non-integer float outside multiplicative context")
            return _push_const(num), 0
        if isinstance(v, bool) or not isinstance(v, int):
            raise CompileReject("non-int constant")
        if abs(v) > MAX_CONST:
            raise CompileReject("const exceeds 5-digit immediate")
        return _push_const(int(v)), 0

    if isinstance(node, ast.Name):
        if node.id not in slots:
            raise CompileReject(f"undefined variable {node.id}")
        return _lg(slots[node.id]), 0

    if isinstance(node, ast.UnaryOp):
        sub, n = _emit_expr(node.operand, slots)
        if isinstance(node.op, ast.USub):
            return sub + [A["<i32.neg>"]], n
        if isinstance(node.op, ast.UAdd):
            return sub, n
        raise CompileReject("unary op")

    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mod)):
        lc, ln = _emit_expr(node.left, slots)
        rc, rn = _emit_expr(node.right, slots)
        tok = A["<i32.add>"] if isinstance(node.op, ast.Add) else (A["<i32.sub>"] if isinstance(node.op, ast.Sub) else A["<i32.rem>"])
        return lc + rc + [tok], ln + rn + 1

    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        fn = node.func.id
        if len(node.args) != 1 or node.keywords:
            raise CompileReject("call arity")
        if fn == "abs":
            sub, n = _emit_expr(node.args[0], slots)
            return sub + [A["<i32.abs>"]], n
        if fn in ("int", "round"):
            return _emit_expr(node.args[0], slots)
        raise CompileReject(f"call {fn}")

    raise CompileReject("expr node type")


def _allowed_source_lits(fn: ast.AST) -> set[int]:
    allowed = {1}
    for n in ast.walk(fn):
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
            if isinstance(n.value, int):
                if abs(n.value) <= MAX_CONST:
                    allowed.add(abs(int(n.value)))
            else:
                try:
                    num, den = _frac_parts(n.value)
                    allowed.add(abs(num))
                    allowed.add(den)
                except CompileReject:
                    pass
    return allowed


def _is_literal_node(n: ast.AST) -> bool:
    if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
        return True
    return (isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub)
            and isinstance(n.operand, ast.Constant) and isinstance(n.operand.value, (int, float)))


def _subst_lits(node: ast.AST, lit_map: dict[str, ast.AST]) -> ast.AST:
    """Inline ONLY pure literal assignments (e.g. price = 0.8) — never computed variable values."""
    if isinstance(node, ast.Name) and node.id in lit_map:
        return _subst_lits(lit_map[node.id], lit_map)
    if isinstance(node, ast.BinOp):
        return ast.BinOp(left=_subst_lits(node.left, lit_map), op=node.op, right=_subst_lits(node.right, lit_map))
    if isinstance(node, ast.UnaryOp):
        return ast.UnaryOp(op=node.op, operand=_subst_lits(node.operand, lit_map))
    if isinstance(node, ast.Call):
        return ast.Call(func=node.func, args=[_subst_lits(a, lit_map) for a in node.args], keywords=node.keywords)
    return node


def compile_clean_program(tok, question: str, code: str, max_seq_len: int = 960,
                          min_ops: int = 2) -> CleanProgram | None:
    try:
        mod = ast.parse(code)
    except SyntaxError:
        return None
    fns = [n for n in mod.body if isinstance(n, ast.FunctionDef)]
    if len(fns) != 1:
        return None
    fn = fns[0]
    if fn.args.args:
        return None
    for st in fn.body:
        if not isinstance(st, (ast.Expr, ast.Assign, ast.AugAssign, ast.Return)):
            return None

    slots: dict[str, int] = {}
    lit_map: dict[str, ast.AST] = {}
    code_tokens: list[int] = []
    total_ops = 0
    saw_return = False

    try:
        for st in fn.body:
            if isinstance(st, ast.Expr) and isinstance(st.value, ast.Constant) and isinstance(st.value.value, str):
                continue
            if isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name):
                name = st.targets[0].id
                if _is_literal_node(st.value):
                    lit_map[name] = st.value
                    slots.pop(name, None)
                    continue
                val_node = _subst_lits(st.value, lit_map)
                lit_map.pop(name, None)
                if name not in slots:
                    if len(slots) >= MAX_LOCALS:
                        return None
                    slots[name] = len(slots)
                tks, n = _emit_expr(val_node, slots)
                code_tokens += tks + _ls(slots[name])
                total_ops += n
            elif isinstance(st, ast.AugAssign) and isinstance(st.target, ast.Name):
                name = st.target.id
                if name not in slots:
                    return None
                fake = ast.BinOp(left=ast.Name(id=name, ctx=ast.Load()), op=st.op, right=_subst_lits(st.value, lit_map))
                lit_map.pop(name, None)
                tks, n = _emit_expr(fake, slots)
                code_tokens += tks + _ls(slots[name])
                total_ops += n
            elif isinstance(st, ast.Return) and st.value is not None:
                tks, n = _emit_expr(_subst_lits(st.value, lit_map), slots)
                code_tokens += tks + [PRINT]
                total_ops += n
                saw_return = True
                break
            elif isinstance(st, ast.Expr) and isinstance(st.value, ast.Constant):
                continue
            else:
                return None
    except CompileReject:
        return None

    if not saw_return or total_ops < min_ops:
        return None

    try:
        ns: dict = {"abs": abs, "int": int, "round": round}
        exec(compile(mod, "<clean_gsm>", "exec"), ns, ns)
        fn_obj = ns.get(fn.name)
        if not callable(fn_obj):
            return None
        ans = fn_obj()
    except Exception:
        return None
    if isinstance(ans, float) and ans.is_integer():
        ans = int(ans)
    if isinstance(ans, bool) or not isinstance(ans, int):
        return None
    if not (-(1 << 31) <= ans < (1 << 31)) or abs(ans) > 100_000_000:
        return None

    q_clean = re.sub(r"^(?:Possible\s+answer|Student|Question|Problem)\s*:\s*", "", str(question).strip(), flags=re.I)
    q_clean = " ".join(q_clean.split())
    if len(q_clean) < 12 or len(q_clean) > 600:
        return None
    prompt = f"Q: {q_clean} A:"

    b = _AlgoBuilder(tok).prompt(prompt)
    b.emit([EX] + code_tokens).obs(f"={ans};").emit([END]).emit_text(f" The answer is {ans}.")
    ids, loss_mask = b.finish()
    if len(ids) > max_seq_len:
        return None

    it = Interpreter(tok)
    for t, m in zip(ids, loss_mask):
        if m == 0 or t == 1023:
            continue
        if t not in set(it.valid_ids()):
            return None
        it.feed(t)
        if it.error is not None:
            return None
    res = it.result()
    if res["error"] is not None or res["faults"] or res["in_exec"]:
        return None
    if res["out"] != [ans] or res["stack"] != []:
        return None

    # Strict audit: every <i32.const> must come from a source literal / decimal factor
    allowed = _allowed_source_lits(fn)
    j = 0
    pol_ids = [t for t, m in zip(ids, loss_mask) if m == 1]
    while j < len(pol_ids):
        if pol_ids[j] == CONST_ID:
            s = ""
            j += 1
            while j < len(pol_ids) and 48 <= pol_ids[j] <= 57:
                s += chr(pol_ids[j])
                j += 1
            if not s or int(s) not in allowed:
                return None
        else:
            j += 1

    return CleanProgram(
        question=q_clean, prompt=prompt, ids=ids, loss_mask=loss_mask,
        prompt_ids=tok.encode(prompt), ans=ans, n_ops=total_ops, n_locals=len(slots),
    )


def make_sft_dict(cp: CleanProgram, fam: str = "clean_tinygsm") -> dict:
    return {
        "fam": fam, "prompt": cp.prompt, "target": [cp.ans], "faults": [],
        "expect_text": f"The answer is {cp.ans}.", "expect_obs": [f"={cp.ans};"],
        "tools": None, "prompt_ids": cp.prompt_ids, "ids": cp.ids, "loss_mask": cp.loss_mask,
    }
