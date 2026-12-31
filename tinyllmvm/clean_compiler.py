"""Variable-faithful Python -> tinyllmvm stack/local compiler for TinyGSM-style functions.

Unlike `tinygsm_vm.py` (which stored Python values in an `env` table and pushed computed intermediates
via `<i32.const>` in 90% of multi-step traces), this compiler stores ONLY `variable -> local slot`
mappings. It has NO value table and never computes intermediate results. Consequently:
  - every variable read emits `<local.get> k` (exactly 2 tokens, fixed stride),
  - every variable assignment emits `<local.set> k`,
  - the ONLY `<i32.const>` immediates in `<exec>` are literal integer constants from the source AST,
  - all arithmetic is performed by real VM opcodes (`<i32.add>`, `<i32.sub>`, `<i32.mul>`, ...).

Trace format (no free-text labels before `<exec>`; `<exec>` immediately after `Q: ... A:`):
    Q: <question> A:<exec> <stmts...> <print> <end> The answer is <ans>.
with one `<print>` of the final result (clean `out == [ans]`, observation `=ans;`, single `<exec>` block).

Ground-truth label comes from executing the original Python function, and every example is verified
end-to-end through the real `Interpreter` (checking `valid_ids()`, zero faults, `out == [ans]`).
"""
from __future__ import annotations

import ast
import re
from dataclasses import dataclass
import random

from .algos import _AlgoBuilder, _push_const
from .isa import ACTION_ID as A, Interpreter

EX, END, PRINT = A["<exec>"], A["<end>"], A["<print>"]
CONST_ID = A["<i32.const>"]
MAX_LOCALS = 8       # locals 0..7 reserved for named variables (no scratch needed)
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


def _emit_expr(node: ast.AST, slots: dict[str, int]) -> tuple[list[int], int]:
    """Emit stack-machine tokens computing expression. Returns (tokens, n_binary_ops)."""
    if isinstance(node, ast.Constant):
        v = node.value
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

    if isinstance(node, ast.BinOp):
        lc, ln = _emit_expr(node.left, slots)
        rc, rn = _emit_expr(node.right, slots)
        tok = None
        if isinstance(node.op, ast.Add):
            tok = A["<i32.add>"]
        elif isinstance(node.op, ast.Sub):
            tok = A["<i32.sub>"]
        elif isinstance(node.op, ast.Mult):
            tok = A["<i32.mul>"]
        elif isinstance(node.op, (ast.Div, ast.FloorDiv)):
            # VM <i32.div> is truncating division; verification against Python function output
            # rejects samples where floor != trunc (negative division), keeping VM and gold exact.
            tok = A["<i32.div>"]
        elif isinstance(node.op, ast.Mod):
            tok = A["<i32.rem>"]
        if tok is None:
            raise CompileReject("binop not supported")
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


def compile_clean_program(tok, question: str, code: str, max_seq_len: int = 960) -> CleanProgram | None:
    """Compile one TinyGSM Python function to clean local-based VM trace, verified in Interpreter."""
    try:
        mod = ast.parse(code)
    except SyntaxError:
        return None
    fns = [n for n in mod.body if isinstance(n, ast.FunctionDef)]
    if len(fns) != 1:
        return None
    fn = fns[0]
    if fn.args.args:
        # TinyGSM functions take no parameters; skip parameterized ones for clean Q->A compilation
        return None

    # Refuse non-straight-line control flow before running Python
    for st in fn.body:
        if not isinstance(st, (ast.Expr, ast.Assign, ast.AugAssign, ast.Return)):
            return None

    slots: dict[str, int] = {}
    code_tokens: list[int] = []
    total_ops = 0
    saw_return = False

    try:
        for st in fn.body:
            if isinstance(st, ast.Expr) and isinstance(st.value, ast.Constant) and isinstance(st.value.value, str):
                continue  # docstring
            if isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name):
                name = st.targets[0].id
                if name not in slots:
                    if len(slots) >= MAX_LOCALS:
                        return None  # more than 8 named variables -> skip cleanly
                    slots[name] = len(slots)
                tks, n = _emit_expr(st.value, slots)
                code_tokens += tks + _ls(slots[name])
                total_ops += n
            elif isinstance(st, ast.AugAssign) and isinstance(st.target, ast.Name):
                name = st.target.id
                if name not in slots:
                    return None
                fake = ast.BinOp(left=ast.Name(id=name, ctx=ast.Load()), op=st.op, right=st.value)
                tks, n = _emit_expr(fake, slots)
                code_tokens += tks + _ls(slots[name])
                total_ops += n
            elif isinstance(st, ast.Return) and st.value is not None:
                tks, n = _emit_expr(st.value, slots)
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

    if not saw_return or total_ops < 2:
        return None  # require at least 2 arithmetic ops (genuine computation, not trivial copy)

    # Execute original Python function for exact reference answer
    try:
        ns: dict = {"abs": abs, "int": int, "round": round}
        exec(compile(mod, "<clean_gsm>", "exec"), ns, ns)
        fn_obj = ns.get(fn.name)
        if not callable(fn_obj):
            return None
        ans = fn_obj()
    except Exception:
        return None
    if isinstance(ans, bool) or not isinstance(ans, int):
        return None
    if not (-(1 << 31) <= ans < (1 << 31)) or abs(ans) > 100_000_000:
        return None

    # Strip redundant leading 'Question:' etc. minimally: use question as-is cleaned of newlines
    q_clean = re.sub(r"^(?:Possible\s+answer|Student|Question|Problem)\s*:\s*", "", str(question).strip(), flags=re.I)
    q_clean = " ".join(q_clean.split())
    if len(q_clean) < 25 or len(q_clean) > 600:
        return None
    prompt = f"Q: {q_clean} A:"

    b = _AlgoBuilder(tok).prompt(prompt)
    b.emit([EX] + code_tokens).obs(f"={ans};").emit([END]).emit_text(f" The answer is {ans}.")
    ids, loss_mask = b.finish()
    if len(ids) > max_seq_len:
        return None

    # Verify end-to-end in real Interpreter under valid_ids() grammar
    it = Interpreter(tok)
    for t, m in zip(ids, loss_mask):
        if m == 0:
            continue  # prompt tokens ignored in TEXT mode; observations never fed to Interpreter
        if t == 1023:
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

    # Audit: verify every <i32.const> immediate equals a literal integer from the source AST
    src_lits = {abs(int(n.value)) for n in ast.walk(fn) if isinstance(n, ast.Constant)
                and isinstance(n.value, int) and not isinstance(n.value, bool)}
    j = 0
    pol_ids = [t for t, m in zip(ids, loss_mask) if m == 1]
    while j < len(pol_ids):
        if pol_ids[j] == CONST_ID:
            s = ""
            j += 1
            while j < len(pol_ids) and 48 <= pol_ids[j] <= 57:
                s += chr(pol_ids[j])
                j += 1
            if not s or int(s) not in src_lits:
                return None  # invariant violated -> reject defensively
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
