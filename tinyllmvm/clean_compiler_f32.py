"""Float-capable variable-faithful Python -> stack/local-RPN compiler (uses <f.*> opcodes).

Why this exists:
  - `<i32.div>` truncates integer division, so mapping Python `/` or `0.15*x` to integer chains either
    truncates mid-expression or forces us to reject non-integer-intermediate traces (old compiler yield ~59%).
  - Here Python `/` maps to `<f.div>` (IEEE-754 float64, identical to Python's `code` execution), `+ - *`
    map to `<i32.add/sub/mul>` which promote cleanly on floats, and integer final answers pass through
    `<f.to_i>` (round-to-nearest, ties away from zero) right before `<print>`.

Keeps clean variable faithfulness and zero computed-value inlining:
  - multi-use non-inlined variables -> `<local.get k>` / `<local.set k>` (never `<i32.const>` of computed values),
  - literals -> `<i32.const>` (<=99,999) or `<f.const>` (decimals / larger literals),
  - single-use / non-mutating temporaries can be inlined directly into the operand stack expression
    (eliminating the 8-local bottleneck on long linear programs),
  - every trace is verified end-to-end in `Interpreter(vocab_size=VOCAB_SIZE_F32)` under `valid_ids()`
    (zero grammar errors, zero runtime faults, exact numeric match to executing the Python code).
"""
from __future__ import annotations

import ast
from dataclasses import dataclass
import math
import re

from .algos import _AlgoBuilder
from .isa import ACTION_ID as A, Interpreter, VOCAB_SIZE_F32, MAX_FCONST_LEN

EX, END, PRINT = A["<exec>"], A["<end>"], A["<print>"]


class F32Reject(Exception):
    pass


@dataclass
class F32Program:
    question: str
    prompt: str
    ids: list[int]
    loss_mask: list[int]
    ans: float | int          # gold numeric answer (int when integer-valued, else float)
    n_ops: int
    n_locals: int


def _digits_str(s: str) -> list[int]:
    return [48 + int(ch) for ch in s if ch.isdigit()]


def _emit_fconst(s: str) -> list[int]:
    # s is non-negative decimal string like "0.8" or "400000"
    ids = [A["<f.const>"]]
    for ch in s:
        ids.append(46 if ch == "." else 48 + int(ch))
    return ids


def _emit_num_lit(v: float | int) -> list[int]:
    if isinstance(v, int) or (isinstance(v, float) and v.is_integer() and abs(v) < 1e12):
        iv = int(v)
        if abs(iv) <= 99999:
            out = [A["<i32.const>"]] + _digits_str(str(abs(iv)))
            if iv < 0:
                out.append(A["<i32.neg>"])
            return out
        # larger literal -> exact float literal immediate (up to MAX_FCONST_LEN chars)
        s = str(abs(iv))
        if len(s) > MAX_FCONST_LEN:
            raise F32Reject("literal too large")
        out = _emit_fconst(s)
        if iv < 0:
            out.append(A["<i32.neg>"])
        return out
    # non-integer float literal -> shortest round-trip decimal string
    fv = float(v)
    if not math.isfinite(fv) or abs(fv) >= 1e12:
        raise F32Reject("bad float literal")
    s = str(abs(fv))
    if "e" in s.lower():
        s = f"{abs(fv):.8f}".rstrip("0").rstrip(".")
    if len(s) > MAX_FCONST_LEN or "." not in s and len(s) == 0:
        raise F32Reject("float literal too long for fconst")
    if not s or s == ".":
        raise F32Reject("empty float literal")
    out = _emit_fconst(s)
    if fv < 0:
        out.append(A["<i32.neg>"])
    return out


def _ast_size(n: ast.AST) -> int:
    return sum(1 for _ in ast.walk(n))


def _is_lit_node(n: ast.AST) -> bool:
    if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
        return True
    return (isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub)
            and isinstance(n.operand, ast.Constant)
            and isinstance(n.operand.value, (int, float)) and not isinstance(n.operand.value, bool))


def _replace_names(node: ast.AST, expr_map: dict[str, ast.AST]) -> ast.AST:
    """Deep copy replacing Name loads found in expr_map with their expression ASTs."""
    if isinstance(node, ast.Name):
        return expr_map[node.id] if node.id in expr_map else ast.Name(id=node.id, ctx=ast.Load())
    if isinstance(node, ast.Constant):
        return node
    if isinstance(node, ast.BinOp):
        return ast.BinOp(left=_replace_names(node.left, expr_map), op=node.op,
                         right=_replace_names(node.right, expr_map))
    if isinstance(node, ast.UnaryOp):
        return ast.UnaryOp(op=node.op, operand=_replace_names(node.operand, expr_map))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        return ast.Call(func=node.func, args=[_replace_names(a, expr_map) for a in node.args], keywords=[])
    raise F32Reject(f"unsupported node {type(node).__name__}")


def _emit_expr(node: ast.AST, slots: dict[str, int]) -> tuple[list[int], int]:
    """Emit RPN token IDs and arithmetic-op count for a pure expression node."""
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return _emit_num_lit(node.value), 0
    if isinstance(node, ast.Name):
        if node.id not in slots:
            raise F32Reject(f"unbound var {node.id}")
        return [A["<local.get>"], 48 + slots[node.id]], 0
    if isinstance(node, ast.UnaryOp):
        inner, n = _emit_expr(node.operand, slots)
        if isinstance(node.op, ast.USub):
            return inner + [A["<i32.neg>"]], n
        if isinstance(node.op, ast.UAdd):
            return inner, n
        raise F32Reject("unary op")
    if isinstance(node, ast.BinOp):
        lt, ln = _emit_expr(node.left, slots)
        rt, rn = _emit_expr(node.right, slots)
        op = node.op
        if isinstance(op, ast.Add):
            opc = "<i32.add>"
        elif isinstance(op, ast.Sub):
            opc = "<i32.sub>"
        elif isinstance(op, ast.Mult):
            opc = "<i32.mul>"
        elif isinstance(op, ast.Div):
            opc = "<f.div>"
        elif isinstance(op, ast.FloorDiv):
            opc = "<i32.div>"
        elif isinstance(op, ast.Mod):
            opc = "<i32.rem>"
        else:
            raise F32Reject("binop type")
        return lt + rt + [A[opc]], ln + rn + 1
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and len(node.args) == 1 and not node.keywords:
        fn = node.func.id
        inner, n = _emit_expr(node.args[0], slots)
        if fn == "abs":
            return inner + [A["<i32.abs>"]], n + 1
        if fn in ("int", "round"):
            return inner + [A["<f.to_i>"]], n + 1
        raise F32Reject(f"call {fn}")
    raise F32Reject(f"expr type {type(node).__name__}")


def _fmt_ans(a: float | int) -> str:
    if isinstance(a, int):
        return str(a)
    return str(round(float(a), 8))


def compile_f32_program(tok, question: str, code: str, max_seq_len: int = 960,
                        min_ops: int = 1) -> F32Program | None:
    try:
        return _compile_inner(tok, question, code, max_seq_len, min_ops)
    except F32Reject:
        return None
    except Exception:
        return None


def _compile_inner(tok, question: str, code: str, max_seq_len: int, min_ops: int) -> F32Program | None:
    mod = ast.parse(code)
    fns = [n for n in mod.body if isinstance(n, ast.FunctionDef)]
    if len(fns) != 1 or fns[0].args.args:
        return None
    fn = fns[0]

    # Parse straight-line body statements into assignment list + return expr
    assigns: list[tuple[str, ast.AST, bool]] = []  # (name, value_expr, is_mutable_assign)
    ret_node = None
    for st in fn.body:
        if isinstance(st, ast.Expr) and isinstance(st.value, ast.Constant):
            continue
        if isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name):
            assigns.append((st.targets[0].id, st.value, False))
        elif isinstance(st, ast.AugAssign) and isinstance(st.target, ast.Name):
            fake = ast.BinOp(left=ast.Name(id=st.target.id, ctx=ast.Load()), op=st.op, right=st.value)
            assigns.append((st.target.id, fake, True))
        elif isinstance(st, ast.Return) and st.value is not None:
            ret_node = st.value
            break
        else:
            return None
    if ret_node is None or not assigns:
        return None

    # Name usage counts after assignment
    order = [nm for nm, _, _ in assigns]
    use_count = {nm: 0 for nm in order}
    nodes_to_scan = [v for _, v, _ in assigns] + [ret_node]
    for nd in nodes_to_scan:
        for sub in ast.walk(nd):
            if isinstance(sub, ast.Name):
                use_count[sub.id] = use_count.get(sub.id, 0) + 1

    # Dependency graph among variables (for safe inlining past non-mutating bindings)
    mutable = {nm for nm, _, is_mut in assigns if is_mut}
    deps: dict[str, set[str]] = {nm: set() for nm in order}
    for nm, val, _ in assigns:
        for sub in ast.walk(val):
            if isinstance(sub, ast.Name) and sub.id in order and sub.id != nm:
                deps[nm].add(sub.id)

    def transitive_dep_on_mut(nm: str, _seen=None) -> bool:
        if nm in mutable:
            return True
        _seen = _seen or set()
        if nm in _seen:
            return True  # cycle
        _seen.add(nm)
        return any(transitive_dep_on_mut(d, _seen) for d in deps.get(nm, ()))

    # Inline candidates: non-mutable, used <=2 times (or literal), no mutable deps (inlined at point of use AFTER binding)
    inlinable: dict[str, ast.AST] = {}
    assign_idx: dict[str, int] = {}
    for i, (nm, val, is_mut) in enumerate(assigns):
        assign_idx[nm] = i
        if not is_mut and not transitive_dep_on_mut(nm) and use_count.get(nm, 0) <= 2 and _ast_size(val) <= 32:
            inlinable[nm] = val

    # Build expression_map for non-slotted names: for a variable used at position `pos`, inline only if all
    # its own transitive variable deps were defined BEFORE its assignment AND not re-assigned later.
    # (We rebuild inline_map sequentially during a first AST pass so later reassignments update the mapping.)
    env_expr: dict[str, ast.AST] = {}   # current AST for variables that are inlined (None = stored in slot)
    slots: dict[str, int] = {}
    rewritten_stmts: list[tuple[str, ast.AST, bool]] = []
    emit_final_nodes: list[tuple[str, ast.AST, bool]] = []

    # First assign tentative slots to non-inlineable names; if >8 slots needed, inline extra non-mut small AST vars.
    non_inline_names = [nm for nm, _, _ in assigns if nm not in inlinable and not _is_lit_node(_)]
    non_inline_names = list(dict.fromkeys(non_inline_names))
    if len(non_inline_names) > 8:
        # Add smallest non-mut assignable names from `inlinable` back? Move smallest non-mutable names into inlinable
        extra_cands = sorted(
            [nm for nm in non_inline_names if nm not in mutable],
            key=lambda x: _ast_size(next(v for n2, v, _ in assigns if n2 == x)),
        )
        for nm in extra_cands:
            if len(non_inline_names) <= 8:
                break
            val = next(v for n2, v, _ in assigns if n2 == nm)
            if _ast_size(val) <= 60:
                inlinable[nm] = val
                non_inline_names.remove(nm)

    slot_names = [nm for nm in dict.fromkeys(order) if nm in non_inline_names]
    if len(slot_names) > 8:
        return None
    slots = {nm: i for i, nm in enumerate(slot_names)}

    # Sequential environment tracking so inline expressions substitute earlier AST snapshots by value
    cur_env: dict[str, ast.AST] = {}  # name -> substituted AST at current program point
    clean_stmts: list[tuple[str, ast.AST]] = []
    final_ret: ast.AST | None = None

    def subst_with_env(node: ast.AST, env: dict[str, ast.AST]) -> ast.AST:
        if isinstance(node, ast.Name):
            return env.get(node.id, ast.Name(id=node.id, ctx=ast.Load()))
        if isinstance(node, ast.Constant):
            return node
        if isinstance(node, ast.BinOp):
            return ast.BinOp(left=subst_with_env(node.left, env), op=node.op,
                             right=subst_with_env(node.right, env))
        if isinstance(node, ast.UnaryOp):
            return ast.UnaryOp(op=node.op, operand=subst_with_env(node.operand, env))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            return ast.Call(func=node.func, args=[subst_with_env(a, env) for a in node.args], keywords=[])
        raise F32Reject(f"bad node {type(node).__name__}")

    last_assign_pos: dict[str, int] = {}
    for idx_a, (nm_a, _, _) in enumerate(assigns):
        last_assign_pos[nm_a] = idx_a

    for pos_a, (nm, val, is_mut_flag) in enumerate(assigns):
        v_sub = subst_with_env(val, cur_env)
        if nm in slots:
            # Skip pure alias copies `dst = src` when src isn't reassigned later (avoids local.set/get churn)
            if (isinstance(v_sub, ast.Name) and not is_mut_flag and v_sub.id in slots
                    and last_assign_pos.get(v_sub.id, -1) <= pos_a):
                cur_env[nm] = ast.Name(id=v_sub.id, ctx=ast.Load())
                continue
            cur_env.pop(nm, None)
            clean_stmts.append((nm, v_sub))
        else:
            cur_env[nm] = v_sub

    ret_sub = subst_with_env(ret_node, cur_env)
    # Merge slot statements in original order (clean_stmts already preserves order of slot materializations!)
    # NOTE: inline values in clean_stmts must only reference earlier slot names that are in slots — guaranteed
    # because non-slot names were substituted from cur_env (slot names resolve to Name -> <local.get>).
    code_tokens: list[int] = [EX]
    total_ops = 0
    for nm, v_sub in clean_stmts:
        # Avoid emitting pure no-op reassignments with zero ops? Keep real ops only for compactness:
        if _ast_size(v_sub) == 1 and isinstance(v_sub, ast.Name) and v_sub.id == nm:
            continue
        tks, n = _emit_expr(v_sub, slots)
        code_tokens += tks + [A["<local.set>"], 48 + slots[nm]]
        total_ops += n
    r_tks, r_ops = _emit_expr(ret_sub, slots)
    code_tokens += r_tks
    total_ops += r_ops

    # Execute Python for ground-truth answer
    ns: dict = {"abs": abs, "int": int, "round": round, "min": min, "max": max, "math": math}
    try:
        exec(compile(mod, "<f32_gsm>", "exec"), ns, ns)
        fn_obj = ns.get(fn.name)
        ans = fn_obj()
    except Exception:
        return None
    if isinstance(ans, bool) or not isinstance(ans, (int, float)):
        return None
    if isinstance(ans, float) and (not math.isfinite(ans) or abs(ans) >= 1e15):
        return None

    ans_is_int = isinstance(ans, int) or (isinstance(ans, float) and abs(ans - round(ans)) < 1e-6)
    if ans_is_int:
        ai = int(round(ans))
        if abs(ai) > 100_000_000:
            return None
        if not code_tokens or code_tokens[-1] != A["<f.to_i>"]:
            code_tokens.append(A["<f.to_i>"])
        code_tokens.append(PRINT)
        ans_out: float | int = ai
    else:
        code_tokens += [PRINT]
        ans_out = round(float(ans), 6)
    total_ops += 1  # print

    if total_ops < min_ops or total_ops == 1 and r_ops == 0 and not code_tokens:
        return None
    # Require at least min_ops arithmetic ops (exclude print from arithmetic count)
    n_arith = sum(1 for t in code_tokens if t in (
        A["<i32.add>"], A["<i32.sub>"], A["<i32.mul>"], A["<i32.div>"], A["<i32.rem>"],
        A["<f.add>"], A["<f.sub>"], A["<f.mul>"], A["<f.div>"],
    ))
    if n_arith < min_ops:
        return None

    q_clean = re.sub(r"^(?:Possible\s+answer|Student|Question|Problem)\s*:\s*", "", str(question).strip(), flags=re.I)
    q_clean = " ".join(q_clean.split())
    if len(q_clean) < 12 or len(q_clean) > 600:
        return None
    prompt = f"Q: {q_clean} A:"
    ans_str = _fmt_ans(ans_out)

    b = _AlgoBuilder(tok).prompt(prompt)
    # Match exact clean trace order: <exec> ops <print> [obs =ans;] <end> " The answer is ans."
    # Separate trailing PRINT from code_tokens:
    assert code_tokens[-1] == PRINT
    b.emit(code_tokens)
    b.obs(f"={ans_str};")
    b.emit([END]).emit_text(f" The answer is {ans_str}.")
    ids, loss_mask = b.finish()
    if len(ids) > max_seq_len:
        return None

    # Verify in Interpreter under grammar masks
    it = Interpreter(tok, vocab_size=VOCAB_SIZE_F32)
    valid_cache: set[int] | None = None
    for t, m in zip(ids, loss_mask):
        if m == 0 or t == 1023:
            continue
        valid = it.valid_ids()
        if t not in valid:
            return None
        it.feed(t)
        if it.error is not None or it.faults:
            return None
    if not it.out or abs(float(it.out[-1]) - float(ans)) > 1e-5 * max(1.0, abs(float(ans))):
        return None
    if it.in_exec:
        return None

    return F32Program(question=q_clean, prompt=prompt, ids=ids, loss_mask=loss_mask,
                      ans=ans_out, n_ops=n_arith, n_locals=len(slots))


def make_f32_sft_dict(p: F32Program, fam: str = "f32_gsm") -> dict:
    return {"fam": fam, "prompt": p.prompt, "ids": p.ids, "loss_mask": p.loss_mask}
