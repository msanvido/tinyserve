"""Stepwise multi-block float-ISA compiler (inference-aligned with compact_exec=True KV compaction).

Trace format:
  Q: ... A:<exec>[step1 RPN]<local.set>k<local.get>k<print> [=v1; obs, mask=0] <end><exec>[step2 ...]<print> [=v2;] <end> ... <end> The answer is A.

At inference with compact_exec=True:
  - After each block's top-level <end>, KV rewinds to before <exec> and re-injects only "=v1;" tokens.
  - Interpreter.locals persist across blocks; next block's <exec> is generated right after "=v1;".
  - Therefore `expand_packed_trace` segments exactly match live `active_ctx` at each block start.
"""
from __future__ import annotations

from dataclasses import dataclass
import ast
import math
import re

from .clean_compiler_f32 import _emit_expr, _ast_size, F32Reject, _fmt_ans
from .isa import ACTION_ID as A, Interpreter, VOCAB_SIZE_F32

EX, END, PRINT = A["<exec>"], A["<end>"], A["<print>"]
EOS_ID = 1023


@dataclass
class StepwiseProgram:
    question: str
    prompt: str
    ids: list[int]
    loss_mask: list[int]
    ans: float | int
    n_ops: int
    n_blocks: int
    n_locals: int
    n_segments: int
    max_seg_len: int


def _subst(node: ast.AST, env: dict[str, ast.AST]) -> ast.AST:
    if isinstance(node, ast.Name):
        return env.get(node.id, ast.Name(id=node.id, ctx=ast.Load()))
    if isinstance(node, ast.Constant):
        return node
    if isinstance(node, ast.BinOp):
        return ast.BinOp(left=_subst(node.left, env), op=node.op, right=_subst(node.right, env))
    if isinstance(node, ast.UnaryOp):
        return ast.UnaryOp(op=node.op, operand=_subst(node.operand, env))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        return ast.Call(func=node.func, args=[_subst(a, env) for a in node.args], keywords=[])
    raise F32Reject(f"bad AST node {type(node).__name__}")


def _is_lit(n: ast.AST) -> bool:
    if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
        return True
    return (isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub)
            and isinstance(n.operand, ast.Constant)
            and isinstance(n.operand.value, (int, float)) and not isinstance(n.operand.value, bool))


def compile_stepwise_f32(tok, question: str, code: str, max_seq_len: int = 1024,
                         min_ops: int = 2, max_blocks: int = 8) -> StepwiseProgram | None:
    try:
        return _compile_inner(tok, question, code, max_seq_len, min_ops, max_blocks)
    except Exception:
        return None


def _compile_inner(tok, question: str, code: str, max_seq_len: int, min_ops: int, max_blocks: int) -> StepwiseProgram | None:
    mod = ast.parse(code)
    fns = [n for n in mod.body if isinstance(n, ast.FunctionDef)]
    if len(fns) != 1 or fns[0].args.args:
        return None
    fn = fns[0]

    raw_assigns: list[tuple[str, ast.AST, bool]] = []
    ret_node = None
    for st in fn.body:
        if isinstance(st, ast.Expr) and isinstance(st.value, ast.Constant):
            continue
        if isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name):
            raw_assigns.append((st.targets[0].id, st.value, False))
        elif isinstance(st, ast.AugAssign) and isinstance(st.target, ast.Name):
            fake = ast.BinOp(left=ast.Name(id=st.target.id, ctx=ast.Load()), op=st.op, right=st.value)
            raw_assigns.append((st.target.id, fake, True))
        elif isinstance(st, ast.Return) and st.value is not None:
            ret_node = st.value
            break
        else:
            return None
    if ret_node is None:
        return None

    # Use counts to pick multi-use (non-mutable preferred) names for persistent slots
    use_count: dict[str, int] = {}
    for _, val, _ in raw_assigns:
        for sub in ast.walk(val):
            if isinstance(sub, ast.Name):
                use_count[sub.id] = use_count.get(sub.id, 0) + 1
    for sub in ast.walk(ret_node):
        if isinstance(sub, ast.Name):
            use_count[sub.id] = use_count.get(sub.id, 0) + 1

    mutable = {nm for nm, _, is_mut in raw_assigns if is_mut}
    # Choose up to 8 non-literal variables with highest reuse for persistent local slots
    non_lit_names = list(dict.fromkeys(nm for nm, v, _ in raw_assigns if not _is_lit(v)))
    cand_names = sorted(non_lit_names, key=lambda x: (0 if (use_count.get(x, 0) >= 2 or x in mutable) else 1, -use_count.get(x, 0)))
    slot_names_set = set(cand_names[:8])
    slots = {nm: i for i, nm in enumerate(sorted(slot_names_set, key=lambda x: non_lit_names.index(x)))}

    # Sequential AST snapshot env: slot vars read as Name, non-slot vars inline as their AST expression
    cur_env: dict[str, ast.AST] = {}
    clean_stmts: list[tuple[str, ast.AST]] = []
    for nm, val, is_mut in raw_assigns:
        v_sub = _subst(val, cur_env)
        if nm in slots:
            # Skip trivial pure alias copy dst = src (substitute src directly downstream if src is a slot name)
            if isinstance(v_sub, ast.Name) and v_sub.id in slots and not is_mut:
                cur_env[nm] = ast.Name(id=v_sub.id, ctx=ast.Load())
                continue
            cur_env[nm] = ast.Name(id=nm, ctx=ast.Load())
            clean_stmts.append((nm, v_sub))
        else:
            cur_env[nm] = v_sub
    ret_sub = _subst(ret_node, cur_env)

    if not clean_stmts:
        # No local statements: wrap whole return expression as a single <exec> block
        clean_stmts = []

    # Group slot statements into blocks so we have <= max_blocks total (including final return block if separate)
    ret_needs_block = not (isinstance(ret_sub, ast.Name) and ret_sub.id in slots
                           and clean_stmts and clean_stmts[-1][0] == ret_sub.id)
    max_stmt_blocks = max(1, max_blocks - (1 if ret_needs_block else 0))
    n_stmts = len(clean_stmts)
    per_blk = max(1, math.ceil(max(1, n_stmts) / max_stmt_blocks))
    stmt_groups = [clean_stmts[i:i + per_blk] for i in range(0, n_stmts, per_blk)] if n_stmts else []

    # Build block token specs: list of (op_tokens list without EX/PRINT/END, ) executed sequentially in Interpreter
    block_op_specs: list[list[int]] = []
    for grp in stmt_groups:
        bt: list[int] = []
        for nm, v_sub in grp:
            tks, _n = _emit_expr(v_sub, slots)
            bt += tks + [A["<local.set>"], 48 + slots[nm]]
        last_nm = grp[-1][0]
        bt += [A["<local.get>"], 48 + slots[last_nm]]
        block_op_specs.append(bt)

    if ret_needs_block:
        rt_tks, _n = _emit_expr(ret_sub, slots)
        block_op_specs.append(rt_tks)
    # Ensure final block computes answer + <f.to_i> (when ans integer-valued) + <print> last
    # Evaluate Python answer first
    ns: dict = {"abs": abs, "int": int, "round": round, "min": min, "max": max, "math": math}
    try:
        exec(compile(mod, "<step_f32>", "exec"), ns, ns)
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
        ans_out: float | int = ai
    else:
        ans_out = round(float(ans), 6)

    # Execute & record trace tokens live so obs strings match Interpreter.pop_observations_meta() exactly
    q_clean = re.sub(r"^(?:Possible\s+answer|Student|Question|Problem)\s*:\s*", "", str(question).strip(), flags=re.I)
    q_clean = " ".join(q_clean.split())
    if len(q_clean) < 12 or len(q_clean) > 600:
        return None
    prompt = f"Q: {q_clean} A:"

    it = Interpreter(tok, vocab_size=VOCAB_SIZE_F32)
    ids = list(tok.encode(prompt))
    msk = [0] * len(ids)
    n_arith_ops = 0
    arith_set = {A[k] for k in ("<i32.add>", "<i32.sub>", "<i32.mul>", "<i32.div>", "<i32.rem>",
                                 "<f.add>", "<f.sub>", "<f.mul>", "<f.div>")}

    for b_idx, b_ops in enumerate(block_op_specs):
        is_last = (b_idx == len(block_op_specs) - 1)
        tail_tokens = ([A["<f.to_i>"]] if (is_last and ans_is_int) else [])
        model_tokens = [EX] + b_ops + tail_tokens + [PRINT]
        for t in model_tokens:
            if t not in it.valid_ids():
                return None
            it.feed(t)
            if it.error is not None or it.faults:
                return None
            ids.append(t)
            msk.append(1)
            if t in arith_set:
                n_arith_ops += 1
        # Capture observation tokens emitted by Interpreter for <print> (exact match to engine.py injection)
        obs_meta = it.pop_observations_meta()
        obs_str = "".join(s for s, _keep in obs_meta)
        if not obs_str or not it.out:
            return None
        obs_toks = tok.encode(obs_str)
        ids.extend(obs_toks)
        msk.extend([0] * len(obs_toks))
        # Emit <end>
        t_end = END
        if t_end not in it.valid_ids():
            return None
        it.feed(t_end)
        if it.error is not None or it.faults or it.in_exec:
            return None
        ids.append(t_end)
        msk.append(1)

    # Epilogue text + EOS
    ans_str = _fmt_ans(ans_out)
    ep_tokens = tok.encode(f" The answer is {ans_str}.") + [EOS_ID]
    for t in ep_tokens:
        it.feed(t)
        if it.error is not None:
            return None
        ids.append(t)
        msk.append(1)

    if it.in_exec or it.error is not None or it.faults:
        return None
    if not it.out or abs(float(it.out[-1]) - float(ans)) > 1e-5 * max(1.0, abs(float(ans))):
        return None
    # Final printed value must match answer (last block may print same final value)
    if abs(float(it.out[-1]) - float(ans_out)) > 1e-6:
        return None
    if n_arith_ops < min_ops:
        return None

    # Verify segment lengths after compaction expansion (lazy import to avoid cycles)
    import sys as _sys, os as _os
    _gpu_dir = _os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), "gpu_50m")
    if _gpu_dir not in _sys.path:
        _sys.path.insert(0, _gpu_dir)
    from f32_data import pack_ids_mask, expand_packed_trace
    packed = pack_ids_mask(ids, msk)
    segs = expand_packed_trace(packed)
    max_seg = max(len(s[0]) for s in segs) if segs else len(ids)
    if max_seg > max_seq_len:
        return None
    if not segs or not any(segs[-1][1]):
        return None

    return StepwiseProgram(question=q_clean, prompt=prompt, ids=ids, loss_mask=msk, ans=ans_out,
                           n_ops=n_arith_ops, n_blocks=len(block_op_specs), n_locals=len(slots),
                           n_segments=len(segs), max_seg_len=max_seg)


def make_stepwise_sft_dict(p: StepwiseProgram, fam: str = "stepwise_f32") -> dict:
    return {"fam": fam, "prompt": p.prompt, "ids": p.ids, "loss_mask": p.loss_mask}
