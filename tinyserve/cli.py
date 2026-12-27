"""One-shot & live-streaming CLI for tiny-serve.

    python -m tinyserve.cli "compute the root of 4"
    python -m tinyserve.cli "expr: (12 + 34) * (20 - 8) =>" --stream --delay 25
    python -m tinyserve.cli "gcd: 89 55 =>" --inspect
    python -m tinyserve.cli "search: 0..63 =>" --secret 41
    python -m tinyserve.cli "<call:test>this function is called when a test value is requested</call> add 4 to the test value" --tool test=10
    python -m tinyserve.cli "<call:gizmo>computes gizmo on x</call> compute gizmo of 10 plus 5" --tool "gizmo(x)=3*x+2"
"""
from __future__ import annotations

import argparse
import ast
import re
import sys
import time

from .controllers import GreedyController, SamplingController
from .engine import TinyEngine
from .isa import BASE, _trunc_div, _trunc_rem, make_probe_oracle

_TOOL_LHS_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)\s*(?:\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*\))?$")


def _eval_ast(node: ast.AST, arg_name: str | None, x: int) -> int:
    """Safe integer AST evaluator (zero eval(), matches JS safe expression parser)."""
    if isinstance(node, ast.Expression):
        return _eval_ast(node.body, arg_name, x)
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        return int(node.value)
    if isinstance(node, ast.Name):
        if arg_name is not None and node.id == arg_name:
            return int(x)
        raise ValueError(f"unexpected variable {node.id!r}")
    if isinstance(node, ast.UnaryOp):
        v = _eval_ast(node.operand, arg_name, x)
        if isinstance(node.op, ast.UAdd):
            return +v
        if isinstance(node.op, ast.USub):
            return -v
        raise ValueError(f"unsupported unary op {type(node.op).__name__}")
    if isinstance(node, ast.BinOp):
        a = _eval_ast(node.left, arg_name, x)
        b = _eval_ast(node.right, arg_name, x)
        if isinstance(node.op, ast.Add):
            return a + b
        if isinstance(node.op, ast.Sub):
            return a - b
        if isinstance(node.op, ast.Mult):
            return a * b
        if isinstance(node.op, ast.Div):
            return _trunc_div(a, b)
        if isinstance(node.op, ast.FloorDiv):
            if b == 0:
                raise ZeroDivisionError("div0")
            return a // b
        if isinstance(node.op, ast.Mod):
            return _trunc_rem(a, b)
        if isinstance(node.op, ast.Pow):
            if b < 0 or b >= 64:
                raise ValueError("exponent out of range")
            return a ** b
        raise ValueError(f"unsupported binary op {type(node.op).__name__}")
    raise ValueError(f"unsupported syntax {type(node).__name__}")


def _validate_ast(node: ast.AST, arg_name: str | None) -> None:
    """Validate AST statically (allows only safe integer arithmetic and optional arg_name)."""
    if isinstance(node, ast.Expression):
        _validate_ast(node.body, arg_name)
    elif isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        return
    elif isinstance(node, ast.Name):
        if arg_name is None or node.id != arg_name:
            raise ValueError(f"unexpected variable {node.id!r}")
    elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        _validate_ast(node.operand, arg_name)
    elif isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow)):
        _validate_ast(node.left, arg_name)
        _validate_ast(node.right, arg_name)
    else:
        raise ValueError(f"unsupported syntax {type(node).__name__}")


def _parse_tool_spec(spec: str):
    """Parse --tool specs in either JS or Python style:
        name=10            -> 0-arg constant (also supports safe constant exprs like name=2+8)
        name(x)=3*x+2      -> 1-arg safe integer expression (JS web app style)
        name=x: 3*x+2      -> 1-arg safe integer expression (Python CLI style)
    """
    if "=" not in spec:
        raise ValueError(f"--tool expects name=value, name(x)=expr, or name=x:expr, got {spec!r}")
    lhs, rhs = spec.split("=", 1)
    lhs, rhs = lhs.strip(), rhs.strip()
    m = _TOOL_LHS_RE.match(lhs)
    if not m:
        raise ValueError(f"invalid tool name in --tool {spec!r}")
    name, arg_name = m.group(1), m.group(2)

    if arg_name is None and ":" in rhs:
        arg_part, expr_src = rhs.split(":", 1)
        arg_name = arg_part.strip()
        if not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", arg_name):
            raise ValueError(f"invalid argument name {arg_name!r} in --tool {spec!r}")
        rhs = expr_src.strip()

    tree = ast.parse(rhs, mode="eval")
    _validate_ast(tree, arg_name)

    if arg_name is None:
        val = _eval_ast(tree, None, 0)
        return name, (lambda v=val: v)
    return name, (lambda x, t=tree, a=arg_name: _eval_ast(t, a, int(x)))


def _color_piece(ev: dict, use_color: bool) -> str:
    piece = ev["piece"]
    if not use_color:
        return piece
    if ev["type"] == "observation":
        code = "1;31" if ev.get("is_err") else "1;33"
        return f"\033[{code}m{piece}\033[0m"
    if piece in ("<exec>", "<end>"):
        return f"\033[1;35m{piece}\033[0m"
    if piece.startswith("<call"):
        return f"\033[1;34m{piece}\033[0m"
    if ev["id"] >= BASE:
        return f"\033[36m{piece}\033[0m"
    if ev.get("was_exec"):
        return f"\033[1;32m{piece}\033[0m"
    return piece


def _fmt_top5(top5: list[dict]) -> str:
    parts = []
    for item in top5[:5]:
        p = item["piece"].replace("\n", "\\n")
        parts.append(f"{p}:{item['prob']*100:.0f}%")
    return " ".join(parts)


def main():
    ap = argparse.ArgumentParser(description="tiny-serve inline-executing LLM inference CLI")
    ap.add_argument("prompt")
    ap.add_argument("--sample", action="store_true", help="shorthand for --temp 0.8")
    ap.add_argument("--temp", type=float, default=None, help="sampling temperature (0 = greedy)")
    ap.add_argument("--top_k", type=int, default=50, help="top-k for sampling (default: 50)")
    ap.add_argument("--top_p", type=float, default=None, help="optional nucleus top-p")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_new", type=int, default=220)
    ap.add_argument("--weights", default="weights")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--unconstrained", action="store_true", help="disable static ISA grammar masking")
    ap.add_argument("--no-compact-exec", action="store_true", help="keep full <exec>...<end> opcodes in context after <end>")
    ap.add_argument("--stream", action="store_true", help="stream tokens live to stdout")
    ap.add_argument("--inspect", action="store_true", help="print step-by-step stack, locals, and top-5 probs")
    ap.add_argument("--step", action="store_true", help="pause after each token (Enter=step, c=continue, q=quit)")
    ap.add_argument("--delay", type=int, default=0, help="animation delay in ms per token (with --stream)")
    ap.add_argument("--no-color", action="store_true", help="disable ANSI colors in --stream mode")
    ap.add_argument("--secret", type=int, default=None, help="override <call>probe secret for search: 0..63 =>")
    ap.add_argument("--tool", action="append", default=[],
                    help="register external tool: name=INT, 'name(x)=expr', or 'name=x: expr' (repeatable)")
    a = ap.parse_args()

    tools = {}
    if a.secret is not None:
        tools["probe"] = make_probe_oracle(a.secret)
    for spec in a.tool:
        k, fn = _parse_tool_spec(spec)
        tools[k] = fn

    temp = a.temp if a.temp is not None else (0.8 if a.sample else 0.0)
    ctrl = (
        SamplingController(temp=temp, top_k=a.top_k, top_p=a.top_p)
        if temp > 0 else GreedyController()
    )

    eng = TinyEngine(a.weights, device=a.device, tools=tools or None)
    if a.no_compact_exec:
        eng.compact_exec = False
    use_color = (not a.no_color) and sys.stdout.isatty()
    res = None

    if a.inspect or (a.step and not a.stream):
        print(f"prompt: {a.prompt!r}")
        step = 0
        stepping = a.step
        for ev in eng.stream(a.prompt, ctrl, max_new=a.max_new, seed=a.seed,
                             constrained=not a.unconstrained, include_top5=True):
            if ev["type"] == "done":
                res = ev["result"]
                break
            step += 1
            if ev["type"] == "compact":
                print(f"  {step:3d} [CMP ] evicted {ev['evicted']} ISA tok -> kept {ev['kept']!r}  (ctx={ev['context_pos']} pos)")
            elif ev["type"] == "observation":
                tag = "ERR " if ev["is_err"] else ("OBS " if ev.get("ephemeral") else "OUT ")
                print(f"  {step:3d} [{tag}] {ev['piece']!r:<16} stack={ev['stack']} out={ev['out']}")
            else:
                mode = "EXEC" if ev["in_exec"] else "TEXT"
                nz = {i: v for i, v in enumerate(ev["locals"]) if v != 0}
                loc_str = f" locals={nz}" if nz else ""
                print(f"  {step:3d} [{mode}] {ev['piece']!r:<16} stack={str(ev['stack']):<14}{loc_str}  top5=[{_fmt_top5(ev['top5'])}]")
            if stepping and ev.get("piece") != "<|endoftext|>":
                try:
                    cmd = input("  [Enter=step, c=continue, q=quit] ").strip().lower()
                except EOFError:
                    cmd = "c"
                if cmd == "c":
                    stepping = False
                elif cmd == "q":
                    return
    elif a.stream:
        sys.stdout.write(a.prompt)
        sys.stdout.flush()
        stepping = a.step
        for ev in eng.stream(a.prompt, ctrl, max_new=a.max_new, seed=a.seed,
                             constrained=not a.unconstrained, include_top5=False):
            if ev["type"] == "done":
                res = ev["result"]
                break
            if ev["type"] == "compact":
                continue
            if ev["piece"] == "<|endoftext|>":
                continue
            sys.stdout.write(_color_piece(ev, use_color))
            sys.stdout.flush()
            if stepping:
                try:
                    cmd = input(" ").strip().lower()
                except EOFError:
                    cmd = "c"
                if cmd == "c":
                    stepping = False
                elif cmd == "q":
                    sys.stdout.write("\n")
                    return
            elif a.delay > 0:
                time.sleep(a.delay / 1000.0)
        sys.stdout.write("\n\n")
    else:
        res = eng.generate(a.prompt, ctrl, max_new=a.max_new, seed=a.seed, constrained=not a.unconstrained)

    tok_s = (res.cost / (res.elapsed_ms / 1000.0)) if res.elapsed_ms > 0 else 0.0
    print(f"prompt      : {a.prompt!r}")
    print(f"transcript  : {res.full_text}")
    if res.compacted_tokens > 0:
        print(f"context     : {res.context_text!r}  (active {res.context_pos} pos, evicted {res.compacted_tokens} ISA tok)")
    print(f"output      : {res.output}   faults={res.faults}   success={res.success}  error={res.error}")
    print(f"observations: {res.observations}")
    print(f"trace       : {res.trace}")
    print(f"cost        : {res.cost} forward positions in {res.calls} calls  "
          f"({res.elapsed_ms:.1f} ms, {tok_s:.0f} tok/s | vocab {eng.cfg.vocab_size}, "
          f"params {sum(p.numel() for p in eng.model.parameters()):,})")


if __name__ == "__main__":
    main()
