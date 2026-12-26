"""One-shot CLI for tiny-serve.

    python -m tinyserve.cli "compute the root of 4"
    python -m tinyserve.cli "expr: (12 + 34) * (20 - 8) =>"
    python -m tinyserve.cli "search: 0..63 =>" --secret 41
    python -m tinyserve.cli "<call:test>this function is called when a test value is requested</call>ad 4 to the test value" --tool test=10
    python -m tinyserve.cli "<call:fee>computes fee on x</call> compute fee of 20 plus 5" --tool "fee=x: x // 4"
"""
from __future__ import annotations

import argparse
import ast
import math

from .controllers import GreedyController, SamplingController
from .engine import TinyEngine
from .isa import make_probe_oracle


def _parse_tool_spec(spec: str):
    """Parse --tool name=10 (0-arg constant) or --tool 'name=x: 2*x+1' (1-arg safe expression)."""
    if "=" not in spec:
        raise ValueError(f"--tool expects name=value or name=x:expr, got {spec!r}")
    name, rhs = spec.split("=", 1)
    name, rhs = name.strip(), rhs.strip()
    if ":" not in rhs:
        val = int(rhs)
        return name, (lambda v=val: v)
    arg_name, expr_src = rhs.split(":", 1)
    arg_name = arg_name.strip()
    tree = ast.parse(expr_src.strip(), mode="eval")
    allowed_nodes = (
        ast.Expression, ast.BinOp, ast.UnaryOp, ast.Constant, ast.Name, ast.Load,
        ast.Add, ast.Sub, ast.Mult, ast.FloorDiv, ast.Mod, ast.Pow, ast.UAdd, ast.USub,
    )
    for node in ast.walk(tree):
        if not isinstance(node, allowed_nodes):
            raise ValueError(f"unsupported expression in --tool: {expr_src!r}")
        if isinstance(node, ast.Name) and node.id != arg_name:
            raise ValueError(f"unexpected variable {node.id!r} in --tool {spec!r}")
    code = compile(tree, "<tool>", "eval")
    return name, (lambda x, c=code, a=arg_name: int(eval(c, {"__builtins__": {}}, {a: int(x)})))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prompt")
    ap.add_argument("--sample", action="store_true", help="sampling (temp 0.8, top-k 50) instead of greedy")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_new", type=int, default=128)
    ap.add_argument("--weights", default="weights")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--unconstrained", action="store_true", help="disable static ISA grammar masking")
    ap.add_argument("--secret", type=int, default=None, help="override <call:probe> secret for search: 0..63 =>")
    ap.add_argument("--tool", action="append", default=[],
                    help="register external tool: name=INT (0-arg) or 'name=x: expr' (1-arg); repeatable")
    a = ap.parse_args()

    tools = {}
    if a.secret is not None:
        tools["probe"] = make_probe_oracle(a.secret)
    for spec in a.tool:
        k, fn = _parse_tool_spec(spec)
        tools[k] = fn

    eng = TinyEngine(a.weights, device=a.device, tools=tools or None)
    ctrl = SamplingController() if a.sample else GreedyController()
    res = eng.generate(a.prompt, ctrl, max_new=a.max_new, seed=a.seed, constrained=not a.unconstrained)
    print(f"prompt      : {a.prompt!r}")
    print(f"transcript  : {res.full_text}")
    print(f"output      : {res.output}   faults={res.faults}   success={res.success}  error={res.error}")
    print(f"observations: {res.observations}")
    print(f"trace       : {res.trace}")
    print(f"cost        : {res.cost} forward positions in {res.calls} calls  "
          f"(vocab {eng.cfg.vocab_size}, params {sum(p.numel() for p in eng.model.parameters()):,})")


if __name__ == "__main__":
    main()
