"""Verify float-capable clean compiler yield, variable faithfulness, and VM exactness."""
import ast
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tinyllmvm.tokenizer import BPETokenizer
from tinyllmvm.isa import Interpreter, VOCAB_SIZE_F32, ACTION_ID, BASE
from tinyllmvm.clean_compiler_f32 import compile_f32_program, make_f32_sft_dict


def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    tok_path = os.path.join(root, "weights_50m_pretrain/tokenizer.json")
    tok = BPETokenizer.load(tok_path if os.path.exists(tok_path) else os.path.join(root, "weights_10m/tokenizer.json"))

    # 1. Hand-built exact-decimal and non-integer examples
    cases = [
        ("A dress costs $50 with a 25% discount. How much does Julie pay?",
         "def f():\n    price = 50\n    disc = price * 0.25\n    result = price - disc\n    return result\n", 37.5),
        ("Five items at $0.5 and five more at $0.5. Total?",
         "def f():\n    a = 5 * 0.5\n    b = 5 * 0.5\n    return a + b\n", 5),
        ("A rope of 10 m is shared by 4 people. Length each?",
         "def f():\n    n = 10\n    k = 4\n    return n / k\n", 2.5),
        ("A person earns $400000 a year, saves 0.2 of it. Savings?",
         "def f():\n    salary = 400000\n    saved = salary * 0.2\n    return saved\n", 80000),
        ("Ratio 2:1 split of 500, first share?",
         "def f():\n    t = 500\n    a = t * (2 / 3)\n    return a\n", 500 * (2 / 3)),
    ]
    src_literals = {}
    for q, code, expected in cases:
        p = compile_f32_program(tok, q, code, min_ops=1)
        assert p is not None, f"failed to compile {q}"
        assert abs(p.ans - expected) < 1e-5
        # Verify every <i32.const> literal or <f.const> immediate originates from source literals or index digits,
        # never from an evaluated computed value: verify AST purely literal constants set superset of i32 consts used in exprs.
        mod = ast.parse(code)
        lit_vals = {n.value for n in ast.walk(mod) if isinstance(n, ast.Constant) and isinstance(n.value, int)}
        # Extract all i32.const immediates inside <exec> from token stream and assert in source literals (or derived numerators like 400000/10?)
        ids, masks = p.ids, p.loss_mask
        i = 0
        i32_consts = []
        while i < len(ids):
            if masks[i] == 1 and ids[i] == ACTION_ID["<i32.const>"]:
                j = i + 1
                ds = ""
                while j < len(ids) and masks[j] == 1 and 48 <= ids[j] <= 57:
                    ds += chr(ids[j])
                    j += 1
                if ds:
                    i32_consts.append(int(ds))
            i += 1
        # All i32.const immediates must be source literals (no computed value substitution)
        for v in i32_consts:
            assert v in lit_vals, f"non-source literal {v} found in trace; source lits={lit_vals}"
        # Independent Interpreter verification
        it = Interpreter(tok, vocab_size=VOCAB_SIZE_F32)
        for t, m in zip(ids, masks):
            if m == 1 and t != 1023:
                assert t in it.valid_ids()
                it.feed(t)
                assert it.error is None and not it.faults
        assert abs(float(it.out[-1]) - expected) < 1e-4
        assert not it.in_exec
        d = make_f32_sft_dict(p)
        assert len(d["ids"]) == len(d["loss_mask"])
    print(f"[OK] {len(cases)} targeted float trace cases verified (grammar masks, 0 faults, exact values, source-literal-only consts)")

    # 2. Multi-use variable local preservation check (no computed-value const inlining)
    code_multi = (
        "def f():\n"
        "    rate = 7\n"
        "    hours = 13\n"
        "    total = rate * hours\n"
        "    tax = total * 0.1\n"
        "    result = total + tax\n"
        "    return result\n"
    )
    pm = compile_f32_program(tok, "Rate 7, 13 hours, plus 10% tax on total, result?", code_multi, min_ops=2)
    assert pm is not None
    assert pm.n_locals >= 1  # multi-use `total` materialized into a local slot
    assert abs(pm.ans - (91 + 9.1)) < 1e-4

    print("[OK] multi-use variable local materialization and exact float tax verified")


if __name__ == "__main__":
    main()
