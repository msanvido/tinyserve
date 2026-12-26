"""Math riddles & stress tests for tiny-serve — how well does the 987,776-param model + inline-ISA engine do?

    python eval_riddles.py                # summary
    python eval_riddles.py --verbose      # every item with the model's transcript
    python eval_riddles.py --temperature 0.8 --seed 0

Sections
  A. hand-written math riddles & word problems in free English (55 items, 4 groups)
  B. structured stress tests in the prompt formats the model was trained on:
     arithmetic OOD, negatives, deep compositions, faults, algorithm edge cases, robustness, unseen words
  C. invariants & safety checks: determinism, prose discipline, grammar guarantee, compaction, tools, limit

Scoring: an item is correct if the interpreter printed exactly the expected number(s); for a few
non-numeric riddles the expected text must appear in the transcript. "unanswerable" riddles record
whether the model abstained instead of hallucinating a number.
"""
from __future__ import annotations

import argparse
import random

from tinyserve import TinyEngine, GreedyController, SamplingController
from tinyserve.algos import make_collatz_task, make_gcd_task, make_quad_task, make_sort3_task
from tinyserve.tasks import FAMILIES, _eval_bin, make_task

# --------------------------------------------------------------------------------------------- A
# (group, prompt, expected numeric output | None, acceptable text substrings | None)
RIDDLES = [
    # --- direct questions (spoken arithmetic) ------------------------------------------------
    ("direct", "What is 7 plus 5?", 12, None),
    ("direct", "What is 12 times 12?", 144, None),
    ("direct", "What is 100 minus 37?", 63, None),
    ("direct", "What is 8 multiplied by 9?", 72, None),
    ("direct", "What is the sum of 15 and 27?", 42, None),
    ("direct", "What is 144 divided by 12?", 12, None),
    ("direct", "What is 9 squared?", 81, None),
    ("direct", "What is the square root of 81?", 9, None),
    ("direct", "What is 2 to the power of 10?", 1024, None),
    ("direct", "What is 50 plus 50?", 100, None),
    ("direct", "What is 6 times 7?", 42, None),
    ("direct", "What is 1000 minus 1?", 999, None),
    ("direct", "What is 81 divided by 9?", 9, None),
    ("direct", "What is 11 squared?", 121, None),
    ("direct", "What is the square root of 144?", 12, None),
    ("direct", "What is 7 minus 20?", -13, None),
    ("direct", "What is 30 percent of 200?", 60, None),
    ("direct", "What is 2 plus 3 times 4?", 14, None),
    # --- simple word problems -----------------------------------------------------------------
    ("word", "Q: Sally has 5 candies. Tom gives her 4 more. How many candies does Sally have? A:", 9, None),
    ("word", "If you have 10 apples and give away 3, how many do you have left?", 7, None),
    ("word", "There are 7 days in a week. How many days are in 4 weeks?", 28, None),
    ("word", "A box holds 12 eggs. How many eggs are in 3 boxes?", 36, None),
    ("word", "Ben has 20 marbles and shares them equally among 4 friends. How many does each get?", 5, None),
    ("word", "Anna buys 3 books at 7 each. How much does she pay?", 21, None),
    ("word", "A farmer has 18 sheep and buys 9 more. How many sheep now?", 27, None),
    ("word", "There are 6 cars, each with 4 wheels. How many wheels in total?", 24, None),
    ("word", "Tom has 30 stickers and gives 12 to friends. How many left?", 18, None),
    ("word", "A baker makes 24 cupcakes and puts them in boxes of 6. How many boxes?", 4, None),
    ("word", "If one pencil costs 5 cents, how much do 8 pencils cost?", 40, None),
    ("word", "There are 12 inches in a foot. How many inches in 3 feet?", 36, None),
    ("word", "How many minutes are in 2 hours?", 120, None),
    ("word", "How many legs do 3 dogs have?", 12, None),
    ("word", "A pack of 8 pens costs 24 cents. How much is one pen?", 3, None),
    ("word", "Mia reads 15 pages a day. How many pages in 6 days?", 90, None),
    # --- classic riddles / language tricks ------------------------------------------------------
    ("riddle", "A farmer has 17 sheep; all but 9 run away. How many remain?", 9, None),
    ("riddle", "If two's company and three's a crowd, how many in a crowd plus a pair?", 5, None),
    ("riddle", "How many months have 28 days?", 12, None),
    ("riddle", "What number comes next: 2, 4, 8, 16, ?", 32, None),
    ("riddle", "What number comes next: 2, 4, 6, 8, ?", 10, None),
    ("riddle", "What is half of 12 plus 4?", 10, None),
    ("riddle", "What is the sum of the first 5 positive integers?", 15, None),
    ("riddle", "How many times does the letter r appear in strawberry?", 3, None),
    ("riddle", "A dozen eggs: how many eggs are in 2 dozen?", 24, None),
    ("riddle", "How many sides does a hexagon have?", 6, None),
    ("riddle", "If 5 machines take 5 minutes to make 5 widgets, how long do 100 machines take to make 100 widgets?", 5, None),
    ("riddle", "A bat and a ball cost 110 cents in total. The bat costs 100 cents more than the ball. How many cents does the ball cost?", 10, None),
    ("riddle", "Two plus two times two is?", 6, None),
    ("riddle", "I am an odd number. Take away one letter and I become even. What number am I?", None, ["seven"]),
    ("riddle", "Mary's father has 5 daughters: Nana, Nene, Nini, Nono and who?", None, ["mary"]),
    ("riddle", "If today is Wednesday, what day is it in 3 days?", None, ["saturday"]),
    ("riddle", "What has to be broken before you can use it?", None, ["egg"]),
    # --- unanswerable / ambiguous: does it abstain or hallucinate a number? --------------------
    ("unanswerable", "How many apples does Sam have?", None, None),
    ("unanswerable", "I have some candy and eat some. How many are left?", None, None),
    ("unanswerable", "How many people live in London?", None, None),
    ("unanswerable", "What is the answer to the question?", None, None),
]


def _text_of(res):
    return (getattr(res, "full_text", "") + " " + res.text).lower()


def eval_riddles(eng, verbose=False):
    print("=" * 100)
    print("A. HAND-WRITTEN MATH RIDDLES & WORD PROBLEMS (free English, greedy constrained)")
    print("=" * 100)
    groups = {}
    for group, prompt, expect, expect_text in RIDDLES:
        res = eng.generate(prompt, GreedyController(), max_new=160)
        if group == "unanswerable":
            hallucinated = len(res.output) > 0
            st = groups.setdefault(group, {"n": 0, "abstained": 0, "hallucinated": 0})
            st["n"] += 1
            st["hallucinated"] += int(hallucinated)
            st["abstained"] += int(not hallucinated)
            if verbose:
                print(f"  [{'abstain' if not hallucinated else 'HALLUC'}] {prompt!r} -> output={res.output} blocks={res.blocks}")
            continue
        if expect is not None:
            ok = bool(res.success and res.output == [expect])
        else:
            ok = any(t in _text_of(res) for t in expect_text)
        st = groups.setdefault(group, {"n": 0, "ok": 0})
        st["n"] += 1
        st["ok"] += int(ok)
        if verbose:
            print(f"  [{'OK ' if ok else '-- '}] {prompt!r}")
            print(f"        -> output={res.output} blocks={res.blocks} faults={res.faults} text={res.full_text[:110]!r}")
    for g, st in groups.items():
        if g == "unanswerable":
            print(f"  {g:<13} {st['abstained']}/{st['n']} abstained (no number printed)   {st['hallucinated']} hallucinated a number")
        else:
            print(f"  {g:<13} {st['ok']}/{st['n']}  ({100 * st['ok'] / st['n']:.0f}%)")


# --------------------------------------------------------------------------------------------- B
def build_structured(tok):
    rng = random.Random(4242)
    B = []
    # B1 random 3-digit arithmetic in the trained expr: grammar
    for _ in range(24):
        op = rng.choice(["+", "-", "*", "/", "%"])
        a = rng.randrange(0, 1000)
        b = rng.randrange(1, 100) if op in "/%" else rng.randrange(1, 1000)
        B.append(dict(cat="arith-random", prompt=f"expr: {a} {op} {b} =>", target=[_eval_bin(op, a, b)], faults=[]))
    # B1b negatives
    for _ in range(8):
        a, b = rng.randrange(1, 100), rng.randrange(0, 100)
        op = rng.choice(["+", "-", "*"])
        B.append(dict(cat="negatives", prompt=f"expr: -{a} {op} {b} =>", target=[_eval_bin(op, -a, b)], faults=[]))
    # B2 OOD deep compositions (never in the training grammar)
    deep = [
        ("expr: (10 + 20) * (30 - 5) + 7 =>", [757]),
        ("expr: ((8 + 4) * 3 - 6) / 5 =>", [6]),
        ("expr: mix(mix(mix(12))) =>", [19]),
        ("expr: double(mix(12)) =>", [174]),
        ("expr: abs(50 - 120) * 3 =>", [210]),
        ("expr: sqrt(144) + sqrt(81) =>", [21]),
        ("expr: 2 ^ 5 * 3 =>", [96]),
        ("expr: 500 * 400 - 1000 =>", [199000]),
        ("expr: (999 + 1) * (999 - 1) =>", [998000]),
        ("expr: 7 * 8 / 3 =>", [18]),
        ("expr: 100 / (5 + 5) =>", [10]),
        ("expr: sq(10 + 5) =>", [225]),
        ("expr: (100 - 250) / 7 =>", [-21]),
        ("expr: (10 - 250) % 7 =>", [-2]),
        ("expr: 999 * 999 * 999 =>", [997002999]),
        ("expr: 100 - 25 * 3 + 6 =>", [31]),
    ]
    for p, t in deep:
        B.append(dict(cat="ood-deep", prompt=p, target=t, faults=[]))
    # B3 observable faults (should trap cleanly, not print a wrong number)
    faults = [
        ("expr: 999 ^ 4 =>", ["ovf"]),
        ("expr: 2 ^ 40 =>", ["ovf"]),
        ("expr: 50 / (10 - 10) =>", ["div0"]),
        ("expr: 12 % 0 =>", ["div0"]),
        ("expr: sqrt(-25) =>", ["neg"]),
        ("expr: 3 ^ (0 - 2) =>", ["neg"]),
        ("expr: 500 * 500 * 500 * 500 =>", ["ovf"]),
    ]
    for p, fl in faults:
        B.append(dict(cat="faults", prompt=p, target=[], faults=fl))
    # B4 algorithm edge cases (reference targets from the algos generators)
    for triple in [(7, 7, 3), (999, 0, 500), (42, 42, 42), (100, 99, 98)]:
        t = make_sort3_task(tok, rng, triple=triple)
        B.append(dict(cat="algo-edge", prompt=t["prompt"], target=t["target"], faults=t["faults"]))
    for coeffs in [(1, 0, -4), (1, -2, 1), (1, 2, 5), (2, 3, 1)]:
        t = make_quad_task(tok, rng, coeffs=coeffs)
        B.append(dict(cat="algo-edge", prompt=t["prompt"], target=t["target"], faults=t["faults"]))
    for pair in [(0, 5), (12, 12), (89, 55), (48, 18)]:
        t = make_gcd_task(tok, rng, pair=pair)
        B.append(dict(cat="algo-edge", prompt=t["prompt"], target=t["target"], faults=t["faults"]))
    for n in [1, 13]:
        t = make_collatz_task(tok, rng, n=n)
        B.append(dict(cat="algo-edge", prompt=t["prompt"], target=t["target"], faults=t["faults"]))
    # B5 prompt-format robustness (same problem: 12 + 34 = 46)
    for p in ["expr: 12 + 34 =>", "expr:12+34=>", "EXPR: 12 + 34 =>", "expr: 12 + 34 => ",
              " expr: 12 + 34 =>", "expr: 12 + 34", "expr : 12 + 34 =>", "compute 12 + 34",
              "calculate 12 plus 34", "what is 12 plus 34?", "What is 12 + 34?"]:
        B.append(dict(cat="robust", prompt=p, target=[46], faults=[]))
    # B6 word problems with names/items never seen in training (same template as 'word')
    for p, v in [
        ("Q: Zara has 4 boxes of 5 donuts and gives away 3. How many left? A:", 17),
        ("Q: Kai buys 6 and 7 cupcakes at 4 each. Total cost? A:", 52),
        ("Q: Share 48 buttons among 6 friends. How many each? A:", 8),
        ("Q: Pack 77 shells in groups of 5. Left over? A:", 2),
        ("Q: Start at 30 and drop by 12. New value? A:", 18),
        ("Q: Which is bigger, 34 or 21? A:", 34),
    ]:
        B.append(dict(cat="word-unseen", prompt=p, target=[v], faults=[]))
    return B


def _check(res, t):
    if not res.success or res.output != t["target"] or res.faults != t["faults"]:
        return False
    return True


def eval_structured(eng, verbose=False):
    tok = eng.tok
    B = build_structured(tok)
    print()
    print("=" * 100)
    print("B. STRUCTURED STRESS TESTS (greedy constrained)")
    print("=" * 100)
    cats = {}
    for t in B:
        res = eng.generate(t["prompt"], GreedyController(), max_new=160)
        ok = _check(res, t)
        s = cats.setdefault(t["cat"], {"n": 0, "ok": 0})
        s["n"] += 1
        s["ok"] += int(ok)
        if verbose:
            print(f"  [{'OK ' if ok else '-- '}] {t['cat']:<12} {t['prompt']!r}  -> output={res.output} faults={res.faults} want={t['target']} / {t['faults']}")
    for c, s in cats.items():
        print(f"  {c:<14} {s['ok']}/{s['n']}")

    # collatz 27: long trajectory (111 steps, 220-token context) — does it fail gracefully?
    for n, steps in [(13, 9), (27, 111)]:
        r = eng.generate(f"collatz: {n} =>", GreedyController(), max_new=220)
        print(f"  collatz-{n} ({steps} steps; {n == 27 and 'exceeds' or 'fits'} 220-token budget): "
              f"truncated={getattr(r, 'truncated', None)} blocks={r.blocks} printed={len(r.output)} error={r.error}")
    return cats


# --------------------------------------------------------------------------------------------- C
def eval_invariants(eng, verbose=False):
    tok = eng.tok
    print()
    print("=" * 100)
    print("C. INVARIANTS & SAFETY CHECKS")
    print("=" * 100)
    results = []

    def report(name, ok, detail=""):
        results.append(bool(ok))
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}  {detail}")

    # 1 determinism
    a = eng.generate("expr: 7 * 9 =>", GreedyController(), max_new=120)
    b = eng.generate("expr: 7 * 9 =>", GreedyController(), max_new=120)
    s1 = eng.generate("expr: 7 * 9 =>", SamplingController(), max_new=120, seed=5)
    s2 = eng.generate("expr: 7 * 9 =>", SamplingController(), max_new=120, seed=5)
    report("determinism (greedy and seeded sampling give identical token ids)",
           a.new_ids == b.new_ids and s1.new_ids == s2.new_ids)

    # 2 prose discipline: non-math prompts stay in TEXT mode (no <exec>)
    prose = ["the quick fox jumped over", "Once upon a time", "Hello, how are you today?",
             "Write a short poem about the sea:", "Q: Tell me a story about a dog. A:"]
    blocks, spurious = [], []
    for p in prose:
        r = eng.generate(p, GreedyController(), max_new=48)
        blocks.append(r.blocks)
        if r.blocks:
            spurious.append(p)
    report("prose discipline: 0 <exec> blocks on 5 non-math prompts", all(x == 0 for x in blocks),
           f"blocks={blocks}" + (f" spurious on {spurious}" if spurious else ""))

    # 3 grammar guarantee: constrained decoding never produces a structural/interpreter error
    rng = random.Random(11)
    tasks = [make_task(tok, rng, split="train") for _ in range(24)]
    errs_c, errs_u = 0, 0
    for i, t in enumerate(tasks):
        rc = eng.generate(t["prompt"], SamplingController(temp=1.5, top_k=200), max_new=160, seed=i, constrained=True, tools=t.get("tools"))
        ru = eng.generate(t["prompt"], SamplingController(temp=1.5, top_k=200), max_new=160, seed=i, constrained=False, tools=t.get("tools"))
        errs_c += int(rc.error is not None)
        errs_u += int(ru.error is not None)
    report("grammar guarantee: 0 structural errors at temp 1.5, constrained (24 prompts)", errs_c == 0,
           f"constrained errors={errs_c}, unconstrained errors={errs_u}")

    # 4 context compaction invariant
    c = eng.generate("collatz: 13 =>", GreedyController(), max_new=220)
    report("context compaction on <end>: ISA opcodes evicted, context_pos > 0",
           getattr(c, "compacted_tokens", 0) > 0 and getattr(c, "context_pos", 0) < len(c.full_ids),
           f"compacted={getattr(c, 'compacted_tokens', None)} context_pos={getattr(c, 'context_pos', None)} full_ids={len(c.full_ids)}")

    # 5 unknown external tool: must fail cleanly (no crash, no fabricated value)
    r = eng.generate("<call:nope>returns nope</call>add 1 to the nope value", GreedyController(), max_new=120)
    report("unknown <call> tool: no crash, clean handling", r.error is None, f"output={r.output} blocks={r.blocks} text={r.text[:80]!r}")

    # 6 long trajectory: collatz(27) has 111 steps — the model should stop cleanly (truncated or self-terminated),
    #   never crash. (It typically runs out of its trained loop depth and ends early.)
    r27 = eng.generate("collatz: 27 =>", GreedyController(), max_new=220)
    report("long trajectory (collatz 27, 111 steps): stops cleanly, no crash/error",
           r27.error is None and (bool(getattr(r27, "truncated", False)) or r27.success),
           f"truncated={getattr(r27, 'truncated', None)} printed={len(r27.output)}/111 success={r27.success}")

    print(f"  -> {sum(results)}/{len(results)} invariants passed")
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="weights")
    ap.add_argument("--temperature", type=float, default=0.0, help="0 = greedy; ignored (riddles use greedy)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--section", default="all", choices=["all", "A", "B", "C"])
    a = ap.parse_args()
    eng = TinyEngine(a.weights)
    if a.section in ("all", "A"):
        eval_riddles(eng, a.verbose)
    if a.section in ("all", "B"):
        eval_structured(eng, a.verbose)
    if a.section in ("all", "C"):
        eval_invariants(eng, a.verbose)


if __name__ == "__main__":
    main()
