"""Label-free, local-RPN synthetic word-problem generator targeting measured residual failures:
- rate x count operand pairing (interleaved mention order so model can't just pair adjacent locals),
- exact decimal prices ($0.5, $0.8, $0.25, ...) and fractions (half, a third, 2/3, 3/4),
- spelled-out numbers (one..fifty) and 'twice'/'double',
- multi-entity additive changes (two people each age +y -> +2*y, not +y),
- inverse subtraction / missing-change direction (SVAMP-style contrasts),
- percentage on correct base quantity (grounding the whole total before p%).

Each generator returns (question, python_code) which is compiled and VM-verified by
`clean_compiler.compile_clean_program` — no value table in compiler, no text labels before `<exec>`.
"""
from __future__ import annotations

from fractions import Fraction
import random

from .clean_compiler import compile_clean_program, make_sft_dict

NAMES = ["Maya", "Leo", "Sam", "Nora", "Eli", "Zoe", "Ben", "Anna", "Tom", "Mia",
         "Liam", "Olivia", "Noah", "Emma", "Lucas", "Sofia", "Ethan", "Chloe"]
ITEMS = [
    ("pens", "pencil case"), ("apples", "oranges"), ("muffins", "croissants"),
    ("notebooks", "markers"), ("roses", "tulips"), ("cupcakes", "cookies"),
    ("tickets", "passes"), ("marbles", "beads"), ("shirts", "hats"),
]
PRON = {
    "Maya": "she", "Nora": "she", "Anna": "she", "Mia": "she", "Zoe": "she", "Olivia": "she", "Emma": "she", "Sofia": "she", "Chloe": "she",
}
WORDS = {
    1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight",
    9: "nine", 10: "ten", 11: "eleven", 12: "twelve", 13: "thirteen", 14: "fourteen", 15: "fifteen",
    16: "sixteen", 17: "seventeen", 18: "eighteen", 19: "nineteen", 20: "twenty", 24: "twenty-four",
    30: "thirty", 40: "forty", 50: "fifty", 60: "sixty", 80: "eighty", 100: "one hundred",
}


def _code(lines: list[str]) -> str:
    body = "\n".join(f"    {ln}" for ln in lines + ["return result"])
    return f"def simple_math_problem() -> int:\n{body}\n"


def gen_pair(rng: random.Random) -> tuple[str, str]:
    sch = rng.randrange(10)
    if sch == 0:
        # Rate-count pairing with interleaved mention order
        (ia, ib) = rng.choice(ITEMS)
        pa = rng.choice([3, 4, 6, 7, 8, 9, 11, 12, 15])
        pb = rng.choice([5, 8, 10, 14, 20])
        if pb == pa:
            pb += 3
        nA, nB = rng.randint(6, 40), rng.randint(5, 35)
        nm = rng.choice(NAMES)
        mode = rng.randrange(3)
        if mode == 0:
            q = f"One pack of {ia} costs ${pa} and one pack of {ib} costs ${pb}. {nm} buys {nA} packs of {ia} and {nB} packs of {ib}. How much does {nm} spend in total?"
            lines = [f"pa = {pa}", f"pb = {pb}", f"na = {nA}", f"nb = {nB}", "ca = na * pa", "cb = nb * pb", "result = ca + cb"]
        elif mode == 1:
            q = f"{nm} buys {nB} packs of {ib} at ${pb} each and {nA} packs of {ia} at ${pa} each. What is the total cost?"
            lines = [f"nb = {nB}", f"pb = {pb}", f"na = {nA}", f"pa = {pa}", "cb = nb * pb", "ca = na * pa", "result = cb + ca"]
        else:
            q = f"A {ia[:-1] if ia.endswith('s') else ia} costs ${pa} and a {ib} costs ${pb}. For a class party, {nm} orders {nA} {ia} and also {nB} {ib}. Find the combined price."
            lines = [f"n = {nA}", f"a = {pa}", f"m = {nB}", f"b = {pb}", "result = n * a + m * b"]
        return q, _code(lines)

    if sch == 1:
        # Decimal price exact integer total: price 0.8 * count (count multiple of 5)
        prices = [("0.5", 2), ("0.8", 5), ("0.25", 4), ("0.75", 4), ("0.4", 5), ("0.2", 5), ("0.6", 5), ("1.5", 2), ("1.25", 4)]
        ptxt, denom = rng.choice(prices)
        mult = rng.randint(3, 25)
        cnt = denom * mult
        nm = rng.choice(NAMES)
        what = rng.choice(["lollipops", "apples", "erasers", "stickers", "candy bars", "balloons"])
        lines = [f"count = {cnt}", f"cost = count * {ptxt}", "result = cost"]
        q = f"Each {what[:-1] if what.endswith('s') else what} costs ${ptxt}. How much will {nm} pay for {cnt} of them?"
        return q, _code(lines)

    if sch == 2:
        # Two decimal item rates combined: n1*pa + n2*pb (choose n1,n2 so each term integer)
        p1, d1 = rng.choice([("0.5", 2), ("0.8", 5), ("0.25", 4), ("0.75", 4), ("0.2", 5)])
        p2, d2 = rng.choice([("1.5", 2), ("0.4", 5), ("1.2", 5), ("0.75", 4), ("2.5", 2)])
        n1, n2 = d1 * rng.randint(3, 20), d2 * rng.randint(3, 20)
        ia, ib = rng.choice(ITEMS)
        nm = rng.choice(NAMES)
        lines = [f"a = {n1}", f"b = {p1}", f"c = {n2}", f"d = {p2}", "x = a * b", "y = c * d", "result = x + y"]
        q = f"{ia.capitalize()} cost ${p1} each and {ib} cost ${p2} each. {nm} buys {n1} {ia} and {n2} {ib}. What is the total spent?"
        return q, _code(lines)

    if sch == 3:
        # Fraction share with spelled fraction words
        num, den, fword = rng.choice([
            (1, 2, "half"), (1, 3, "a third"), (2, 3, "two thirds"), (1, 4, "a quarter"),
            (3, 4, "three quarters"), (1, 5, "one fifth"), (2, 5, "two fifths"),
        ])
        k = rng.randint(4, 30)
        start = den * k
        nm = rng.choice(NAMES)
        pron = PRON.get(nm, "he")
        q = rng.choice([
            f"{nm} had {start} stickers and gave away {fword} of them. How many stickers does {pron} have left?",
            f"Out of {start} apples in a basket, {nm} ate {fword}. How many apples are left?",
        ])
        lines = [f"total = {start}", f"used = total * {num} // {den}", "result = total - used"]
        return q, _code(lines)

    if sch == 4:
        # Multi-entity aging / equal growth -> +k*y (not +y once)
        k = rng.choice([2, 3])
        ppl = "two" if k == 2 else "three"
        s = rng.choice([12, 20, 24, 30, 36, 40, 50])
        y = rng.choice([3, 5, 8, 10, 12, 15])
        nm1, nm2 = rng.sample(NAMES, 2)
        q = rng.choice([
            f"The sum of the ages of {nm1} and {nm2} is {s}. What will be the sum of their ages in {y} years?",
            f"{nm1} and {nm2} currently have {s} books together. Each of them buys {y} more books every year. How many books will they own together after 1 year?" if y != 1 else f"{nm1} and {nm2} together have {s} coins. If each of them gets {y} more coins, how many coins will they have in all?",
        ])
        # keep consistent: use pure additive version for clear semantics
        q = f"{nm1} and {nm2} have {s} marbles together. If each of them receives {y} more marbles, how many marbles do they have in total now?"
        if k == 3:
            q = f"{nm1}, {nm2}, and their friend Sam have {s} shells altogether. If each of the {ppl} friends gets {y} additional shells, how many shells do they have together?"
            # fix friend naming avoid Sam duplicate
            q = f"A group of {ppl} friends has {s} shells altogether. Each friend collects {y} more shells. How many shells does the group have now?"
        else:
            q = f"{nm1} and {nm2} have {s} marbles together. If each of them receives {y} more marbles, how many marbles do they have in total now?"
        lines = [f"total = {s}", f"add_each = {y}", f"k = {k}", "added = k * add_each", "result = total + added"]
        return q, _code(lines)

    if sch == 5:
        # Spelled-out small numbers in multi-step expression
        vals = [rng.choice([5, 7, 8, 9, 11, 12, 14, 15, 16, 18, 20]) for _ in range(3)]
        a, b, c = vals
        nm = rng.choice(NAMES)
        wa, wb, wc = WORDS[a], WORDS[b], WORDS[c]
        q = rng.choice([
            f"{nm} starts with {wa} candies, receives {wb} more, and then gives away {wc} of them. How many candies remain?",
            f"A box contains {wa} red balls and {wb} blue balls. {nm} removes {wc} balls. How many balls are in the box now?",
        ])
        lines = [f"start = {a}", f"second = {b}", f"third = {c}", "result = (start + second) - third"]
        return q, _code(lines)

    if sch == 6:
        # Inverse subtraction / missing initial amount ("had some, used b, has c left")
        b = rng.randint(6, 60)
        c = rng.randint(8, 80)
        x = b + c
        nm = rng.choice(NAMES)
        thing = rng.choice(["tickets", "marbles", "stamps", "shells", "coins", "buttons"])
        q = rng.choice([
            f"{nm} had some {thing}. After giving away {b} {thing}, {PRON.get(nm, 'he')} still has {c} {thing} left. How many {thing} did {nm} have at first?",
            f"A box originally had an unknown number of {thing}. If {c} of them remain after {b} were taken out, how many {thing} were there originally?",
        ])
        lines = [f"used = {b}", f"left = {c}", "result = used + left"]
        return q, _code(lines)

    if sch == 7:
        # "x more than y" inverse direction: y = x - k (avoid default +)
        k = rng.randint(4, 35)
        y = rng.randint(10, 90)
        x = y + k
        nm = rng.choice(NAMES)
        q = rng.choice([
            f"{nm} has {x} points, which is {k} points more than Leo. How many points does Leo have?",
            f"A red ribbon is {x} centimeters long. It is {k} cm longer than a blue ribbon. How long is the blue ribbon?",
        ])
        lines = [f"x = {x}", f"diff = {k}", "result = x - diff"]
        return q, _code(lines)

    if sch == 8:
        # Percentage on total base quantity (integer exact percent)
        p = rng.choice([5, 10, 15, 20, 25, 40, 50, 60, 75])
        base = 100 * rng.randint(4, 60)
        # ensure exactness cleanly via Fraction
        tot = base * rng.choice([1, 2, 4])
        nm = rng.choice(NAMES)
        q = f"A jacket is priced at ${tot}. The store offers a {p}% discount. How much money do you save?"
        lines = [f"price = {tot}", f"disc = price * {p} // 100", "result = disc"]
        return q, _code(lines)

    # sch == 9: Spelled-out two-rate sum with 'twice'/'double' multiplier
    a = rng.choice([6, 8, 12, 15, 20])
    b = rng.choice([5, 9, 14])
    multw, m = rng.choice([("twice", 2), ("double", 2), ("three times", 3)])
    q = f"One box holds {a} books and another holds {b} books. {rng.choice(NAMES)} stacks {multw} as many of the first type and {b} of the second. How many books are stacked in total?"
    # simplify clean non-ambiguous question
    q = f"A small crate holds {a} oranges and a large crate holds {b} oranges. A farmer packs {m} small crates (each holding {a} oranges) and 1 large crate. How many oranges does the farmer pack in total?"
    wq = f"A small crate holds {WORDS[a]} oranges and a large crate holds {WORDS[b]} oranges. A farmer packs {WORDS[m]} small crates and one large crate. How many oranges in total?"
    lines = [f"small = {a}", f"num_small = {m}", f"big = {b}", "result = small * num_small + big"]
    return wq, _code(lines)


def math_gcd(a, b):
    while b:
        a, b = b, a % b
    return a


def make_clean_word_example(tok, rng: random.Random):
    for _ in range(20):
        q, code = gen_pair(rng)
        cp = compile_clean_program(tok, q, code, max_seq_len=900, min_ops=2)
        if cp is not None:
            return make_sft_dict(cp, fam="clean_word")
    return None
