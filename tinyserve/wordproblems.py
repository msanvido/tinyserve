"""Diverse synthetic word-problem curriculum for strictly zero-shot GSM8K/SVAMP transfer.

No GSM8K/SVAMP train or test text is used: every scenario is an original, parameterized template
covering grade-school arithmetic semantics. Design levers:
  - paraphrase diversity with held-out template variants (`split="test"` uses only phrasings never
    emitted during `split="train"`) so local validation measures unseen-sentence generalization;
  - operand-order inversion & inverse-unknown phrasings ("B has d less than A", "how many more");
  - distractor sentences containing irrelevant numbers (~28% of prompts);
  - mixed digit / English number-word constants ("eight" -> <i32.const>8, plus dozen/quarter/half cues);
  - 1..4 binary operations computed via the 8 persistent locals as registers (intermediates stored
    with <local.set>r and read via <local.get>r), ending in a single <print> so output == [answer].
"""
from __future__ import annotations

import random

from .algos import _AlgoBuilder, _digits, _push_const
from .isa import ACTION_ID

A = ACTION_ID
BIN_OP = {
    "+": A["<i32.add>"], "-": A["<i32.sub>"], "*": A["<i32.mul>"],
    "/": A["<i32.div>"], "%": A["<i32.rem>"],
}

NAMES = ["Maya", "Leo", "Sam", "Nora", "Ava", "Ben", "Mia", "Liam", "Zoe", "Max", "Ella", "Omar", "Iris", "Kai", "Lily", "Tom"]
ITEMS = [
    ("apple", "apples"), ("marble", "marbles"), ("book", "books"), ("pencil", "pencils"),
    ("sticker", "stickers"), ("cookie", "cookies"), ("ball", "balls"), ("card", "cards"),
    ("orange", "oranges"), ("flower", "flowers"), ("shell", "shells"), ("coin", "coins"),
    ("bead", "beads"), ("candy", "candies"), ("egg", "eggs"), ("button", "buttons"),
]
CONTAINERS = [("box", "boxes"), ("bag", "bags"), ("basket", "baskets"), ("pack", "packs"), ("crate", "crates")]
WORDS = {
    2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight",
    9: "nine", 10: "ten", 11: "eleven", 12: "twelve", 20: "twenty",
}


class _Num:
    def __init__(self, rng: random.Random, word_prob: float):
        self.rng, self.word_prob = rng, word_prob

    def __call__(self, v: int) -> str:
        if v in WORDS and self.rng.random() < self.word_prob:
            return WORDS[v]
        return str(v)


def compile_tree(root) -> tuple[list[int], int]:
    """Compile AST ('op', left, right) / int into a local-register ISA program ending in <print>."""
    nodes = []

    def collect(n):
        if isinstance(n, int):
            return
        collect(n[1])
        collect(n[2])
        nodes.append(n)
    collect(root)
    assert len(nodes) <= 7

    reg_of = {id(node): idx for idx, node in enumerate(nodes)}
    isa: list[int] = []
    env: dict[int, int] = {}
    SET, GET = A["<local.set>"], A["<local.get>"]

    def emit_operand(x):
        if isinstance(x, int):
            if x < 0:
                isa.extend(_push_const(-x) + [A["<i32.neg>"]])
            else:
                assert 0 <= x <= 99_999
                isa.extend(_push_const(x))
        else:
            isa.extend([GET] + _digits(reg_of[id(x)]))

    for node in nodes:
        op, l, r = node
        lv = l if isinstance(l, int) else env[id(l)]
        rv = r if isinstance(r, int) else env[id(r)]
        if op == "+":
            val = lv + rv
        elif op == "-":
            val = lv - rv
        elif op == "*":
            val = lv * rv
        elif op == "/":
            assert rv != 0 and lv % rv == 0, (lv, rv)
            val = lv // rv
        elif op == "%":
            assert rv != 0
            val = lv % rv
        else:
            raise ValueError(op)
        assert 0 <= val <= 2_000_000_000
        env[id(node)] = val
        emit_operand(l)
        emit_operand(r)
        isa.append(BIN_OP[op])
        isa.extend([SET] + _digits(reg_of[id(node)]))

    isa.extend([GET] + _digits(reg_of[id(nodes[-1])]) + [A["<print>"]])
    return isa, env[id(nodes[-1])]


def _pick(rng: random.Random, templates: list[tuple], split: str):
    pool = templates[:-1] if (split == "train" and len(templates) >= 2) else (
        templates[-1:] if (split != "train" and len(templates) >= 2) else templates
    )
    return rng.choice(pool)


def make_word_problem(tok, rng: random.Random, split: str = "train") -> dict:
    num = _Num(rng, word_prob=0.24)
    s = rng.randrange(36)
    facts, question, root = _schema(rng, s, num, split)

    decoys = [
        f"Her cousin is {rng.randint(3, 89)} years old.",
        f"The room has {rng.randint(11, 450)} square tiles.",
        f"The store opens at {rng.randint(6, 11)} in the morning.",
        f"Last week the weather was sunny for {rng.randint(2, 9)} days.",
        f"A sign near the door says {rng.randint(15, 240)}.",
        f"His backpack weighs {rng.randint(2, 19)} kilograms.",
    ]
    facts = list(facts)
    if rng.random() < 0.28:
        for d in rng.sample(decoys, rng.choice([1, 1, 2])):
            facts.insert(rng.randrange(len(facts) + 1), d)
    body = " ".join(facts) + (" " if facts else "") + question
    if rng.random() < 0.88:
        prompt_str = "Q: " + body + (rng.choice([" A:", " A:", "\n\nA:"]))
    else:
        prompt_str = body + " A:"

    code_isa, ans = compile_tree(root)
    lead = rng.choice([" Compute ", " ", " ", " Let's calculate. "])
    closing = f" The answer is {ans}." if rng.random() < 0.8 else rng.choice([
        f" So the answer is {ans}.", f" The total comes to {ans}.", f" That gives {ans}.",
    ])
    b = _AlgoBuilder(tok)
    b.prompt(prompt_str).emit_text(lead).emit([A["<exec>"]] + code_isa).obs(f"={ans};").emit([A["<end>"]]).emit_text(closing)
    ids, loss_mask = b.finish()
    return dict(
        fam="word_multi", prompt=prompt_str, target=[ans], faults=[], tools=None,
        expect_text=f"{ans}.", expect_obs=[f"={ans};"],
        prompt_ids=tok.encode(prompt_str), ids=ids, loss_mask=loss_mask,
    )


def _schema(rng, s, num, split):
    sg, pl = rng.choice(ITEMS)
    sg2, pl2 = rng.choice(ITEMS)
    while pl2 == pl:
        sg2, pl2 = rng.choice(ITEMS)
    cg, cp = rng.choice(CONTAINERS)
    p1, p2 = rng.choice(NAMES), rng.choice(NAMES)
    while p2 == p1:
        p2 = rng.choice(NAMES)

    if s == 0:
        a, b = rng.randint(5, 120), rng.randint(4, 80)
        fa, qa = _pick(rng, [
            ([f"{p1} has {num(a)} {pl}.", f"{p2} gives {p1} {num(b)} more {pl}."], f"How many {pl} does {p1} have now?"),
            ([f"There are {num(a)} {pl} in one pile and {num(b)} {pl} in another pile."], f"How many {pl} are there altogether?"),
            ([f"{p1} collected {num(a)} {pl} on Monday and {num(b)} on Tuesday."], f"What is the total number of {pl} {p1} collected?"),
            ([f"A jar contains {num(a)} {pl}.", f"{num(b)} more {pl} are put into the jar."], f"How many {pl} are in the jar now?"),
            ([f"At first there were {num(a)} {pl} on the table.", f"Later someone added {num(b)} more {pl} to the table."], f"How many {pl} are on the table now?"),
        ], split)
        return fa, qa, ("+", a, b)

    if s == 1:
        a, b = rng.randint(12, 200), rng.randint(12, 150)
        fa, qa = _pick(rng, [
            ([f"A shelf holds {num(a)} {pl} on the top level and {num(b)} on the bottom level."], f"How many {pl} are on the two levels in all?"),
            ([f"The shop sold {num(a)} {pl} before noon and {num(b)} after noon."], f"How many {pl} were sold that day?"),
            ([f"Group one counted {num(a)} {pl} and group two counted {num(b)} {pl}."], f"Together, how many {pl} did they count?"),
            ([f"{p1} brought {num(a)} {pl} and {p2} brought {num(b)} {pl}."], f"If they put them in one big bowl, how many {pl} will be in the bowl?"),
            ([f"During the first game, a team scored {num(a)} points.", f"During the second game it scored {num(b)} points."], "How many points did it score overall?"),
        ], split)
        return fa, qa, ("+", a, b)

    if s == 2:
        b = rng.randint(3, 50); a = b + rng.randint(5, 140)
        fa, qa = _pick(rng, [
            ([f"{p1} had {num(a)} {pl} and gave {num(b)} of them to {p2}."], f"How many {pl} does {p1} still have?"),
            ([f"{num(b)} of the {num(a)} {pl} on the counter were eaten."], f"How many {pl} are left on the counter?"),
            ([f"A store had {num(a)} {pl} in stock and sold {num(b)}."], f"How many {pl} remain in stock?"),
            ([f"{p1} started with {num(a)} {pl} and lost {num(b)} of them."], f"How many {pl} does {p1} have left?"),
            ([f"There were {num(a)} {pl} in a bag, and {num(b)} were taken out."], f"How many stay inside the bag?"),
        ], split)
        return fa, qa, ("-", a, b)

    if s == 3:
        b = rng.randint(6, 70); a = b + rng.randint(8, 160)
        fa, qa = _pick(rng, [
            ([f"There are {num(a)} {pl} in a display, and {num(b)} of them are red while the rest are blue."], f"How many blue {pl} are there?"),
            ([f"A group of {num(a)} students went on a trip, and {num(b)} of them rode on the first bus."], "How many students rode on the other bus?"),
            ([f"{p1} needs {num(a)} {pl} for a project and already has {num(b)} {pl}."], f"How many more {pl} does {p1} still need?"),
            ([f"A storybook has {num(a)} pages, and {num(b)} of them have been read so far."], "How many pages have not been read yet?"),
            ([f"A full jar holds {num(a)} {pl}, but right now it contains only {num(b)} {pl}."], f"How many more {pl} are needed to fill the jar?"),
        ], split)
        return fa, qa, ("-", a, b)

    if s == 4:
        a = rng.randint(40, 200); d = rng.randint(4, 35); b = a - d
        fa, qa = _pick(rng, [
            ([f"{p1} has {num(a)} {pl} and {p2} has {num(b)} {pl}."], f"How many more {pl} does {p1} have than {p2}?"),
            ([f"A big {cg} contains {num(a)} {pl}, while a small {cg} contains {num(b)} {pl}."], f"How many fewer {pl} are in the small {cg}?"),
            ([f"Two measurements are {num(a)} and {num(b)} units long."], f"What is the difference between {num(a)} and {num(b)}?"),
            ([f"{p1} scored {num(a)} points and {p2} scored {num(b)} points."], f"By how many points did {p1} outscore {p2}?"),
            ([f"One tree has {num(a)} {pl} and a second tree has {num(b)} {pl}."], f"How many more {pl} are on the first tree than the second?"),
        ], split)
        return fa, qa, ("-", a, b)

    if s == 5:  # inverse unknown
        if rng.random() < 0.5:
            a = rng.randint(15, 100); d = rng.randint(3, 30); big = a + d
            fa, qa = _pick(rng, [
                ([f"{p2} owns {num(big)} {pl}, which is {num(d)} more {pl} than {p1} owns."], f"How many {pl} does {p1} own?"),
                ([f"After adding {num(d)} {pl} to a pile, there are {num(big)} {pl} in the pile."], f"How many {pl} were in the pile before adding?"),
                ([f"A certain number increased by {num(d)} equals {num(big)}."], "What is that original number?"),
                ([f"{p2} has {num(big)} {pl}. That is {num(d)} {pl} more than the number of {pl} {p1} has."], f"How many {pl} does {p1} have?"),
            ], split)
            return fa, qa, ("-", big, d)
        else:
            a = rng.randint(15, 100); d = rng.randint(3, 30); big = a + d
            fa, qa = _pick(rng, [
                ([f"{p1} has {num(big)} {pl}, which is {num(d)} fewer {pl} than {p2} has."], f"How many {pl} does {p2} have?"),
                ([f"After removing {num(d)} {pl} from a bag, {num(a)} {pl} remain inside it."], f"How many {pl} were in the bag originally?"),
                ([f"Subtracting {num(d)} from a number leaves {num(a)}."], "What was that original number?"),
                ([f"Reducing a number by {num(d)} gives {num(a)} as the result."], "Find that number before it was reduced."),
            ], split)
            return fa, qa, ("+", a, d)

    if s == 6:
        per = rng.randint(3, 25); cnt = rng.randint(3, 12)
        fa, qa = _pick(rng, [
            ([f"Each {cg} contains {num(per)} {pl}."], f"How many {pl} are there in {num(cnt)} {cp}?"),
            ([f"There are {num(cnt)} {cp}, and each {cg} holds {num(per)} {pl}."], f"What is the total number of {pl}?"),
            ([f"A pack of {pl} has {num(per)} pieces inside."], f"If {p1} buys {num(cnt)} {cp}, how many pieces of {pl} does {p1} get?"),
            ([f"On a bookshelf there are {num(cnt)} rows with {num(per)} {pl} in each row."], f"How many {pl} are on the bookshelf altogether?"),
        ], split)
        return fa, qa, ("*", per, cnt)

    if s == 7:
        price = rng.randint(2, 45); qty = rng.randint(2, 15)
        fa, qa = _pick(rng, [
            ([f"One {sg} costs {num(price)} dollars."], f"How much do {num(qty)} {pl} cost in total?"),
            ([f"A {sg} is priced at {num(price)} dollars."], f"{p1} buys {num(qty)} {pl}. How much does {p1} pay?"),
            ([f"Tickets cost {num(price)} dollars apiece."], f"What is the total cost of {num(qty)} tickets?"),
            ([f"A single pen costs {num(price)} cents."], f"What do {num(qty)} pens cost altogether?"),
        ], split)
        return fa, qa, ("*", price, qty)

    if s == 8:
        rate = rng.randint(2, 15); dur = rng.randint(3, 12)
        fa, qa = _pick(rng, [
            ([f"{p1} reads {num(rate)} pages every hour."], f"How many pages does {p1} read in {num(dur)} hours?"),
            ([f"A machine makes {num(rate)} parts per minute."], f"How many parts does it make in {num(dur)} minutes?"),
            ([f"{p1} saves {num(rate)} dollars each week."], f"How much money does {p1} save over {num(dur)} weeks?"),
            ([f"A train travels {num(rate)} kilometers in one hour."], f"How far does it travel in {num(dur)} hours?"),
        ], split)
        return fa, qa, ("*", rate, dur)

    if s == 9:
        base = rng.randint(4, 35); mult = rng.randint(2, 6)
        mword = WORDS[mult] if mult in WORDS and rng.random() < 0.4 else str(mult)
        fa, qa = _pick(rng, [
            ([f"{p1} has {num(base)} {pl}, and {p2} has {mword} times as many {pl} as {p1}."], f"How many {pl} does {p2} have?"),
            ([f"A small box holds {num(base)} {pl}, while a big crate holds {mword} times that number of {pl}."], f"How many {pl} fit in the big crate?"),
            ([f"A short rope is {num(base)} meters long. A long rope is {mword} times as long as the short rope."], "How many meters long is the long rope?"),
            ([f"A small basket holds {num(base)} {pl}. The large basket holds {mword} times as much."], f"How many {pl} does the large basket hold?"),
        ], split)
        return fa, qa, ("*", base, mult)

    if s == 10:
        k = rng.randint(2, 12); q = rng.randint(3, 25); tot = k * q
        fa, qa = _pick(rng, [
            ([f"{num(tot)} {pl} are shared equally among {num(k)} children."], f"How many {pl} does each child get?"),
            ([f"{p1} divides {num(tot)} {pl} equally into {num(k)} {cp}."], f"How many {pl} go into each {cg}?"),
            ([f"{num(tot)} cookies are split evenly between {num(k)} friends."], "How many cookies does each friend receive?"),
            ([f"There are {num(tot)} stickers arranged into {num(k)} equal piles on a table."], "How many stickers are in each pile?"),
        ], split)
        return fa, qa, ("/", tot, k)

    if s == 11:
        k = rng.randint(2, 20); q = rng.randint(3, 25); tot = k * q
        fa, qa = _pick(rng, [
            ([f"A baker packs {num(tot)} {pl} into bags of {num(k)} {pl} each."], "How many bags does the baker fill?"),
            ([f"You have {num(tot)} {pl} and pack them into {cp} containing {num(k)} {pl} each."], f"How many full {cp} can you pack?"),
            ([f"There are {num(tot)} apples and each basket holds {num(k)} apples."], "How many baskets are filled to capacity?"),
            ([f"Each necklace uses {num(k)} beads, and you have {num(tot)} beads."], "How many complete necklaces can you make?"),
        ], split)
        return fa, qa, ("/", tot, k)

    if s == 12:
        n = rng.randint(2, 12); u = rng.randint(3, 30); tot = n * u
        fa, qa = _pick(rng, [
            ([f"{num(n)} notebooks cost {num(tot)} dollars altogether."], "What is the price of one notebook?"),
            ([f"Buying {num(n)} tickets cost {num(tot)} dollars in total."], "How much does one ticket cost?"),
            ([f"{num(n)} identical bags of flour weigh {num(tot)} kilograms together."], "How much does one bag weigh?"),
        ], split)
        return fa, qa, ("/", tot, n)

    if s == 13:
        k = rng.randint(3, 15); q = rng.randint(3, 20); rem = rng.randint(1, k - 1); tot = k * q + rem
        fa, qa = _pick(rng, [
            ([f"{p1} packs {num(tot)} {pl} into bags of {num(k)} {pl} each until there are not enough for a full bag."], f"How many {pl} are left over?"),
            ([f"A teacher divides {num(tot)} pencils into equal groups of {num(k)} pencils."], "How many pencils remain that do not make a full group?"),
            ([f"{num(tot)} buttons are arranged into rows of {num(k)} buttons."], "How many buttons are left over after making complete rows?"),
        ], split)
        return fa, qa, ("%", tot, k)

    if s == 14:
        price = rng.randint(3, 20); n = rng.randint(2, 10); spend = price * n
        budget = (spend // 10 + rng.randint(2, 12)) * 10
        fa, qa = _pick(rng, [
            ([f"{p1} has {num(budget)} dollars and buys {num(n)} {pl} at {num(price)} dollars each."], f"How much money does {p1} have left?"),
            ([f"A {sg} costs {num(price)} dollars, and Maya buys {num(n)} of them.", f"Maya pays with a {num(budget)} dollar bill."], "How much change should Maya get?"),
            ([f"{p1} brought {num(budget)} dollars to the store and purchased {num(n)} items costing {num(price)} dollars apiece."], "How many dollars remain?"),
            ([f"Tom has {num(budget)} dollars in his wallet and buys {num(n)} packs at {num(price)} dollars per pack."], "How much money is left in Tom's wallet?"),
        ], split)
        return fa, qa, ("-", budget, ("*", price, n))

    if s == 15:
        a1, pr1 = rng.randint(2, 8), rng.randint(2, 15)
        a2, pr2 = rng.randint(2, 8), rng.randint(3, 18)
        fa, qa = _pick(rng, [
            ([f"An apple costs {num(pr1)} dollars and a book costs {num(pr2)} dollars."], f"{p1} buys {num(a1)} apples and {num(a2)} books. How much does {p1} spend in total?"),
            ([f"{p1} buys {num(a1)} {pl} at {num(pr1)} dollars each and {num(a2)} {pl2} at {num(pr2)} dollars each."], "What is the total cost?"),
            ([f"Pencils sell for {num(pr1)} cents and notebooks for {num(pr2)} cents."], f"How many cents do {num(a1)} pencils and {num(a2)} notebooks cost together?"),
            ([f"Pizzas cost {num(pr1)} dollars each and cakes cost {num(pr2)} dollars each."], f"For a party {p1} orders {num(a1)} pizzas and {num(a2)} cakes. What was the bill?"),
        ], split)
        return fa, qa, ("+", ("*", a1, pr1), ("*", a2, pr2))

    if s == 16:
        a = rng.randint(60, 220); b = rng.randint(10, 40); c = rng.randint(10, 45)
        while a - b - c < 4:
            a += 20
        fa, qa = _pick(rng, [
            ([f"{p1} had {num(a)} {pl}, gave {num(b)} to {p2}, and then gave {num(c)} to a neighbor."], f"How many {pl} does {p1} have left now?"),
            ([f"A crate held {num(a)} {pl}. The shop sold {num(b)} in the morning and {num(c)} in the afternoon."], f"How many {pl} are still in the crate?"),
            ([f"A jar starts with {num(a)} {pl}, then {num(b)} are removed and later {num(c)} more are taken out."], f"How many {pl} remain?"),
        ], split)
        return fa, qa, ("-", ("-", a, b), c)

    if s == 17:
        k = rng.randint(3, 9); q = rng.randint(4, 20); tot = k * q
        a = tot // 2 + rng.randint(0, 5); b = tot - a
        while b <= 0 or a <= 0:
            a = rng.randint(1, tot - 1); b = tot - a
        fa, qa = _pick(rng, [
            ([f"{p1} has {num(a)} {pl} and {p2} has {num(b)} {pl}."], f"If they pool all their {pl} and pack them into {num(k)} equal {cp}, how many {pl} go in each {cg}?"),
            ([f"You start with {num(a)} {pl} and are given {num(b)} more {pl}."], f"If all of them are divided evenly among {num(k)} people, how many {pl} does each person receive?"),
            ([f"A library got {num(a)} {pl} from one donor and {num(b)} from another donor."], f"The librarian arranges all of them equally onto {num(k)} shelves. How many {pl} are on each shelf?"),
        ], split)
        return fa, qa, ("/", ("+", a, b), k)

    if s == 18:
        k = rng.randint(2, 8); q = rng.randint(3, 15); rest = k * q
        b = rng.randint(3, 30); a = rest + b
        fa, qa = _pick(rng, [
            ([f"A farmer collected {num(a)} {pl} and set aside {num(b)} of them for his family."], f"He packed the rest equally into {num(k)} {cp}. How many {pl} are in each {cg}?"),
            ([f"Out of {num(a)} {pl}, {num(b)} were damaged and discarded."], f"The remaining {pl} were split equally among {num(k)} classrooms. How many {pl} did each classroom get?"),
            ([f"There are {num(a)} {pl} in a batch and {num(b)} must be discarded."], f"After removing them, how many {pl} go into each of {num(k)} equal groups?"),
        ], split)
        return fa, qa, ("/", ("-", a, b), k)

    if s == 19:
        a = rng.randint(4, 12); b = rng.randint(5, 15); prod = a * b
        c = rng.randint(2, max(3, prod - 5))
        while prod - c < 2:
            a += 1; prod = a * b
        fa, qa = _pick(rng, [
            ([f"{p1} fills {num(a)} bags with {num(b)} {pl} in each bag, then gives away {num(c)} {pl}."], f"How many {pl} does {p1} still have?"),
            ([f"A teacher arranges {num(a)} rows of {num(b)} {pl} and then removes {num(c)} from the rows."], f"How many {pl} are left?"),
            ([f"There are {num(a)} {cp} with {num(b)} items in each {cg}, and {num(c)} items get damaged."], "How many undamaged items remain?"),
        ], split)
        return fa, qa, ("-", ("*", a, b), c)

    if s == 20:
        a = rng.randint(15, 40); b = rng.randint(3, a - 5); k = rng.randint(2, 8)
        fa, qa = _pick(rng, [
            ([f"Each box starts with {num(a)} red beads, and {num(b)} red beads are removed from every box."], f"If there are {num(k)} boxes, how many red beads remain across all of them?"),
            ([f"A full pack has {num(a)} sheets of paper and {num(b)} sheets are used from each pack."], f"How many unused sheets are in {num(k)} packs?"),
            ([f"Each crate holds {num(a)} oranges and {num(b)} oranges in every crate are spoiled."], f"How many good oranges do {num(k)} crates contain together?"),
        ], split)
        return fa, qa, ("*", ("-", a, b), k)

    if s == 21:
        a = rng.randint(3, 20); b = rng.randint(3, 20); k = rng.randint(2, 9)
        fa, qa = _pick(rng, [
            ([f"Every gift bag contains {num(a)} candies and {num(b)} chocolates."], f"How many candies and chocolates combined are in {num(k)} gift bags?"),
            ([f"Each basket is packed with {num(a)} apples and {num(b)} oranges."], f"If you buy {num(k)} {cp}, how many pieces of fruit do you get altogether?"),
            ([f"One squad consists of {num(a)} girls and {num(b)} boys."], f"What is the total number of children in {num(k)} identical squads?"),
        ], split)
        return fa, qa, ("*", ("+", a, b), k)

    if s == 22:
        st = rng.randint(10, 90); rate = rng.randint(2, 12); d = rng.randint(3, 10)
        fa, qa = _pick(rng, [
            ([f"{p1} starts with {num(st)} dollars in a savings jar and adds {num(rate)} dollars every day."], f"How much money is in the jar after {num(d)} days?"),
            ([f"A pond already holds {num(st)} liters of water, and rain adds {num(rate)} liters per day."], f"How many liters are in the pond after {num(d)} days of rain?"),
            ([f"A stamp collection begins with {num(st)} stamps and grows by {num(rate)} stamps each week."], f"How many stamps does it have after {num(d)} weeks?"),
        ], split)
        return fa, qa, ("+", st, ("*", rate, d))

    if s == 23:  # a + (a + d) or a + (a - d) depending on relation
        a = rng.randint(15, 70); d = rng.randint(2, 12)
        more = rng.random() < 0.5
        if more:
            fa, qa = _pick(rng, [
                ([f"{p1} has {num(a)} {pl}. {p2} has {num(d)} more {pl} than {p1}."], f"How many {pl} do {p1} and {p2} have together?"),
                ([f"A small box weighs {num(a)} kilos. A larger box weighs {num(d)} kilos more than the small box."], "What do the two boxes weigh in total?"),
                ([f"There are {num(a)} birds on the lower branch and {num(d)} more birds on the upper branch than on the lower one."], "How many birds are sitting on both branches?"),
            ], split)
            return fa, qa, ("+", a, ("+", a, d))
        else:
            d = rng.randint(2, min(12, a - 3))
            fa, qa = _pick(rng, [
                ([f"{p1} has {num(a)} {pl}. {p2} has {num(d)} fewer {pl} than {p1}."], f"How many {pl} do {p1} and {p2} have together?"),
                ([f"A big crate holds {num(a)} {pl} and a small crate holds {num(d)} fewer than the big crate."], f"How many {pl} are in both crates combined?"),
            ], split)
            return fa, qa, ("+", a, ("-", a, d))

    if s == 24:  # week conversion * daily rate (2 multiplications)
        w = rng.randint(2, 9); r = rng.randint(2, 12)
        fa, qa = _pick(rng, [
            ([f"{p1} eats {num(r)} grapes each day, and each week has 7 days."], f"How many grapes does {p1} eat in {num(w)} weeks?"),
            ([f"A factory makes {num(r)} toys per day and runs every day of the week (7 days)."], f"Over {num(w)} full weeks, how many toys are produced?"),
            ([f"{p1} saves {num(r)} dollars per day for {num(w)} full weeks (7 days in each week)."], "How many dollars does {p1} save in total?"),
        ], split)
        return fa, qa, ("*", ("*", w, 7), r)

    if s == 25:
        p_a = rng.randint(2, 8); n_a = rng.randint(2, 6)
        p_b = rng.randint(2, 9); n_b = rng.randint(1, 5)
        spend = p_a * n_a + p_b * n_b
        budget = ((spend // 10) + rng.randint(2, 8)) * 10
        fa, qa = _pick(rng, [
            ([f"{p1} has {num(budget)} dollars, buys {num(n_a)} pens at {num(p_a)} dollars each, and buys {num(n_b)} notebooks at {num(p_b)} dollars each."], f"How much money does {p1} have left?"),
            ([f"David brings {num(budget)} dollars to the store and buys {num(n_a)} cookies at {num(p_a)} dollars apiece plus {num(n_b)} juices at {num(p_b)} dollars apiece."], "How many dollars remain?"),
            ([f"With {num(budget)} dollars in hand, {p1} orders {num(n_a)} sandwiches at {num(p_a)} dollars each and {num(n_b)} drinks at {num(p_b)} dollars each."], "What is the remaining cash?"),
        ], split)
        return fa, qa, ("-", budget, ("+", ("*", n_a, p_a), ("*", n_b, p_b)))

    if s == 26:
        a, b = rng.randint(2, 6), rng.randint(3, 12)
        c, d = rng.randint(2, 6), rng.randint(3, 12)
        fa, qa = _pick(rng, [
            ([f"{num(a)} boxes hold {num(b)} {pl} each, and {num(c)} baskets hold {num(d)} {pl} each."], f"How many {pl} are there in total?"),
            ([f"A school bought {num(a)} small packs with {num(b)} pencils each and {num(c)} big packs with {num(d)} pencils each."], "How many pencils were bought altogether?"),
            ([f"{num(a)} rows of chairs have {num(b)} seats per row, while {num(c)} other rows have {num(d)} seats per row."], "What is the total number of seats?"),
        ], split)
        return fa, qa, ("+", ("*", a, b), ("*", c, d))

    if s == 27:
        k = rng.randint(2, 6); q = rng.randint(4, 14); tot = k * q; c = rng.randint(2, 15)
        ab = tot + c; a = ab // 2 + rng.randint(0, 4); b = ab - a
        fa, qa = _pick(rng, [
            ([f"{p1} brings {num(a)} {pl} and {p2} brings {num(b)} {pl}, but {num(c)} turn out to be spoiled and are thrown away."], f"The good {pl} are shared equally into {num(k)} {cp}. How many {pl} go in each {cg}?"),
            ([f"A shop starts the day with {num(a)} muffins, bakes {num(b)} more, and then sells {num(c)} of them at noon."], f"Afterward it packs the rest evenly into {num(k)} boxes. How many muffins fill each box?"),
        ], split)
        return fa, qa, ("/", ("-", ("+", a, b), c), k)

    if s == 28:
        a = rng.randint(4, 15); k1 = rng.randint(3, 8); b = rng.randint(2, 10); k2 = rng.randint(1, 3)
        while k1 * a - k2 * b < 5:
            a += 3; k1 += 1
        fa, qa = _pick(rng, [
            ([f"A red crate holds {num(k1)} trays of {num(a)} eggs each, and a blue crate holds {num(k2)} trays of {num(b)} eggs each."], "How many more eggs are in the red crate than in the blue crate?"),
            ([f"Machine A makes {num(k1)} boxes of {num(a)} bolts per hour, and machine B makes {num(k2)} boxes of {num(b)} bolts in that hour."], "How many more bolts does machine A make per hour?"),
        ], split)
        return fa, qa, ("-", ("*", k1, a), ("*", k2, b))

    if s == 29:  # share + extra to one share: (tot/k) + extra
        k = rng.randint(2, 6); q = rng.randint(5, 18); tot = k * q; extra = rng.randint(3, 20)
        fa, qa = _pick(rng, [
            ([f"{num(tot)} liters of juice are split equally among {num(k)} jugs, and then {num(extra)} more liters are poured into the first jug."], "How much juice is in that first jug now?"),
            ([f"A bag of {num(tot)} candies is divided equally among {num(k)} friends, and {p1} later receives {num(extra)} extra candies."] , f"How many candies does {p1} end up with?"),
        ], split)
        return fa, qa, ("+", ("/", tot, k), extra)

    if s == 30:
        a = rng.randint(6, 40); extra = rng.randint(3, 30)
        fa, qa = _pick(rng, [
            ([f"{p1} has {num(a)} {pl}, and {p2} has twice as many {pl} plus {num(extra)} more {pl} on top of that."], f"How many {pl} does {p2} have?"),
            ([f"A small stack has {num(a)} blocks, a medium stack has two times as many blocks as the small one, and a tall stack has {num(extra)} more blocks than the medium stack."], "How many blocks are in the tall stack?"),
        ], split)
        return fa, qa, ("+", ("*", a, 2), extra)

    if s == 31:
        price = rng.randint(5, 15); n = rng.randint(3, 9); cost = price * n
        disc = rng.randint(1, max(1, cost - 3))
        fa, qa = _pick(rng, [
            ([f"Each ticket costs {num(price)} dollars, and {p1} buys {num(n)} tickets, receiving a {num(disc)} dollar discount off the total bill."], f"How much does {p1} pay after the discount?"),
            ([f"Bike rental costs {num(price)} dollars per hour, and you rent for {num(n)} hours with a {num(disc)} dollar coupon deducted from the total cost."], "What is the final rental price?"),
        ], split)
        return fa, qa, ("-", ("*", price, n), disc)

    if s == 32:
        k = rng.randint(2, 5); part = rng.randint(5, 18); tot = k * part; used = rng.randint(1, part - 1)
        fa, qa = _pick(rng, [
            ([f"A ribbon of {num(tot)} meters is cut into {num(k)} equal pieces, and {p1} uses {num(used)} meters from one piece."], "How many meters remain in that piece?"),
            ([f"{num(tot)} berries are divided evenly into {num(k)} bowls, and {p1} eats {num(used)} berries from her bowl."], "How many berries are left in her bowl?"),
        ], split)
        return fa, qa, ("-", ("/", tot, k), used)

    if s == 33:  # simple division via fraction phrase ("half of", etc.) or remaining fraction
        div_word = rng.choice([2, 3, 4])
        wname = {2: "half", 3: "one third", 4: "one quarter"}[div_word]
        q = rng.randint(4, 30); tot = div_word * q
        kind = rng.randrange(2)
        if kind == 0:
            fa, qa = _pick(rng, [
                ([f"There are {num(tot)} grapes in a bowl, and {p1} eats {wname} of them."], f"How many grapes does {p1} eat?"),
                ([f"{wname} of the {num(tot)} marbles in a bag are blue, and the blue ones are counted."], "How many blue marbles are counted?"),
            ], split)
            return fa, qa, ("/", tot, div_word)
        else:
            # Only ask remaining when div_word == 2 for clean tot - tot/2; for other k choose general clean subtraction
            if div_word == 2:
                fa, qa = _pick(rng, [
                    ([f"A tank holds {num(tot)} liters of water, and half of the water is drained out."], "How many liters are left in the tank?"),
                    ([f"{p1} spends half of {num(tot)} dollars on snacks."], f"How much money does {p1} have left?"),
                ], split)
                return fa, qa, ("-", tot, ("/", tot, 2))
            eaten = q
            fa = [f"A bag contains {num(tot)} {pl}, and {p1} keeps {wname} of them for herself."]
            qa = f"How many {pl} are left for everyone else?"
            return fa, qa, ("-", tot, ("/", tot, div_word))

    if s == 34:  # dozen conversion
        dozens = rng.randint(2, 9)
        dstr = f"{num(dozens)} dozen" if rng.random() < 0.5 else f"{WORDS.get(dozens, str(dozens))} dozen"
        fa, qa = _pick(rng, [
            ([f"A bakery packs {dstr} muffins into a large tray (one dozen equals 12)."], "How many individual muffins are in the tray?"),
            ([f"{p1} buys {dstr} eggs from the farm."], "How many eggs is that altogether, given one dozen is 12 eggs?"),
        ], split)
        return fa, qa, ("*", dozens, 12)

    # s == 35: add new packs to existing amount: a + b*k
    a = rng.randint(15, 60); b = rng.randint(4, 20); k = rng.randint(2, 6)
    fa, qa = _pick(rng, [
        ([f"{p1} already owns {num(a)} {pl} and buys {num(k)} new packs that each contain {num(b)} {pl}."], f"How many {pl} does {p1} own now?"),
        ([f"A shelf starts with {num(a)} books, and librarians add {num(k)} cartons with {num(b)} books per carton."], "How many books are on the shelf altogether?"),
    ], split)
    return fa, qa, ("+", a, ("*", b, k))
