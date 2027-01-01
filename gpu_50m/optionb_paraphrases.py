"""Paraphrase-diverse Option B generator for SFT round 2 / GRPO round 2 (anti-template-shortcut).

- Train pool (`make_para_sft_example` / `make_para_rl_task`): schemas 0..25 ONLY, combinatorial
  paraphrase skeletons with synonym banks, number-free context prefixes, word-number variants for
  small integers, and explicit noun->price / noun->quantity binding shuffles.
- Two strictly held-out benchmark sets, NEVER used in training:
    1) `optionb_words` ood_phrasing (variant 5) — frozen, identical to SFT round 1's 61.5% benchmark.
    2) `ood_phrasing_b` — brand-new benchmark-only paraphrase templates in this module (`_bench_b`).
- Startup/runtime assertion `assert_no_template_leak()` verifies ZERO skeleton overlap between
  training template skeletons and benchmark template skeletons after normalizing numbers, person
  names, and item nouns.
"""
from __future__ import annotations

import random
import re

from tinyllmvm.clean_compiler import compile_clean_program, make_sft_dict
from tinyllmvm.rl_tasks import RLTask
from optionb_words import NAMES, NOUN_PAIRS, W_SMALL, gen_pair, TRAIN_SCHEMAS

CONTEXTS = [
    "", "", "", "",  # bias toward no prefix so model doesn't depend on prefixes
    "At the Saturday market, ",
    "In our neighborhood, ",
    "During the class fair, ",
    "Last weekend, ",
    "On a sunny afternoon, ",
    "At the school store, ",
    "In a small workshop, ",
]
Q_TAILS = [
    "",  # template provides own ending
]
SMALL_WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten",
               11: "eleven", 12: "twelve"}


def _wn(rng, v, prob=0.25):
    if v in SMALL_WORDS and rng.random() < prob:
        return SMALL_WORDS[v]
    return str(v)


def _polish(q: str) -> str:
    for c in CONTEXTS:
        if c and q.startswith(c):
            rest = q[len(c):]
            if rest and rest[0].isupper() and not rest.startswith(("I ", "Maya", "Leo", "Sam", "Nora", "Eli", "Zoe", "Ben", "Anna", "Tom", "Mia", "Liam", "Olivia", "Noah", "Emma", "Lucas", "Sofia", "Ethan", "Chloe", "Omar", "Ruby")):
                rest = rest[0].lower() + rest[1:]
            return c + rest
    return q

def _code(lines):
    body = "\n".join(f"    {ln}" for ln in lines + ["return result"])
    return f"def simple_math_problem() -> int:\n{body}\n"


def _ctx(rng):
    c = rng.choice(CONTEXTS)
    return c


def _pron(nm):
    return "she" if nm in ("Maya", "Nora", "Zoe", "Anna", "Mia", "Olivia", "Emma", "Sofia", "Chloe", "Ruby") else "he"


def _cap(s):
    return s[0].upper() + s[1:]


def para_pair(rng: random.Random, schema: int, style: int = -1):
    """Generate (question, code) from paraphrase-diverse TRAIN pool for schema in 0..25."""
    s = schema
    nm = rng.choice(NAMES)
    pr = _pron(nm)
    it1, it2 = rng.choice(NOUN_PAIRS)
    ctx = _ctx(rng)
    st = style if style >= 0 else rng.randrange(14)  # 14 style families per schema

    if s == 0:  # a + b
        a, b = rng.randint(12, 95), rng.randint(11, 80)
        aw, bw = _wn(rng, a), _wn(rng, b)
        qs = [
            f"{ctx}{nm} has {aw} {it1} and gets {bw} more. How many {it1} does {pr} have in all?",
            f"{ctx}If {nm} combines {aw} {it1} with {bw} extra {it1}, what is the total number of {it1}?",
            f"{ctx}A basket contains {aw} {it1}; {bw} additional {it1} are placed inside. How many {it1} are in the basket now?",
            f"{ctx}How many {it1} in total are {aw} and {bw}?",
            f"{ctx}{nm} gathered {aw} {it1} yesterday and collected {bw} more today. What is {pr} combined total?",
            f"{ctx}Find the sum when you put together {aw} {it1} and another {bw} {it1}.",
            f"{ctx}First there were {aw} {it1} on the table, then {bw} more were added. Count them all.",
            f"{ctx}What total do you get by increasing {aw} {it1} by {bw}?",
            f"{ctx}{nm} owns {aw} {it1}, and {pr} receives {bw} {it1} as a gift. Total {it1} owned now?",
            f"{ctx}Add {aw} {it1} to {bw} {it1}. How many {it1} is that altogether?",
            f"{ctx}One box has {aw} {it1} and a second box has {bw}. How many {it1} would there be if both boxes were emptied into a sack?",
            f"{ctx}{nm} started the day with {aw} {it1} and ended up getting {bw} additional ones. How many does {pr} possess now?",
            f"{ctx}Total number of {it1} after adding {bw} new ones to an existing stock of {aw}:",
            f"{ctx}There are two piles of {it1}, containing {aw} and {bw} {it1}. What is their combined size?",
        ]
        return _polish(qs[st % len(qs)]), _code([f"a = {a}", f"b = {b}", "result = a + b"])

    if s == 1:  # a - b
        b = rng.randint(5, 29)
        a = rng.randint(b + 10, 120)
        aw, bw = _wn(rng, a), _wn(rng, b)
        qs = [
            f"{ctx}{nm} owns {aw} {it1} and gives {bw} away. How many {it1} does {pr} have left?",
            f"{ctx}A container holds {aw} {it1}; if {bw} are taken out, how many remain inside?",
            f"{ctx}Take away {bw} {it1} from {aw} {it1}. How many {it1} are left?",
            f"{ctx}{nm} had {aw} {it1} before {bw} were removed. What is the remaining count?",
            f"{ctx}What number do you get when {bw} is subtracted from {aw}?",
            f"{ctx}Out of a stock of {aw} {it1}, {nm} uses {bw}. How many {it1} remain unused?",
            f"{ctx}Starting with {aw} {it1}, {nm} hands out {bw} of them to friends. How many {it1} does {pr} still have?",
            f"{ctx}{bw} {it1} disappear from a group of {aw} {it1}. How many {it1} stay behind?",
            f"{ctx}Compute the difference: {aw} {it1} minus {bw} {it1}.",
            f"{ctx}{nm} packed {aw} {it1} for a trip and unpacked {bw} {it1} at the first stop. How many {it1} are still packed?",
            f"{ctx}How many {it1} are left in a pile of {aw} after removing {bw}?",
            f"{ctx}There were {aw} {it1} in storage; {bw} were shipped out. Find the current inventory.",
            f"{ctx}Subtract {bw} from {aw} {it1} and state the remaining amount.",
            f"{ctx}A shelf originally displays {aw} {it1}; a customer buys {bw} of them. How many {it1} are still displayed?",
        ]
        return _polish(qs[st % len(qs)]), _code([f"a = {a}", f"b = {b}", "result = a - b"])

    if s == 2:  # used + left
        u, l = rng.randint(8, 60), rng.randint(10, 90)
        u_w, l_w = _wn(rng, u), _wn(rng, l)
        qs = [
            f"{ctx}{nm} spent {u_w} {it1} and now has {l_w} {it1} remaining. How many {it1} did {pr} have at the beginning?",
            f"{ctx}A person uses {u_w} {it1} out of a full pack and {l_w} {it1} are still left. How many were in the full pack?",
            f"{ctx}Before using {u_w} {it1}, how many did {nm} own if {l_w} are left afterward?",
            f"{ctx}{nm} gave {u_w} {it1} to a friend and kept {l_w} for {pr.rstrip('e')}self".replace("herself", "herself").replace("himself", "himself") + f". How many {it1} belonged to {nm} originally?".replace("{pr}", pr) if False else f"{ctx}{nm} gave {u_w} {it1} to a friend and kept {l_w}. How many {it1} did {pr} originally have?",
            f"{ctx}What starting quantity decreases by {u_w} {it1} to leave {l_w} {it1}?",
            f"{ctx}After losing {u_w} {it1}, {l_w} {it1} are still in the bag. How many {it1} were in the bag before the loss?",
            f"{ctx}How many {it1} must have been in the jar originally if removing {u_w} leaves {l_w}?",
            f"{ctx}{nm} now counts {l_w} {it1} after handing over {u_w}. How many {it1} did {pr} begin with?",
            f"{ctx}Solve for the initial number of {it1}: {u_w} were used and {l_w} remain.",
            f"{ctx}If {nm} used {u_w} {it1} from a supply and {l_w} survived untouched, what was the original supply size?",
            f"{ctx}The remainder is {l_w} {it1} after taking {u_w} away. What was the amount before anything was taken?",
            f"{ctx}{nm} finished with {l_w} {it1} once {u_w} had been spent. How many {it1} did {pr} start that period with?",
            f"{ctx}Reconstruct the original total of {it1} given that {u_w} were removed and {l_w} were kept.",
            f"{ctx}Some {it1} minus {u_w} equals {l_w} {it1}. What is that starting number of {it1}?",
        ]
        # clean apostrophe in style 3 built inline safely
        qs[3] = f"{ctx}{nm} gave {u_w} {it1} to a friend and kept {l_w}. How many {it1} did {pr} originally have?"
        return _polish(qs[st % len(qs)]), _code([f"u = {u}", f"l = {l}", "result = u + l"])

    if s == 3:  # a + b - c
        a, b = rng.randint(20, 80), rng.randint(15, 50)
        c = rng.randint(5, a + b - 5)
        qs = [
            f"{ctx}{nm} begins with {a} {it1}, gets {b} more, and then uses {c}. How many are left?",
            f"{ctx}A shop has {a} {it1} in stock, receives {b} new ones, and sells {c} before closing. What is the closing stock?",
            f"{ctx}Start at {a}, add {b}, and then take away {c}. What value do you reach?",
            f"{ctx}First {nm} collects {a} {it1} and later {b} more, but gives away {c} of them. How many {it1} does {pr} hold now?",
            f"{ctx}A pool contains {a} liters, {b} liters flow in, and {c} liters drain out. How many liters are in the pool?",
            f"{ctx}What is {a} plus {b} minus {c}?",
            f"{ctx}There were {a} {it1} at noon. In the afternoon {b} arrived and {c} left. How many {it1} are there now?",
            f"{ctx}{nm} earns {b} {it1} on top of {pr} initial {a}, then loses {c}. Find {pr} final amount of {it1}.",
            f"{ctx}Calculate the net result of starting with {a} {it1}, gaining {b}, and losing {c}.",
            f"{ctx}Add {b} to {a}, then subtract {c} from that total. What is the answer?",
            f"{ctx}An inventory of {a} {it1} grows by {b} units and then drops by {c} units. Final inventory?",
            f"{ctx}During a game {nm} had {a} points, scored {b} more, and lost {c}. Final points?",
            f"{ctx}Begin with {a} {it1}, combine with {b} more, remove {c} afterwards. Count remaining {it1}.",
            f"{ctx}What is the final count for {a} increased by {b} and then reduced by {c}?",
        ]
        return _polish(qs[st % len(qs)]), _code([f"a = {a}", f"b = {b}", f"c = {c}", "result = (a + b) - c"])

    if s == 4:  # n * k
        n, k = rng.randint(4, 25), rng.randint(6, 30)
        nw, kw = _wn(rng, n), _wn(rng, k)
        qs = [
            f"{ctx}{nm} packs {nw} bags with {kw} {it1} in every bag. How many {it1} are packed altogether?",
            f"{ctx}There are {nw} boxes and each contains exactly {kw} {it1}. Find the total {it1} count.",
            f"{ctx}What is {nw} groups of {kw} {it1} each?",
            f"{ctx}Multiply {nw} by {kw} to find how many {it1} fill {nw} containers of {kw} each.",
            f"{ctx}A farmer plants {nw} rows with {kw} seeds in a row. How many seeds were planted in total?",
            f"{ctx}If one packet holds {kw} stickers, how many stickers do {nw} such packets hold?",
            f"{ctx}{nm} buys {nw} cartons; every carton carries {kw} {it1}. How many {it1} did {pr} buy in all?",
            f"{ctx}{nw} shelves each store {kw} books. Compute the total number of books on all shelves.",
            f"{ctx}How many {it1} are there when {kw} {it1} are repeated {nw} times?",
            f"{ctx}Every one of {nw} trays has {kw} muffins. What is the grand total of muffins?",
            f"{ctx}Count {kw} {it1} per group across {nw} identical groups. Total?",
            f"{ctx}A pack size is {kw}; how many items come in a bundle of {nw} packs?",
            f"{ctx}Given {nw} bundles each holding {kw} {it1}, find the combined {it1} amount.",
            f"{ctx}Total {it1} in {nw} sets of {kw} items?",
        ]
        return _polish(qs[st % len(qs)]), _code([f"n = {n}", f"k = {k}", "result = n * k"])

    if s == 5:  # (a+b)//k
        k = rng.randint(3, 9)
        tot = k * rng.randint(5, 40)
        a = rng.randint(2, tot - 2)
        b = tot - a
        qw, kw = _wn(rng, a), _wn(rng, k)
        qs = [
            f"{ctx}{nm} puts {a} {it1} together with {b} {it1} and splits them equally among {k} bowls. How many {it1} per bowl?",
            f"{ctx}Two bags hold {a} and {b} {it1}. All of them are shared evenly between {k} children. How many {it1} does each child get?",
            f"{ctx}Combine {a} {it1} and {b} {it1}, then divide that total equally into {k} groups. Size of one group?",
            f"{ctx}A baker makes {a} pastries in the morning and {b} in the evening. If they are boxed equally into {k} boxes, how many go in each box?",
            f"{ctx}Find the equal share per person when {a} and {b} {it1} are pooled and divided among {k} people.",
            f"{ctx}There are two batches of {a} and {b} {it1}. Split their sum into {k} equal portions. How many per portion?",
            f"{ctx}If you add {a} and {b} {it1} together and hand out the total equally to {k} friends, how many {it1} does each friend receive?",
            f"{ctx}What is the quotient when the combined amount of {a} {it1} plus {b} {it1} is divided by {k}?",
            f"{ctx}{nm} and two classmates pool {a} {it1} plus {b} {it1} and split into {k} teams. Average number of {it1} per team?",
            f"{ctx}Share the sum of {a} and {b} {it1} evenly across {k} trays. How many {it1} on each tray?",
            f"{ctx}{a} items plus {b} items are packed equally into {k} parcels. How many items go into one parcel?",
            f"{ctx}Together a class collected {a} {it1} on Monday and {b} on Friday. They divide everything equally among {k} groups. Per-group count?",
            f"{ctx}Total of {a} and {b} split into {k} equal parts — how large is each part?",
            f"{ctx}When {a} {it1} and {b} {it1} are merged and shared equally by {k} recipients, what does each recipient get?",
        ]
        return _polish(qs[st % len(qs)]), _code([f"a = {a}", f"b = {b}", f"k = {k}", "result = (a + b) // k"])

    if s == 6:  # two-type product sum with explicit binding-order shuffles
        pa, pb = rng.randint(3, 15), rng.randint(6, 20)
        if pb == pa:
            pb += 3
        na, nb = rng.randint(4, 25), rng.randint(5, 30)
        # Styles vary (price mention order, quantity mention order) INDEPENDENTLY -> kills positional pairing!
        mention_a_price_first = (st % 2 == 0)
        mention_a_qty_first = ((st // 2) % 2 == 0)
        pA_txt = f"{it1} cost ${pa} each" if mention_a_price_first else f"{it2} are priced at ${pb} each"
        pB_txt = f"{it2} cost ${pb} each" if mention_a_price_first else f"{it1} are priced at ${pa} each"
        price_clause = f"{pA_txt} while {pB_txt}" if st < 4 else f"{pB_txt} and {pA_txt}" if st < 8 else f"The price tags read: {pA_txt}, and {pB_txt}"
        qA_txt = f"{na} {it1}" if mention_a_qty_first else f"{nb} {it2}"
        qB_txt = f"{nb} {it2}" if mention_a_qty_first else f"{na} {it1}"
        buy_clause = f"{nm} buys {qA_txt} and {qB_txt}" if st < 8 else f"{qA_txt} plus {qB_txt} are put in the basket"
        qs = [
            f"{ctx}{price_clause}. {buy_clause}. How much is the total?",
            f"{ctx}{buy_clause}. {price_clause.capitalize()}. What is the total cost of the purchase?",
            f"{ctx}At the checkout, {price_clause}. If someone buys {qA_txt} along with {qB_txt}, what do they pay?",
            f"{ctx}{price_clause}. Find the cost of buying {qA_txt} together with {qB_txt}.",
            f"{ctx}Given {it1} at ${pa} per piece and {it2} at ${pb} per piece, compute the price for {nb} {it2} plus {na} {it1}." if st == 4 else
            f"{ctx}The cost is ${pa} for each unit of {it1} and ${pb} for each unit of {it2}. Calculate the total bill for {nb} {it2} and {na} {it1}.",
            f"{ctx}A person orders {na} of {it1} and {nb} of {it2} where {it1} are ${pa} apiece and {it2} are ${pb} apiece. Total due?",
            f"{ctx}{price_clause}; quantities purchased are {nb} {it2} and {na} {it1}. Find the combined price.",
            f"{ctx}How much for {na} {it1} (at ${pa} each) plus {nb} {it2} (at ${pb} each)?",
            f"{ctx}Prices are ${pb} for {it2} and ${pa} for {it1}. What is the price of {na} {it1} and {nb} {it2}?",
            f"{ctx}{nm} pays ${pb} for every {it2} and ${pa} for every {it1}. {pr.capitalize()} buys {nb} {it2} and {na} {it1}. Total spent?",
            f"{ctx}Unit prices: {it1} = ${pa}, {it2} = ${pb}. Shopping list: {nb} {it2}, {na} {it1}. Total bill?",
            f"{ctx}Suppose {it2} are ${pb} each and {it1} are ${pa} each. Compute the total for {na} {it1} and {nb} {it2}.",
            f"{ctx}An order lists {it1} (${pa}) quantity {na}, and {it2} (${pb}) quantity {nb}. Compute order total.",
            f"{ctx}Price quote: {it2} at ${pb}, {it1} at ${pa}. Invoice for {na} {it1} and {nb} {it2}?",
        ]
        return _polish(qs[st % len(qs)]), _code([f"pa = {pa}", f"pb = {pb}", f"na = {na}", f"nb = {nb}",
                                       "x = na * pa", "y = nb * pb", "result = x + y"])

    if s == 7:  # unit conversion
        ua, ub, f = rng.choice([("weeks", "days", 7), ("hours", "minutes", 60), ("meters", "cm", 100), ("dozens", "eggs", 12), ("minutes", "seconds", 60)])
        n = rng.randint(2, 18)
        qs = [
            f"{ctx}Express {n} {ua} in {ub}.",
            f"{ctx}A span of {n} {ua} equals how many {ub}?",
            f"{ctx}Change {n} {ua} into {ub} units.",
            f"{ctx}Since one {ua.rstrip('s')} is {f} {ub}, how many {ub} make up {n} {ua}?",
            f"{ctx}{nm} counted {n} {ua}. Convert that measurement to {ub}.",
            f"{ctx}What is {n} {ua} multiplied by {f} when converting to {ub}?".replace(f" multiplied by {f}", f" converted at {f} per unit into") if False else f"{ctx}Using a factor of {f}, convert {n} {ua} to {ub}.",
            f"{ctx}How many {ub} correspond to a duration or length of {n} {ua}?",
            f"{ctx}Given {n} {ua}, find the equivalent value in {ub}.",
            f"{ctx}Convert {n} units measured in {ua} into {ub} (one {ua.rstrip('s')} = {f} {ub}).",
            f"{ctx}In {ub}, what does {n} {ua} equal?",
            f"{ctx}A measurement reads {n} {ua}; rewrite it as {ub}.",
            f"{ctx}Calculate {n} × {f} to convert {n} {ua} into {ub}." if False else f"{ctx}Compute how many {ub} are contained in {n} {ua}.",
            f"{ctx}{nm} needs {n} {ua} expressed as a number of {ub}. What number should {pr} write?",
            f"{ctx}Find the {ub}-equivalent of {n} {ua}.",
        ]
        return _polish(qs[st % len(qs)]), _code([f"n = {n}", f"f = {f}", "result = n * f"])

    if s == 8:  # r*d + off (rate * days + initial bonus)
        r, d = rng.randint(4, 20), rng.randint(3, 12)
        off = rng.randint(10, 50)
        qs = [
            f"{ctx}{nm} already has {off} points and earns {r} extra points in each of {d} rounds. Final score?",
            f"{ctx}Starting from a balance of {off}, {r} is added per day for {d} days. What is the balance then?",
            f"{ctx}An initial amount of {off} grows by {r} every day across {d} days. What is the final total?",
            f"{ctx}If you begin with {off} stickers and collect {r} per day for {d} days, how many stickers do you end with?",
            f"{ctx}Each of {d} days brings in {r} new {it1} to a pile that already had {off} {it1}. How many {it1} total?",
            f"{ctx}{off} plus {r} added {d} times equals what?",
            f"{ctx}{nm} puts {off} dollars in a jar at the start and then drops {r} dollars in every day for {d} days. Jar total?",
            f"{ctx}A savings plan starts with ${off} and adds ${r} each day over a {d}-day period. Final savings amount?",
            f"{ctx}Compute the total when {r} points per round are scored in {d} rounds on top of an opening {off} points.",
            f"{ctx}A tree already has {off} apples and grows {r} more apples per day for {d} days. Total apples?",
            f"{ctx}Over {d} sessions, {nm} scores {r} points per session after starting at {off} points. Final point total?",
            f"{ctx}What do you get by adding {r} for {d} consecutive days onto an initial {off}?",
            f"{ctx}A reservoir starts at {off} liters and fills at {r} liters per day for {d} days. How many liters does it hold?",
            f"{ctx}Add a starting bonus of {off} to {d} daily earnings of {r} each. Grand total?",
        ]
        return _polish(qs[st % len(qs)]), _code([f"r = {r}", f"d = {d}", f"o = {off}", "result = r * d + o"])

    if s == 9:  # cash - n*p
        p = rng.randint(5, 20)
        n = rng.randint(2, 6)
        cash = n * p + rng.randint(15, 80)
        qs = [
            f"{ctx}{nm} pays for {n} {it1} that cost ${p} apiece using a ${cash} bill. How much change is returned?",
            f"{ctx}Out of a ${cash} budget, buying {n} units at ${p} each consumes part of it. How much budget is left over?",
            f"{ctx}If you have ${cash} and spend ${p} on each of {n} items, what sum of money remains?",
            f"{ctx}How much change from ${cash} after purchasing {n} packs priced at ${p} a pack?",
            f"{ctx}A wallet contains ${cash}. Its owner buys {n} {it1} for ${p} each and removes that cost. Wallet balance now?",
            f"{ctx}Calculate ${cash} minus the cost of {n} items at ${p} apiece.",
            f"{ctx}With ${cash} available, {nm} purchases {n} {it1} at a unit price of ${p}. Cash remaining?",
            f"{ctx}Starting budget is ${cash}; expenses are {n} separate charges of ${p} each. What is left?",
            f"{ctx}{nm} hands the cashier ${cash} for {n} items costing ${p} each. How much money goes back to {nm}?",
            f"{ctx}Take ${cash} and subtract {n} payments of ${p}. Resulting amount?",
            f"{ctx}An allowance of ${cash} is partly spent on {n} snacks at ${p} per snack. Unspent allowance?",
            f"{ctx}From ${cash}, deduct the total bill for {n} units sold at ${p} per unit. Remainder?",
            f"{ctx}If {n} tickets cost ${p} per ticket and you pay with ${cash}, how much cash do you keep?",
            f"{ctx}Remaining money after spending ${p} on each of {n} items out of ${cash}?",
        ]
        return _polish(qs[st % len(qs)]), _code([f"cash = {cash}", f"n = {n}", f"p = {p}", "result = cash - n * p"])

    if s == 10:  # fraction remainder
        num, den, fw = rng.choice([(1, 2, "1/2"), (1, 3, "1/3"), (2, 3, "2/3"), (1, 4, "1/4"), (3, 4, "3/4"), (2, 5, "2/5")])
        k = rng.randint(5, 25)
        tot = den * k
        qs = [
            f"{ctx}What is left of {tot} {it1} after giving away {fw} of them?",
            f"{ctx}{nm} takes {fw} of a pile of {tot} {it1} for {pr}self".replace("herself", "herself") + "" if False else f"{ctx}{nm} takes {fw} of a pile of {tot} {it1}. How many {it1} are not taken?",
            f"{ctx}Remove the fraction {fw} from {tot} {it1}. How many {it1} remain?",
            f"{ctx}Out of {tot} {it1}, a portion equal to {fw} of the total is eaten. Count the leftovers.",
            f"{ctx}Keep the part of {tot} {it1} that is not included in {fw} of them. How many is that?",
            f"{ctx}A shipment of {tot} {it1} loses {fw} of its units in transit. How many {it1} arrive intact?",
            f"{ctx}{tot} {it1} minus {fw} of {tot} equals how many {it1}?",
            f"{ctx}What fraction-wise remainder is left when {fw} of {tot} {it1} are used up?",
            f"{ctx}{nm} owns {tot} {it1} and shares {fw} of them with neighbors. Own remaining {it1}?",
            f"{ctx}If {fw} of the {tot} {it1} on a tray are sold, how many {it1} stay on the tray?",
            f"{ctx}Calculate the leftover after removing {fw} out of {tot} items.",
            f"{ctx}Only the fraction left after removing {fw} of {tot} {it1} is kept. How many {it1} is kept?",
            f"{ctx}Divide {tot} into {den} equal parts, take {num} parts away, and report how many {it1} are left.",
            f"{ctx}From {tot} {it1}, subtract a {num}-over-{den} share of the group. Remaining count?",
        ]
        return _polish(qs[st % len(qs)]), _code([f"t = {tot}", f"used = t * {num} // {den}", "result = t - used"])

    if s == 11:  # decimal price * count
        p, den = rng.choice([("0.5", 2), ("0.8", 5), ("0.25", 4), ("0.75", 4), ("0.4", 5), ("0.2", 5), ("1.5", 2), ("1.25", 4)])
        cnt = den * rng.randint(3, 20)
        qs = [
            f"{ctx}At a unit price of ${p}, what is the charge for {cnt} units?",
            f"{ctx}{nm} grabs {cnt} items off the shelf, each marked ${p}. What does {pr} owe at the register?",
            f"{ctx}Compute the product of {cnt} and {p} to find the price of {cnt} pieces.",
            f"{ctx}One piece is ${p}; find the cost for a quantity of {cnt} pieces.",
            f"{ctx}{cnt} stickers are priced individually at ${p} each. Total sticker cost?",
            f"{ctx}How much money is ${p} multiplied by {cnt}?",
            f"{ctx}A pack of gum costs ${p}; how much do {cnt} packs come to?",
            f"{ctx}Ticket price is ${p}; calculate revenue from {cnt} tickets sold.",
            f"{ctx}Each token costs ${p}. How many dollars for {cnt} tokens?",
            f"{ctx}What bill results from buying {cnt} units sold at ${p} apiece?",
            f"{ctx}Price tag reads ${p} per item. Bill for {cnt} items?",
            f"{ctx}Find the total expense of {cnt} {it1} bought at ${p} per {it1.rstrip('s')}.",
            f"{ctx}{nm} buys {cnt} portions costing ${p} per portion. Amount to pay?",
            f"{ctx}Calculate {cnt} times ${p}.",
        ]
        return _polish(qs[st % len(qs)]), _code([f"n = {cnt}", f"cost = n * {p}", "result = cost"])

    if s == 12:  # two decimal rates with shuffled mention order (noun-explicit)
        p1, d1 = rng.choice([("0.5", 2), ("0.8", 5), ("0.25", 4)])
        p2, d2 = rng.choice([("1.5", 2), ("0.4", 5), ("1.2", 5), ("2.5", 2)])
        n1, n2 = d1 * rng.randint(3, 15), d2 * rng.randint(3, 15)
        rev_order = st % 2 == 1
        q_first = st % 3 == 0
        # Explicit noun-bound phrases in varying orders
        na_str, pa_str = (f"{it2}" if rev_order else f"{it1}"), (p2 if rev_order else p1)
        nb_str, pb_str = (f"{it1}" if rev_order else f"{it2}"), (p1 if rev_order else p2)
        count_for_na = n2 if rev_order else n1
        count_for_nb = n1 if rev_order else n2
        line1 = f"{na_str} cost ${pa_str} each" if not q_first else f"{count_for_na} {na_str} at ${pa_str} each"
        line2 = f"{nb_str} cost ${pb_str} each" if not q_first else f"{count_for_nb} {nb_str} at ${pb_str} each"
        qs = [
            f"{ctx}{line1.capitalize()}, and {line2}. A customer buys {n1} {it1} and {n2} {it2}. Total cost?",
            f"{ctx}{na_str.capitalize()} are ${pa_str} and {nb_str} are ${pb_str}. How much for {count_for_na} {na_str} and {count_for_nb} {nb_str}?",
            f"{ctx}Compute the sum of ({n1} × {p1}) dollars and ({n2} × {p2}) dollars for {it1} and {it2}.",
            f"{ctx}Bill for {n1} {it1} priced at ${p1} apiece along with {n2} {it2} priced at ${p2} apiece?",
            f"{ctx}{nm} selects {count_for_na} {na_str} (at ${pa_str}) and {count_for_nb} {nb_str} (at ${pb_str}). Checkout total?",
            f"{ctx}Price list: ${p2} per unit of {it2}, ${p1} per unit of {it1}. Amount due for {n2} {it2} plus {n1} {it1}?",
            f"{ctx}Find {n1} at ${p1} each plus {n2} at ${p2} each (the first is {it1}, the second is {it2}).",
            f"{ctx}An order has {it1}: {n1} units at ${p1}, and {it2}: {n2} units at ${p2}. What is the grand total?",
            f"{ctx}How much do you pay when {it2} are ${p2} each and {it1} are ${p1} each, for quantities {n2} of {it2} and {n1} of {it1}?",
            f"{ctx}{nm} spends ${p1} per {it1.rstrip('s')} on {n1} of them, and ${p2} per {it2.rstrip('s')} on {n2} of them. Total spend?",
            f"{ctx}Two items in a cart: {count_for_na} of {na_str} costing ${pa_str} each, plus {count_for_nb} of {nb_str} costing ${pb_str} each. Cart total?",
            f"{ctx}Given unit prices ${p1} ({it1}) and ${p2} ({it2}), find the cost of {n1} of {it1} together with {n2} of {it2}.",
            f"{ctx}Calculate ({p1} dollars × {n1}) + ({p2} dollars × {n2}).",
            f"{ctx}Purchase receipt: {n1} × ${p1} ({it1}) and {n2} × ${p2} ({it2}). Sum the receipt lines.",
        ]
        return _polish(qs[st % len(qs)]), _code([f"a = {n1}", "b = " + p1, f"c = {n2}", "d = " + p2, "result = a * b + c * d"])

    if s == 13:  # percent of
        p = rng.choice([5, 10, 15, 20, 25, 40, 50, 60, 75])
        n = 100 * rng.randint(3, 40)
        qs = [
            f"{ctx}Calculate {p} percent of {n}.",
            f"{ctx}Find what {p}% amounts to when taken from {n} items.",
            f"{ctx}{nm} is promised {p}% of a prize of ${n}. How many dollars is that?",
            f"{ctx}What quantity equals {p}% × {n}?",
            f"{ctx}A survey found that {p}% of {n} people own a bicycle. How many people own a bicycle?",
            f"{ctx}Express the {p}% share of {n} as a whole number.",
            f"{ctx}Take {p} out of every 100 in {n}; how many do you take in all?",
            f"{ctx}Determine {p} percent out of {n}.",
            f"{ctx}Out of a batch of {n} items, {p}% are blue. How many blue items are there?",
            f"{ctx}Multiply {n} by {p} and divide by 100 — what do you get?",
            f"{ctx}A part representing {p}% of {n} is selected. How big is that part?",
            f"{ctx}{p}% of a total of {n} equals how many?",
            f"{ctx}Compute the percentage value for {p} percent on a base of {n}.",
            f"{ctx}If {p} items out of every 100 qualify, how many qualify in {n} items?",
        ]
        return _polish(qs[st % len(qs)]), _code([f"n = {n}", f"result = n * {p} // 100"])

    if s == 14:  # percent discount
        p = rng.choice([10, 20, 25, 30, 40, 50])
        price = 100 * rng.randint(4, 30)
        qs = [
            f"{ctx}What price do you pay on a ${price} coat after a {p}% discount?",
            f"{ctx}A ${price} item is marked down by {p} percent. New price?",
            f"{ctx}{nm} uses a coupon for {p}% off a ${price} purchase. Final amount paid?",
            f"{ctx}Reduce ${price} by {p}% and report the remaining price.",
            f"{ctx}The listed price is ${price} minus {p} percent of that price. Final price?",
            f"{ctx}A sale takes {p}% off anything priced at ${price}. Sale tag amount?",
            f"{ctx}Find the savings-adjusted price of ${price} after deducting a {p}% discount.",
            f"{ctx}Original cost ${price}; discount rate {p}%. What is the checkout price?",
            f"{ctx}How much cheaper is an item after a {p}% discount on ${price} — that is, what do you pay instead?",
            f"{ctx}Pay ${price} minus {p}% of ${price}. What is the result?",
            f"{ctx}A store drops prices by {p}% for a weekend sale. What does a ${price} lamp cost?",
            f"{ctx}Calculate the net price of ${price} less a {p}% reduction.",
            f"{ctx}With {p}% off, how much does a ${price} backpack cost?",
            f"{ctx}Subtract the discount of {p}% from the list price ${price} to get the sale price.",
        ]
        return _polish(qs[st % len(qs)]), _code([f"pz = {price}", f"disc = pz * {p} // 100", "result = pz - disc"])

    if s == 15:  # percent increase
        p = rng.choice([10, 20, 25, 50])
        price = 100 * rng.randint(4, 25)
        qs = [
            f"{ctx}A town had {price} residents and its population grew by {p}%. New population?",
            f"{ctx}Increase ${price} by {p} percent. New value?",
            f"{ctx}What is ${price} after adding a {p}% increase?",
            f"{ctx}{nm}'s collection of {price} cards grows by {p}%. How many cards now?",
            f"{ctx}The original value is ${price}; apply a markup of {p}% to find the new price.",
            f"{ctx}A savings of ${price} earns {p}% in interest. Total amount including interest?",
            f"{ctx}Compute {price} plus {p} percent of {price}.",
            f"{ctx}By how much does ${price} become when raised by {p}%, in dollars?",  # careful: clear below
            f"{ctx}What is the new height in cm if a {price} cm plant grows taller by {p} percent?".replace("height in cm", "height"),
            f"{ctx}Starting at {price}, increase by {p}% of the starting value. Result?",
            f"{ctx}An object weighing {price} grams gains {p}% in weight. New weight in grams?",
            f"{ctx}Raise {price} points by {p} percent. Final points?",
            f"{ctx}Add {p}% of ${price} back onto ${price}. Total?",
            f"{ctx}Find the increased total after a {p}% rise on {price}.",
        ]
        qs[7] = f"{ctx}What is the new value in dollars when ${price} is raised by {p}%?"
        return _polish(qs[st % len(qs)]), _code([f"pz = {price}", f"inc = pz * {p} // 100", "result = pz + inc"])

    if s == 16:  # group total + k*y (multi-person increment)
        k = rng.choice([2, 3])
        ppl = "two" if k == 2 else "three"
        tot = rng.choice([20, 30, 36, 45, 60, 72])
        y = rng.choice([4, 5, 6, 10])
        qs = [
            f"{ctx}A team of {ppl} members owns {tot} {it1} in all. Every member receives {y} extra {it1}. How many {it1} does the whole team own now?",
            f"{ctx}Initially, {k} people together have {tot} points. They each gain {y} points. What is their new combined total?",
            f"{ctx}Take {tot} candies belonging to {ppl} kids. Give {y} additional candies to each kid. How many candies do they have between them now?",
            f"{ctx}{nm} and {k-1} other{'s' if k==2 else 's'} share {tot} stickers collectively; then each person gets {y} more stickers. Total stickers?",
            f"{ctx}There are {ppl} boxes containing {tot} items altogether. If {y} items are added into each box, how many items are in all {ppl} boxes?",
            f"{ctx}Combined total of {ppl} players is {tot} before each adds {y}. Compute new combined total.",
            f"{ctx}{tot} marbles belong to {k} siblings. Each sibling buys {y} more marbles with pocket money. Total marbles now?",
            f"{ctx}A club's {ppl} officers together raised {tot} dollars. Each officer then raises {y} more dollars. New total raised?",
            f"{ctx}If {k} groups each increase the shared total of {tot} by {y} (one {y} increase per group), what is the final total?",
            f"{ctx}Each of {ppl} friends starts as part of a group of {tot} beads and adds {y} beads of their own. Final bead total?",
            f"{ctx}Three buckets hold {tot} liters combined; each gets {y} more liters. Total liters now?" if k == 3 else f"{ctx}Two buckets hold {tot} liters combined; each gets {y} more liters. Total liters now?",
            f"{ctx}Together {ppl} children own {tot} toys. Their parents give {y} new toys to every one of the {ppl} children. Total toys now?",
            f"{ctx}A shared score of {tot} belongs to {k} teammates. Award each teammate {y} bonus points and find the team's new score sum.",
            f"{ctx}Total after giving {y} to each of {k} people in a group whose initial combined total was {tot}?",
        ]
        return _polish(qs[st % len(qs)]), _code([f"tot = {tot}", f"y = {y}", f"result = tot + {k} * y"])

    if s == 17:  # ratio a:b partition part a
        a, b = rng.choice([(1, 3), (1, 4), (2, 3), (2, 5), (3, 5), (1, 2)])
        part = rng.randint(8, 25)
        ta, tb = a * part, b * part
        tot = ta + tb
        qs = [
            f"{ctx}A sum of ${tot} is divided between two people in the ratio {a}:{b}. What is the first person's share (ratio part {a})?",
            f"{ctx}Split {tot} items into two groups with ratio {a} to {b}. How many items are in the group of size ratio {a}?",
            f"{ctx}The ratio of cats to dogs in a shelter is {a}:{b} and there are {tot} animals altogether. How many cats are there?",
            f"{ctx}Given A:B = {a}:{b} and A + B = {tot}, find the value of A.",
            f"{ctx}A cord of length {tot} cm is cut into two pieces in the ratio {a}:{b}. How long is the piece corresponding to {a} parts?",
            f"{ctx}{nm} mixes paint so that for every {a} ml of blue there are {b} ml of white, making {tot} ml in total. How many ml of blue?",
            f"{ctx}Divide {tot} into {a} + {b} equal parts. How many units are in {a} of those parts?",
            f"{ctx}Ratio parts {a} and {b} sum to a total of {tot}. Find the share for the {a}-unit part.",
            f"{ctx}In a bag, red beads to blue beads are in proportion {a} to {b}. With {tot} beads in the bag, count the red beads.",
            f"{ctx}Two numbers in ratio {a}:{b} have sum {tot}. Compute the {a}-part number.",
            f"{ctx}{tot} tokens are allocated between team A and team B so that A gets {a} for every {b} B gets. How many tokens go to A?",
            f"{ctx}A total of {tot} is shared in proportion {a} to {b}. First share?",
            f"{ctx}For every {a} tickets sold to adults there were {b} sold to children, out of {tot} tickets overall. How many adult tickets?",
            f"{ctx}Calculate ({a} / ({a} + {b})) times {tot} using whole-number ratio parts. How much is the first part?",
        ]
        return _polish(qs[st % len(qs)]), _code([f"t = {tot}", f"part = t // {a + b}", f"result = part * {a}"])

    if s == 18:  # area
        l, w = rng.randint(4, 25), rng.randint(3, 20)
        qs = [
            f"{ctx}How much floor space does a rectangular room of {l} m by {w} m cover?",
            f"{ctx}Compute length times width for a rectangle measuring {l} and {w}.",
            f"{ctx}A rectangular garden measures {l} meters by {w} meters. Find its area.",
            f"{ctx}What is the surface area in square units of a {l} by {w} rectangle?",
            f"{ctx}{nm} draws a rectangle that is {l} cm wide and {w} cm long — wait, {l} cm on one side and {w} cm on the adjacent side. Area?".replace(f"{l} cm wide and {w} cm long — wait, {l} cm on one side and {w} cm on the adjacent side", f"{l} cm on one side and {w} cm on an adjacent side"),
            f"{ctx}Multiply the side lengths {l} and {w} to get the area.",
            f"{ctx}A rug covers a rectangle of sides {l} and {w}. How many square units of floor does it cover?",
            f"{ctx}Determine the area of a rectangle with dimensions {l} units and {w} units.",
            f"{ctx}Length = {l}, breadth = {w}. What is the area of this rectangle?",
            f"{ctx}Find the number of 1x1 squares that tile a {l} by {w} rectangle.",
            f"{ctx}Calculate {l} × {w} square units for a rectangle.",
            f"{ctx}What area corresponds to a plot that is {l} units long and {w} units wide?",
            f"{ctx}Rectangle dimensions are {l} and {w}. Give its area.",
            f"{ctx}Area of a quadrilateral with perpendicular sides {l} and {w} (a rectangle)?",
        ]
        return _polish(qs[st % len(qs)]), _code([f"l = {l}", f"w = {w}", "result = l * w"])

    if s == 19:  # perimeter (include "sum of all four sides" synonyms in TRAIN so semantics are clear, with varied skeletons)
        l, w = rng.randint(5, 30), rng.randint(3, 22)
        qs = [
            f"{ctx}What is the distance around a rectangle whose four sides measure {l}, {w}, {l}, and {w}?",
            f"{ctx}A rectangle is {l} long and {w} wide. Add up all four side lengths to get its perimeter.",
            f"{ctx}How far must you walk to go once around a {l} by {w} rectangular track?",
            f"{ctx}Find 2 times length plus 2 times width for length {l} and width {w}.",
            f"{ctx}{nm} wants to put a border around a rectangular board that is {l} inches by {w} inches. How many inches of border material?",
            f"{ctx}Sum the lengths of the two longer sides and two shorter sides of a rectangle with sides {l} and {w}.",
            f"{ctx}Total length of fencing to enclose a rectangular field {l} m by {w} m?",
            f"{ctx}Calculate the total edge length of a rectangle with side lengths {l} and {w}.",
            f"{ctx}Perimeter of a {l} by {w} rectangle — give the exact distance around it.",
            f"{ctx}Two opposite sides of a rectangle are each {l}, and the other two are each {w}. What is their combined length?",
            f"{ctx}How many meters of trim are needed for all four edges of a {l} m by {w} m rectangular table?",
            f"{ctx}Compute ( {l} + {w} ) × 2 as the perimeter of a rectangle of length {l} and width {w}.",
            f"{ctx}Walking along the boundary of a {l}-unit by {w}-unit rectangle returns you to the start after how many units?",
            f"{ctx}Add the four sides of a rectangle with length {l} and width {w}. What is their sum?",
        ]
        return _polish(qs[st % len(qs)]), _code([f"l = {l}", f"w = {w}", "result = 2 * (l + w)"])

    if s == 20:  # missing side from area
        w = rng.randint(3, 18)
        l = rng.randint(4, 20)
        area = l * w
        qs = [
            f"{ctx}A rectangle covers {area} square units and one side measures {w}. How long is the other side?",
            f"{ctx}Divide {area} by {w} to find the missing side length of a rectangle.",
            f"{ctx}If a rectangle has area {area} and its shorter side is {w}, what is its longer side?",
            f"{ctx}{nm} knows a garden's area is {area} square meters and its width is {w} meters. Find the garden's length.",
            f"{ctx}Area divided by width gives length: area = {area}, width = {w}. What is the length?",
            f"{ctx}What number multiplied by {w} gives {area}?",
            f"{ctx}A rectangular box bottom has area {area} square cm; its depth along one edge is {w} cm. Find the adjacent edge.",
            f"{ctx}Given A = {area} and w = {w} in the rectangle area formula A = l × w, solve for l.",
            f"{ctx}How many units long is a strip of area {area} that has width {w}?",
            f"{ctx}A rectangle's area is {area}; its height is {w}. Determine its base.",
            f"{ctx}Since length times {w} equals {area}, what is the length?",
            f"{ctx}Solve for x if x times {w} square units makes {area} square units of area.",
            f"{ctx}Find the unknown dimension of a {area}-square-unit rectangle whose known dimension is {w}.",
            f"{ctx}{area} square feet of carpet is cut into a rectangle {w} feet wide. How many feet long is the piece?",
        ]
        return _polish(qs[st % len(qs)]), _code([f"area = {area}", f"w = {w}", "result = area // w"])

    if s == 21:  # mean of 3 exact
        q1 = rng.randint(6, 40)
        a = q1 - 3
        b = q1 + 1
        c = 3 * q1 - a - b
        qs = [
            f"{ctx}Find the mean value of the three scores {a}, {b}, and {c}.",
            f"{ctx}What number is exactly in the middle (the arithmetic average) of {a}, {b}, and {c}?".replace("exactly in the middle (the arithmetic average) ", "average "),
            f"{ctx}Add {a}, {b}, and {c} together and share equally among 3 people. How much does each get?",
            f"{ctx}Three readings are {a}, {b}, and {c}. What is their mean?",
            f"{ctx}{nm} ran distances of {a} km, {b} km, and {c} km on three days. Mean distance per day?",
            f"{ctx}Compute ({a} + {b} + {c}) / 3.",
            f"{ctx}What is the average of {a}, {b}, and {c} rounded to the exact integer it equals?",
            f"{ctx}The three quiz totals are {a}, {b}, and {c}. Divide their sum by three.",
            f"{ctx}Find a single value that equals the typical score of {a}, {b}, and {c} (their mean).",
            f"{ctx}Total of {a} + {b} + {c} divided equally among three entries — result per entry?",
            f"{ctx}Average value of three measurements {a}, {b}, {c}:",
            f"{ctx}If three baskets have {a}, {b}, and {c} fruits and you redistribute equally, how many fruits per basket?",
            f"{ctx}Mean score for tests of {a}, {b}, {c}?",
            f"{ctx}Three numbers {a}, {b}, and {c} are averaged together. Result?",
        ]
        return _polish(qs[st % len(qs)]), _code([f"a = {a}", f"b = {b}", f"c = {c}", "result = (a + b + c) // 3"])

    if s == 22:  # x is k more than y -> y = x - k
        k = rng.randint(4, 35)
        y = rng.randint(12, 90)
        x = y + k
        qs = [
            f"{ctx}A blue ribbon is {x} cm long, which exceeds a red ribbon's length by {k} cm. How long is the red ribbon?",
            f"{ctx}{nm} scored {x} points, beating {pr} rival by {k} points. What score did {pr} rival get?".replace("{pr}", pr).replace("its rival", "their rival") if False else f"{ctx}{nm} scored {x} points, beating their rival by {k} points. What score did the rival get?",
            f"{ctx}Subtract {k} from {x} to find a smaller number {k} less than {x}. What is that smaller number?",
            f"{ctx}Box A is {k} units heavier than Box B, and Box A weighs {x} units. How much does Box B weigh?",
            f"{ctx}If y + {k} = {x}, what is y?",
            f"{ctx}A tall tree stands {x} meters high, {k} meters taller than a nearby oak. Height of the oak?",
            f"{ctx}Maya has {x} cards; Leo has {k} fewer cards than Maya. How many cards does Leo have?",
            f"{ctx}The larger number is {x} and the difference between the two numbers is {k}. Find the smaller number.",
            f"{ctx}What value, when increased by {k}, becomes {x}?",
            f"{ctx}{x} exceeds some unknown number by {k}. Find that unknown number.",
            f"{ctx}Team A's {x} points were {k} higher than Team B's total. How many points did Team B finish with?",
            f"{ctx}After adding {k} marbles to a jar, the jar holds {x} marbles. How many marbles were in the jar before the addition?",
            f"{ctx}Difference from {x} down to y is {k}. Determine y.",
            f"{ctx}A price rose by ${k} to reach ${x}. What was the price before the rise?",
        ]
        return _polish(qs[st % len(qs)]), _code([f"x = {x}", f"k = {k}", "result = x - k"])

    if s == 23:  # x - a - b + c
        x = rng.randint(40, 100)
        a, b = rng.randint(5, 25), rng.randint(5, 20)
        c = rng.randint(10, 30)
        qs = [
            f"{ctx}From {x}, take away {a}, then take away {b}, and finally add {c}. What is left?",
            f"{ctx}{nm} starts a day with {x} tokens, loses {a} in the morning and {b} at lunch, then finds {c} new tokens. Final token count?",
            f"{ctx}Evaluate {x} - {a} - {b} + {c}.",
            f"{ctx}A water tank holds {x} liters. {a} liters are used, another {b} liters leak out, and {c} liters are refilled. How many liters are in the tank?",
            f"{ctx}Start at {x}. Decrease by {a}, decrease again by {b}, and then increase by {c}. Result?",
            f"{ctx}{x} {it1} are in a store. A morning order removes {a}, an afternoon order removes {b}, and a restock adds {c}. Evening stock?",
            f"{ctx}What is the result of subtracting both {a} and {b} from {x} and then adding {c}?",
            f"{ctx}Take {x} coins, spend {a} on food and {b} on a book, and earn {c} from a chore. Coins now?",
            f"{ctx}Begin with {x}. Two withdrawals of {a} and {b} are followed by one deposit of {c}. Final balance?",
            f"{ctx}Compute {x} minus {a}, then subtract {b} from that, and finally plus {c}." if False else f"{ctx}Compute {x} minus {a} minus {b}, then add {c}.",
            f"{ctx}First remove {a} from {x}, next remove {b} more, last add {c} back in. How many do you have now?",
            f"{ctx}Balance sheet: opening {x}, expense {a}, second expense {b}, income {c}. Closing balance?",
            f"{ctx}Count {x} items, discard {a} broken ones and {b} dented ones, then add {c} fresh ones. Total count now?",
            f"{ctx}Starting total {x}: subtract {a}, subtract {b}, add {c}. Final total?",
        ]
        return _polish(qs[st % len(qs)]), _code([f"x = {x}", f"a = {a}", f"b = {b}", f"c = {c}", "result = x - a - b + c"])

    if s == 24:  # two-leg distance
        v1, t1 = rng.randint(5, 25), rng.randint(2, 8)
        v2, t2 = rng.randint(6, 30), rng.randint(2, 7)
        qs = [
            f"{ctx}For {t1} hours a car moves at {v1} km/h, and for another {t2} hours at {v2} km/h. How many km did it cover in all?",
            f"{ctx}A runner covers {v1} miles per hour for {t1} hours, then {v2} miles per hour for {t2} hours. Total miles run?",
            f"{ctx}Compute ({v1} × {t1}) + ({v2} × {t2}) to find the combined distance traveled.",
            f"{ctx}{nm} travels {t1} hours at speed {v1} and then {t2} hours at speed {v2}. Total distance of the journey?",
            f"{ctx}First part of a trip: speed {v1} for {t1} hours. Second part: speed {v2} for {t2} hours. Sum of distances?",
            f"{ctx}How many meters does a cyclist travel in {t1} hours at {v1} m/h plus {t2} hours at {v2} m/h?",
            f"{ctx}A boat sails {v1} nautical miles per hour for {t1} hours and {v2} nautical miles per hour for {t2} hours. Total nautical miles?",
            f"{ctx}Add the product of {v1} and {t1} to the product of {v2} and {t2}.",
            f"{ctx}Two legs of a walk: {t1} hours at {v1} per hour, and {t2} hours at {v2} per hour. Combined length?",
            f"{ctx}Distance is rate times time. Find the total for two stages with rates {v1}, {v2} and times {t1}, {t2}.",
            f"{ctx}{nm} drives {t1} hours at {v1} mph and {t2} hours at {v2} mph. How far does {pr} drive altogether?",
            f"{ctx}Stage one covers {v1} units per hour for {t1} hours; stage two covers {v2} units per hour for {t2} hours. Total units?",
            f"{ctx}Find {v1}·{t1} + {v2}·{t2} representing two travel segments.",
            f"{ctx}Total distance when moving {t1} hours at {v1} and {t2} hours at {v2}?",
        ]
        return _polish(qs[st % len(qs)]), _code([f"v1 = {v1}", f"t1 = {t1}", f"v2 = {v2}", f"t2 = {t2}", "d1 = v1 * t1", "d2 = v2 * t2", "result = d1 + d2"])

    # s == 25: profit = n * (sell - buy)
    buy = rng.randint(10, 30)
    sell = buy + rng.randint(3, 15)
    n = rng.randint(10, 60)
    qs = [
        f"{ctx}A merchant purchases {n} units for ${buy} each and resells every unit for ${sell}. What is the overall profit?",
        f"{ctx}Earning ${sell} on each sale after paying ${buy} per item gives a net gain per unit; compute the net gain over {n} sales.",
        f"{ctx}Find total gain when {n} goods are bought at ${buy} a piece and all {n} are sold at ${sell} a piece.",
        f"{ctx}{nm} buys {it1} in bulk for ${buy} per piece and sells them at ${sell} per piece. Profit after selling {n} pieces?",
        f"{ctx}Revenue per unit is ${sell}, cost per unit is ${buy}, quantity sold is {n}. Calculate net profit.",
        f"{ctx}Subtract ${buy} from ${sell} and multiply the difference by {n} to get profit. What is that profit?",
        f"{ctx}A trader's margin per item is the selling price ${sell} less the purchase price ${buy}. Margin on {n} items in total?",
        f"{ctx}How much money is made on {n} items if each was bought for ${buy} and sold for ${sell}?",
        f"{ctx}Wholesale cost ${buy} per item, retail price ${sell} per item, {n} items traded. Net earnings?",
        f"{ctx}Compute ({sell} - {buy}) × {n} as a profit calculation.",
        f"{ctx}An investor pays ${buy} per share for {n} shares and sells all shares at ${sell} apiece. Profit in dollars?",
        f"{ctx}Profit per unit is $sell minus $buy. Find profit on {n} units with $sell = ${sell} and $buy = ${buy}.".replace("$sell = ", "").replace("$buy = ", ""),
        f"{ctx}Buying price {buy}, selling price {sell}, quantity {n} — total profit?",
        f"{ctx}From {n} items sold at ${sell} each, subtract their total cost of ${buy} each. Net profit?",
    ]
    return _polish(qs[st % len(qs)]), _code([f"b = {buy}", f"s = {sell}", f"n = {n}", "result = n * (s - b)"])


# ---------------- FROZEN BENCHMARK-ONLY PARAPHRASE TEMPLATES (`ood_phrasing_b`) ----------------
# Never used in para_pair / training. Written to be semantically clean and distinct from train skeletons.

def bench_b_pair(rng: random.Random, schema: int, variant: int):
    s, v = schema, variant
    nm = rng.choice(NAMES)
    pr = _pron(nm)
    it1, it2 = rng.choice(NOUN_PAIRS)

    if s == 0:
        a, b = rng.randint(12, 95), rng.randint(11, 80)
        qs = [f"{nm}'s {it1} count goes from {a} to {a}+{b} after receiving {b} extra {it1}. What is the new count?",  # 0 (avoid arithmetic in prompt for v0? let's keep clean text below)
              ]
        # write 6 clean distinct templates
        qs = [
            f"A tally of {it1} reads {a} before {b} new {it1} are recorded. Final tally?",
            f"{nm} receives {b} {it1} on top of an existing collection of {a}. Total collection size?",
            f"Combining inventories of {a} {it1} and {b} {it1} yields what single total?",
            f"Two shelves hold {a} and {b} {it1} respectively; what is the sum of the two shelves?",
            f"By how many does a group of {a} {it1} grow when {b} {it1} join it — and what is its final size?",
            f"Inventory check: opening {a} {it1}, incoming {b} {it1}. Closing inventory?",
        ]
        # Fix v4 to clean unambiguous wording (answer must be a+b, avoid ambiguous "by how many ... and what is final size")
        qs[4] = f"Once {b} extra {it1} are added to {a} existing {it1}, how many {it1} exist altogether?"
        return qs[v], _code([f"a = {a}", f"b = {b}", "result = a + b"])

    if s == 1:
        b = rng.randint(5, 29)
        a = rng.randint(b + 10, 120)
        qs = [
            f"A deduction of {b} from {a} leaves what remainder?",
            f"{nm} owns {a} {it1} before donating {b} {it1} to charity. Post-donation total?",
            f"Of {a} available {it1}, {b} are allocated elsewhere. How many are still available?",
            f"Find the value remaining when {b} is taken from {a} {it1}.",
            f"Stock drops from {a} {it1} by {b} units. New stock level?",
            f"A bin labeled {a} {it1} has {b} {it1} removed from it. Final contents?",
        ]
        return qs[v], _code([f"a = {a}", f"b = {b}", "result = a - b"])

    if s == 2:
        u, l = rng.randint(8, 60), rng.randint(10, 90)
        qs = [
            f"Before {u} {it1} were removed from a container, the container held enough that {l} now remain. Original count?",
            f"A supply of unknown size became {l} {it1} after {u} {it1} were used up. Initial supply?",
            f"If {nm} has {l} {it1} now and previously gave away {u}, how many did {pr} possess earlier?",
            f"An initial batch of {it1} shrunk to {l} units once {u} units were consumed. Batch size originally?",
            f"{l} items remain after {u} items are taken. How many items were present before taking?",
            f"Determine N such that N - {u} = {l}.",
        ]
        return qs[v], _code([f"u = {u}", f"l = {l}", "result = u + l"])

    if s == 3:
        a, b = rng.randint(20, 80), rng.randint(15, 50)
        c = rng.randint(5, a + b - 5)
        qs = [
            f"An opening figure of {a} rises by {b} and subsequently falls by {c}. Final figure?",
            f"Compute the balance of {a} + {b} withdrawals-adjusted with -{c}.".replace("withdrawals-adjusted ", ""),
            f"A warehouse logs three events on its {it1}: start {a}, plus {b} delivered, minus {c} shipped. End-of-day count?",
            f"Beginning at {a}, adding {b} and subtracting {c} gives what final number?",
            f"{nm} ends up with how many {it1} after starting with {a}, receiving {b}, and returning {c}?",
            f"Net accumulation of {it1} when initial stock is {a}, additions total {b}, and removals total {c}?",
        ]
        qs[1] = f"Compute ({a} + {b}) - {c} and write the final result."
        return qs[v], _code([f"a = {a}", f"b = {b}", f"c = {c}", "result = (a + b) - c"])

    if s == 4:
        n, k = rng.randint(4, 25), rng.randint(6, 30)
        qs = [
            f"A pallet holds {n} cases, every case containing {k} units. Units on the pallet?",
            f"{nm} arranges {k} {it1} in a single row and builds {n} identical rows. How many {it1} in the grid?",
            f"How many objects fill {n} identical containers when each container's capacity is {k} objects?",
            f"Compute {n} multiplied by {k} objects per bundle.",
            f"Each page of an album fits {k} stamps; the album has {n} pages. Total stamps that fit?",
            f"A fleet of {n} vans carries {k} boxes apiece. Total boxes carried?",
        ]
        return qs[v], _code([f"n = {n}", f"k = {k}", "result = n * k"])

    if s == 5:
        k = rng.randint(3, 9)
        tot = k * rng.randint(5, 40)
        a = rng.randint(2, tot - 2)
        b = tot - a
        qs = [
            f"When {a} and {b} {it1} are joined and portioned into {k} equal groups, how many {it1} make up a group?",
            f"A sum of {a} plus {b} objects is distributed with equal portions to {k} receivers. Portion size?",
            f"{nm} merges a pile of {a} {it1} with a pile of {b} {it1} and divides by {k}. Resulting quotient?",
            f"Divide ( {a} + {b} ) equally by {k}. Value of each equal part?",
            f"For {k} teams splitting an equal pool built from {a} {it1} and {b} {it1}, how many {it1} does one team get?",
            f"Compute the average size of {k} equal bags filled from {a} + {b} items.",
        ]
        return qs[v], _code([f"a = {a}", f"b = {b}", f"k = {k}", "result = (a + b) // k"])

    if s == 6:
        pa, pb = rng.randint(3, 15), rng.randint(6, 20)
        if pb == pa:
            pb += 3
        na, nb = rng.randint(4, 25), rng.randint(5, 30)
        qs = [
            f"Store menu: one order of {it1} costs ${pa}, one order of {it2} costs ${pb}. Total for {nb} {it2} and {na} {it1}?",
            f"Unit pricing shows {it2} = ${pb} and {it1} = ${pa}. Find the expense of {na} {it1} alongside {nb} {it2}.",
            f"{nm} buys {nb} units of {it2} at ${pb} and {na} units of {it1} at ${pa}. Sum of the two line totals?",
            f"Spending on {it1} is {na} items × ${pa}; spending on {it2} is {nb} items × ${pb}. Combined spend?",
            f"Calculate {na} times {pa} added to {nb} times {pb} (prices in dollars for {it1} and {it2}).",
            f"A receipt charges ${pa} apiece for {it1} and ${pb} apiece for {it2}. What is owed on {na} {it1} and {nb} {it2}?",
        ]
        return qs[v], _code([f"pa = {pa}", f"pb = {pb}", f"na = {na}", f"nb = {nb}", "x = na * pa", "y = nb * pb", "result = x + y"])

    if s == 7:
        ua, ub, f = rng.choice([("weeks", "days", 7), ("hours", "minutes", 60), ("meters", "cm", 100), ("dozens", "items", 12)])
        n = rng.randint(2, 18)
        qs = [
            f"How much is {n} {ua} expressed in units of {ub}?",
            f"Rewrite {n} measured in {ua} as a measurement in {ub}.",
            f"A duration of {n} {ua} translates to how many {ub}?",
            f"Convert the quantity {n} {ua} over into {ub} equivalents.",
            f"What number of {ub} matches {n} {ua}?",
            f"Give the {ub} value corresponding to {n} {ua}.",
        ]
        return qs[v], _code([f"n = {n}", f"f = {f}", "result = n * f"])

    if s == 8:
        r, d = rng.randint(4, 20), rng.randint(3, 12)
        off = rng.randint(10, 50)
        qs = [
            f"An account opening at ${off} receives a deposit of ${r} per day for {d} consecutive days. Closing total?",
            f"{nm} starts with {off} tokens and collects {r} more tokens daily across {d} days. Final token total?",
            f"Accumulated points after earning {r} points a day for {d} days on top of an initial {off} points?",
            f"Begin at {off} and add {r} repeatedly {d} times. Final value?",
            f"Base amount {off} increased by {r} for each of {d} days — what is the result?",
            f"A score starts at {off} and advances by {r} in each of {d} rounds. Ending score?",
        ]
        return qs[v], _code([f"r = {r}", f"d = {d}", f"o = {off}", "result = r * d + o"])

    if s == 9:
        p = rng.randint(5, 20)
        n = rng.randint(2, 6)
        cash = n * p + rng.randint(15, 80)
        qs = [
            f"Money left over from ${cash} once {n} items at ${p} each are paid for?",
            f"{nm} takes ${cash} shopping and spends ${p} on each of {n} {it1}. What remains in the wallet?",
            f"Compute the unspent portion of ${cash} after {n} charges of ${p}.",
            f"A purchase of {n} units at ${p} apiece is paid with ${cash}. Change received?",
            f"How much of ${cash} survives buying {n} packs costing ${p} each?",
            f"Net cash position after subtracting the bill for {n} items at ${p} from an initial ${cash}?",
        ]
        return qs[v], _code([f"cash = {cash}", f"n = {n}", f"p = {p}", "result = cash - n * p"])

    if s == 10:
        num, den, fw = rng.choice([(1, 2, "1/2"), (1, 3, "1/3"), (2, 3, "2/3"), (1, 4, "1/4"), (3, 4, "3/4"), (2, 5, "2/5")])
        k = rng.randint(5, 25)
        tot = den * k
        qs = [
            f"What number of {it1} survives when {fw} of {tot} {it1} are given to a neighbor?",
            f"A fraction {fw} of a group of {tot} {it1} is used. Count of unused {it1}?",
            f"Keep everything except {fw} of {tot} {it1}. Amount kept?",
            f"After discarding {fw} out of {tot} {it1}, how many {it1} are retained?",
            f"{tot} items minus a {fw} fraction of that same group — how many items left?",
            f"From {tot} {it1}, remove {num} of {den} equal shares and state what is left.",
        ]
        return qs[v], _code([f"t = {tot}", f"used = t * {num} // {den}", "result = t - used"])

    if s == 11:
        p, den = rng.choice([("0.5", 2), ("0.8", 5), ("0.25", 4), ("0.75", 4), ("0.4", 5), ("0.2", 5), ("1.5", 2), ("1.25", 4)])
        cnt = den * rng.randint(3, 20)
        qs = [
            f"Total charge for {cnt} units billed at ${p} apiece?",
            f"What does ${p} per unit come to for a quantity of {cnt} units?",
            f"Multiply ${p} by {cnt} to find the cost of buying {cnt} {it1}.",
            f"Each unit carries a ${p} fee. Fee for {cnt} units?",
            f"Calculate the expense for {cnt} purchases each costing ${p}.",
            f"At ${p} per item, find the invoice total for {cnt} items.",
        ]
        return qs[v], _code([f"n = {cnt}", f"cost = n * {p}", "result = cost"])

    if s == 12:
        p1, d1 = rng.choice([("0.5", 2), ("0.8", 5), ("0.25", 4)])
        p2, d2 = rng.choice([("1.5", 2), ("0.4", 5), ("1.2", 5), ("2.5", 2)])
        n1, n2 = d1 * rng.randint(3, 15), d2 * rng.randint(3, 15)
        qs = [
            f"Receipt lists {n2} × ${p2} for {it2} and {n1} × ${p1} for {it1}. Sum of line items?",
            f"Given {it1} at ${p1} and {it2} at ${p2}, evaluate the cost of {n1} {it1} plus {n2} {it2}.",
            f"A shopper pays ${p2} apiece for {n2} {it2} and ${p1} apiece for {n1} {it1}. Total dollars?",
            f"Multiply {n2} by {p2} and add the product of {n1} and {p1}. Final sum?",
            f"Items and tags: {it2} (${p2}) qty {n2}; {it1} (${p1}) qty {n1}. Total bill?",
            f"Find the total amount for {n1} units of {it1} at ${p1} and {n2} units of {it2} at ${p2}.",
        ]
        return qs[v], _code([f"a = {n1}", "b = " + p1, f"c = {n2}", "d = " + p2, "result = a * b + c * d"])

    if s == 13:
        p = rng.choice([5, 10, 15, 20, 25, 40, 50, 60, 75])
        n = 100 * rng.randint(3, 40)
        qs = [
            f"How many units are in a {p}% portion of {n} units?",
            f"Evaluate the {p} percent value of {n}.",
            f"Apply {p}% to a base amount of {n}. Result?",
            f"A group of {n} is split so {p}% go to one side. How many go to that side?",
            f"Take {p} percent from a total of {n}. Quantity?",
            f"What does {p} percent of {n} equal?",
        ]
        return qs[v], _code([f"n = {n}", f"result = n * {p} // 100"])

    if s == 14:
        p = rng.choice([10, 20, 25, 30, 40, 50])
        price = 100 * rng.randint(4, 30)
        qs = [
            f"A ${price} tag is reduced by {p}% in a clearance sale. Reduced tag value?",
            f"How much does a buyer pay for a ${price} purchase using a {p}% discount?",
            f"After deducting {p}% from ${price}, what sum remains?",
            f"Discounted value of ${price} at {p} percent off?",
            f"A ${price} subscription is offered at {p}% off. New subscription cost?",
            f"Find the sale price when ${price} is discounted {p}%.",
        ]
        return qs[v], _code([f"pz = {price}", f"disc = pz * {p} // 100", "result = pz - disc"])

    if s == 15:
        p = rng.choice([10, 20, 25, 50])
        price = 100 * rng.randint(4, 25)
        qs = [
            f"A ${price} price rises by {p}%. Increased price?",
            f"What value do you obtain by adding {p}% growth to {price}?",
            f"With a {p}% gain on ${price}, what is its new dollar value?",
            f"{nm}'s starting balance of ${price} increases by {p}%. New balance?",
            f"Grow {price} by {p} percent and state the final amount.",
            f"Compute the result of marking {price} up by {p}%.",
        ]
        return qs[v], _code([f"pz = {price}", f"inc = pz * {p} // 100", "result = pz + inc"])

    if s == 16:
        k = rng.choice([2, 3])
        ppl = "two" if k == 2 else "three"
        tot = rng.choice([20, 30, 36, 45, 60, 72])
        y = rng.choice([4, 5, 6, 10])
        qs = [
            f"A combined stash of {tot} {it1} belongs to {k} people; each receives {y} additional {it1}. New combined count?",
            f"Starting from {tot} points shared by {ppl} players, giving {y} points to every player makes their sum equal to what?",
            f"{tot} cookies belong to {k} friends collectively. After each friend bakes {y} more cookies, how many cookies exist?",
            f"The {k} members of a club pool {tot} stickers and then each buys {y} stickers. Group total now?",
            f"Add {y} to the share of each of {ppl} people who originally had {tot} in total. Final sum across them?",
            f"Collective possession goes from {tot} (held by {k} owners) up by {y} per owner. Final collective possession?",
        ]
        return qs[v], _code([f"tot = {tot}", f"y = {y}", f"result = tot + {k} * y"])

    if s == 17:
        a, b = rng.choice([(1, 3), (1, 4), (2, 3), (2, 5), (3, 5), (1, 2)])
        part = rng.randint(8, 25)
        ta, tb = a * part, b * part
        tot = ta + tb
        qs = [
            f"In a blend with ratio {a}:{b} of part A to part B totaling {tot} units, how many units belong to part A?",
            f"Divide ${tot} between X and Y in proportion {a} to {b}. Amount assigned to X (the {a} side)?",
            f"A total of {tot} is apportioned in ratio {a}:{b}. Size of the first portion ({a} ratio units)?",
            f"For ratio A:B = {a}:{b} with combined size {tot}, compute A.",
            f"{nm} partitions {tot} items into shares where the first share has {a} parts for every {b} parts in the second. Size of the first share?",
            f"Given a two-part split {a}:{b} of {tot}, find the value of {a} shares when total shares are {a + b}.",
        ]
        return qs[v], _code([f"t = {tot}", f"part = t // {a + b}", f"result = part * {a}"])

    if s == 18:
        l, w = rng.randint(4, 25), rng.randint(3, 20)
        qs = [
            f"A rectangular panel measures {l} units on the horizontal edge and {w} on the vertical edge. Square-unit area?",
            f"Compute square footage for a rectangle {l} feet by {w} feet.",
            f"Area enclosed by a rectangle of length {l} and width {w}?",
            f"What is the product of the length {l} and width {w} of a rectangle?",
            f"How many square units does a {l}×{w} rectangle span?",
            f"Find the area value for dimensions {l} and {w} (rectangle).",
        ]
        return qs[v], _code([f"l = {l}", f"w = {w}", "result = l * w"])

    if s == 19:
        l, w = rng.randint(5, 30), rng.randint(3, 22)
        qs = [
            f"Length around the outside of a rectangle with side lengths {l} and {w}?",
            f"A rectangular yard is {l} yards by {w} yards. How many yards of border wrap all around it?",
            f"Give the distance of one complete lap around a {l} by {w} rectangle.",
            f"Add twice {l} and twice {w} to find the boundary length.",
            f"Combined length of every edge of a {l}-by-{w} rectangle?",
            f"Measure of the full closed outline of a rectangle {l} units long and {w} units wide?",
        ]
        return qs[v], _code([f"l = {l}", f"w = {w}", "result = 2 * (l + w)"])

    if s == 20:
        w = rng.randint(3, 18)
        l = rng.randint(4, 20)
        area = l * w
        qs = [
            f"A rectangle's area equals {area} and one factor of its side product is {w}. Find the other side factor.",
            f"Given A = {area} and width {w}, use division to recover the length.",
            f"How long is a rectangle with {area} square units of area and a width of {w} units?",
            f"Identify the length L satisfying {w} × L = {area}.",
            f"An {area}-square-meter floor is {w} meters wide. Length in meters?",
            f"Determine the unknown side of a rectangle whose known side is {w} and whose area is {area}.",
        ]
        return qs[v], _code([f"area = {area}", f"w = {w}", "result = area // w"])

    if s == 21:
        q1 = rng.randint(6, 40)
        a, b = q1 - 3, q1 + 1
        c = 3 * q1 - a - b
        qs = [
            f"Arithmetic mean of the set {{{a}, {b}, {c}}}?",
            f"Three heights {a}, {b}, {c} are averaged. Average value?",
            f"Calculate the mean by summing {a}, {b}, and {c} and dividing by 3.",
            f"What mean value represents {a}, {b}, and {c} together?",
            f"A student's three grades are {a}, {b}, {c}. Mean grade?",
            f"Average of {a}, {b} and {c} as an exact integer?",
        ]
        return qs[v], _code([f"a = {a}", f"b = {b}", f"c = {c}", "result = (a + b + c) // 3"])

    if s == 22:
        k = rng.randint(4, 35)
        y = rng.randint(12, 90)
        x = y + k
        qs = [
            f"Person A has {x} marbles, which is {k} above Person B's count. Marbles held by Person B?",
            f"Given that {x} is larger than an unknown number by {k}, find the unknown number.",
            f"A post is {x} inches tall, exceeding another post by {k} inches. Height of the shorter post?",
            f"The sum of two numbers is not given, but one is {x} and it exceeds the other by {k}. Smaller number?",
            f"{x} minus an unknown equals {k}. Find the unknown.",
            f"{nm} finished {k} places ahead in points with {x} total points over Riley's score, which was {x - k}?" if False else f"Riley scored {k} fewer points than {nm}, whose score was {x}. How many points did Riley score?",
        ]
        return qs[v], _code([f"x = {x}", f"k = {k}", "result = x - k"])

    if s == 23:
        x = rng.randint(40, 100)
        a, b = rng.randint(5, 25), rng.randint(5, 20)
        c = rng.randint(10, 30)
        qs = [
            f"Start with {x}, deduct {a}, deduct {b}, and credit {c}. Ending total?",
            f"From a balance of ${x}, subtract charges of ${a} and ${b} and add a refund of ${c}. Final balance?",
            f"Evaluate ({x} - {a} - {b}) + {c}.",
            f"A box begins with {x} {it1}; removing {a} and then {b} and adding {c} leaves how many {it1}?",
            f"Take away {a} and {b} successively from {x}, then put {c} back. Final result?",
            f"What is {x} after two subtractions of {a} and {b} and one addition of {c}?",
        ]
        return qs[v], _code([f"x = {x}", f"a = {a}", f"b = {b}", f"c = {c}", "result = x - a - b + c"])

    if s == 24:
        v1, t1 = rng.randint(5, 25), rng.randint(2, 8)
        v2, t2 = rng.randint(6, 30), rng.randint(2, 7)
        qs = [
            f"Journey part A: {v1} km/h for {t1} h. Journey part B: {v2} km/h for {t2} h. Total km?",
            f"Distance covered in two legs where leg one is {t1} hours at {v1} speed and leg two is {t2} hours at {v2} speed?",
            f"Compute total travel length for rate {v1} over {t1} hours plus rate {v2} over {t2} hours.",
            f"A vehicle moves at {v1} mph for {t1} hours before switching to {v2} mph for {t2} hours. Mileage?",
            f"Sum of {v1}×{t1} and {v2}×{t2} as a distance total.",
            f"Find combined ground covered during {t1} hours of {v1} speed and {t2} hours of {v2} speed.",
        ]
        return qs[v], _code([f"v1 = {v1}", f"t1 = {t1}", f"v2 = {v2}", f"t2 = {t2}", "d1 = v1 * t1", "d2 = v2 * t2", "result = d1 + d2"])

    # s == 25
    buy = rng.randint(10, 30)
    sell = buy + rng.randint(3, 15)
    n = rng.randint(10, 60)
    qs = [
        f"Net return on selling {n} units at ${sell} apiece after acquiring them for ${buy} apiece?",
        f"Find the dollar profit made from {n} items costing ${buy} wholesale and selling at ${sell} retail.",
        f"Profit margin times quantity: margin = ${sell} - ${buy}, quantity = {n}. Margin total?".replace("Margin total?", "Total margin?"),
        f"A shop's cost per unit is ${buy} and retail per unit is ${sell}; what is its profit on {n} units?",
        f"Calculate {n} × (${sell} − ${buy}) for profit in dollars.".replace("−", "-"),
        f"Gain per item is ${sell} minus ${buy}; total gain across {n} items?",
    ]
    return qs[v], _code([f"b = {buy}", f"s = {sell}", f"n = {n}", "result = n * (s - b)"])


# ---------------- Public API + leak checks ----------------

_NAME_RE = re.compile(r"\b(" + "|".join(re.escape(n.lower()) for n in NAMES) + r")\b")
_ITEM_WORDS = set()
for a, b in NOUN_PAIRS + [("eggs", "milk"), ("books", "books")]:
    _ITEM_WORDS.add(a.lower())
    _ITEM_WORDS.add(b.lower())
_ITEM_RE = re.compile(r"\b(" + "|".join(sorted(re.escape(w) for w in _ITEM_WORDS), ) + r")\b")


def skeletonize(q: str) -> str:
    """Normalize a question to its lexical skeleton (numbers->N, names->NM, items->IT)."""
    s = q.lower()
    if s.startswith("q: "):
        s = s[3:]
    if s.endswith(" a:"):
        s = s[:-3]
    s = _NAME_RE.sub("nm", s)
    s = re.sub(r"\d+(?:\.\d+)?", "N", s)
    s = _ITEM_RE.sub("IT", s)
    s = re.sub(r"[^a-z%]+", " ", s)
    return " ".join(s.split())


def benchmark_template_skeletons() -> set:
    skels = set()
    # Original optionb_words all variants (be extra strict: never share skeleton with ANY variant of benchmark gen_pair!)
    # Actually keep benchmark ood_phrasing (variant 5) + id_template + bench_b strictly disjoint; excluding all 6 variants of gen_pair too is safest.
    rng = random.Random(98765)
    for s in range(26):
        for v in range(6):
            q, _ = gen_pair(rng, s, v)
            skels.add(skeletonize(q))
        for v in range(6):
            q, _ = bench_b_pair(rng, s, v)
            skels.add(skeletonize(q))
    return skels


_CACHE_SKELS = None


def is_forbidden_skeleton(q: str) -> bool:
    global _CACHE_SKELS
    if _CACHE_SKELS is None:
        _CACHE_SKELS = benchmark_template_skeletons()
    return skeletonize(q) in _CACHE_SKELS


def make_para_sft_example(tok, rng: random.Random):
    """Sample a paraphrase-diverse SFT example from schemas 0..25 ONLY (never benchmark skeletons)."""
    for _ in range(30):
        s = rng.choice(TRAIN_SCHEMAS)
        q, code = para_pair(rng, s, style=-1)
        if is_forbidden_skeleton(q):
            continue
        cp = compile_clean_program(tok, q, code, max_seq_len=900, min_ops=1)
        if cp is not None:
            d = make_sft_dict(cp, fam="para_sft")
            d["schema_id"] = s
            return d
    return None


def make_para_rl_task(tok, rng: random.Random) -> RLTask:
    for _ in range(30):
        s = rng.choice(TRAIN_SCHEMAS)
        q, code = para_pair(rng, s, style=-1)
        if is_forbidden_skeleton(q):
            continue
        cp = compile_clean_program(tok, q, code, max_seq_len=900, min_ops=1)
        if cp is not None:
            return RLTask(fam="para_rl", prompt=cp.prompt, gold=int(cp.ans), target_seq=[int(cp.ans)], soft_max_prints=4)
    raise RuntimeError("could not make para RL task")


def make_para_eval_items(tok, n: int = 400, seed: int = 555):
    """Frozen brand-new held-out paraphrase benchmark `ood_phrasing_b` (variants 0..5 of bench_b_pair)."""
    rng = random.Random(seed)
    items = []
    while len(items) < n:
        s = rng.choice(TRAIN_SCHEMAS)
        v = rng.randrange(6)
        q, code = bench_b_pair(rng, s, v)
        cp = compile_clean_program(tok, q, code, max_seq_len=900, min_ops=1)
        if cp is not None:
            items.append({"fam": "optb_ood_phrasing_b", "prompt": cp.prompt, "gold": cp.ans, "schema_id": s, "variant": v})
    return items
