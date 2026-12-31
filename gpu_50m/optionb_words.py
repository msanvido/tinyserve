"""Option B rich structured word-problem generator with non-memorization evaluation splits.

32 relation schemas (0..25 train schemas; 26..31 HELD-OUT OOD schemas).
Each schema has 6 distinct phrasing templates (variant 0..5):
  - Training ('train'): samples schemas 0..25 ONLY, variants 0..4 (never variant 5, never schemas 26..31).
  - Eval split 'id_template': schemas 0..25, variants 0..4, fresh random numbers.
  - Eval split 'ood_phrasing': schemas 0..25, HELD-OUT variant 5 (never trained on that phrasing!).
  - Eval split 'ood_schema': held-out schemas 26..31 (never trained on those relations at all).

Every (question, code) pair is compiled by clean_compiler.compile_clean_program (local-RPN,
zero computed-value inlining, verified in Interpreter against Python execution).
"""
from __future__ import annotations

from fractions import Fraction
import random

from tinyllmvm.clean_compiler import compile_clean_program, make_sft_dict

NAMES = ["Maya", "Leo", "Sam", "Nora", "Eli", "Zoe", "Ben", "Anna", "Tom", "Mia", "Liam", "Olivia",
         "Noah", "Emma", "Lucas", "Sofia", "Ethan", "Chloe", "Omar", "Ruby"]
NOUN_PAIRS = [
    ("apples", "oranges"), ("pens", "pencils"), ("muffins", "bagels"), ("books", "notebooks"),
    ("roses", "tulips"), ("marbles", "beads"), ("shirts", "socks"), ("cookies", "brownies"),
]
SINGLE_ITEMS = ["apples", "marbles", "tickets", "stickers", "coins", "shells", "cards", "stamps"]
W_SMALL = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight",
           9: "nine", 10: "ten", 11: "eleven", 12: "twelve", 15: "fifteen", 20: "twenty"}

TRAIN_SCHEMAS = list(range(26))
HELDOUT_SCHEMAS = list(range(26, 32))
TRAIN_VARIANTS = [0, 1, 2, 3, 4]
HELDOUT_VARIANT = 5


def _code(lines):
    body = "\n".join(f"    {ln}" for ln in lines + ["return result"])
    return f"def simple_math_problem() -> int:\n{body}\n"


def _pro_sex(nm):
    return "she" if nm in ("Maya", "Nora", "Zoe", "Anna", "Mia", "Olivia", "Emma", "Sofia", "Chloe", "Ruby") else "he"


def gen_pair(rng: random.Random, schema: int, variant: int):
    s, v = schema, variant
    nm = rng.choice(NAMES)
    it1, it2 = rng.choice(NOUN_PAIRS)
    pr = _pro_sex(nm)

    if s == 0:  # additive combine
        a, b = rng.randint(12, 95), rng.randint(11, 80)
        qs = [
            f"{nm} has {a} {it1} and buys {b} more. How many {it1} does {pr} have now?",
            f"There are {a} {it1} in one crate and {b} in another. How many {it1} are there altogether?",
            f"{nm} starts with {a} {it1}. A friend gives {pr} {b} more {it1}. What is the new total?",
            f"A shop stocks {a} {it1} on Monday and receives a shipment of {b} {it1} on Tuesday. Total stock?",
            f"If you combine {a} {it1} with {b} additional {it1}, how many do you have?",
            f"{nm} counts {a} {it1} in the morning and finds {b} extra {it1} in the afternoon. Total {it1} count?",
        ]
        return qs[v], _code([f"a = {a}", f"b = {b}", "result = a + b"])

    if s == 1:  # subtract give away
        a, b = rng.randint(30, 120), rng.randint(5, 29)
        qs = [
            f"{nm} has {a} {it1} and gives away {b} of them. How many {it1} remain?",
            f"A jar holds {a} {it1}. After {b} {it1} are removed, how many are left in the jar?",
            f"{nm} bought {a} {it1} and ate {b} {it1} for lunch. How many {it1} are left?",
            f"Out of {a} {it1} in a box, {b} were sold today. How many {it1} are still in the box?",
            f"{nm} had {a} {it1} but lost {b} {it1} on the way home. How many remain?",
            f"Starting with {a} {it1}, subtract {b} {it1}. What is the remaining amount?",
        ]
        return qs[v], _code([f"a = {a}", f"b = {b}", "result = a - b"])

    if s == 2:  # missing initial (used + left)
        used, left = rng.randint(8, 60), rng.randint(10, 90)
        qs = [
            f"{nm} used {used} {it1} and still has {left} {it1} left. How many {it1} did {pr} start with?",
            f"After spending {used} {it1}, {nm} has {left} {it1} remaining. How many did {pr} have originally?",
            f"Some {it1} were taken from a box leaving {left} behind, and {used} were taken out. How many were there initially?",
            f"{nm} gave away {used} {it1} and has {left} left in the bag. How many {it1} were in the bag at first?",
            f"A basket has {left} {it1} after {used} {it1} were removed. How many {it1} did the basket originally hold?",
            f"To find the starting amount when {nm} used {used} {it1} and kept {left}, what is the original total?",
        ]
        return qs[v], _code([f"u = {used}", f"l = {left}", "result = u + l"])

    if s == 3:  # net change (a + b - c)
        a, b = rng.randint(20, 80), rng.randint(15, 50)
        c = rng.randint(5, a + b - 5)
        qs = [
            f"{nm} has {a} {it1}, receives {b} more, and then gives {c} to a friend. How many remain?",
            f"A shop has {a} {it1}, gets a delivery of {b}, and sells {c} during the day. How many are left?",
            f"Start with {a} {it1}, add {b} {it1}, then remove {c} {it1}. How many do you end with?",
            f"{nm} collects {a} {it1} in the morning and {b} in the afternoon, then donates {c}. Final count?",
            f"A tank holds {a} liters and gains {b} liters before {c} liters are drained. Final amount?",
            f"{nm} begins with {a} {it1}, adds {b}, loses {c}. How many {it1} does {pr} have now?",
        ]
        return qs[v], _code([f"a = {a}", f"b = {b}", f"c = {c}", "result = (a + b) - c"])

    if s == 4:  # packs * per_pack
        n, k = rng.randint(4, 25), rng.randint(6, 30)
        qs = [
            f"Each box holds {k} {it1}. How many {it1} are in {n} boxes?",
            f"{nm} buys {n} packs of {it1} with {k} {it1} in each pack. Total number of {it1}?",
            f"There are {n} cartons, and every carton contains {k} {it1}. How many {it1} total?",
            f"A case includes {k} {it1}; how many {it1} come in {n} identical cases?",
            f"How many {it1} do you get if you have {n} sets of {k} {it1} each?",
            f"One crate packs {k} {it1}. Compute the total {it1} across {n} crates.",
        ]
        return qs[v], _code([f"n = {n}", f"k = {k}", "result = n * k"])

    if s == 5:  # combine then share: (a+b)//k exact
        k = rng.randint(3, 9)
        qpart = rng.randint(5, 40)
        tot = k * qpart
        a = rng.randint(2, tot - 2)
        b = tot - a
        qs = [
            f"{a} boys and {b} girls team up and split {it1} equally into groups of {k}. Actually, they pool {tot} {it1} and share equally among {k} friends. How many does each friend get?" if False else f"There are {tot} {it1} split equally among {k} friends. How many {it1} does each friend receive?",
            f"{nm} has {a} {it1} and a sibling has {b} {it1}. They combine them and divide equally into {k} bags. How many {it1} go into each bag?",
            f"Two classes bring {a} and {b} {it1} respectively. All {it1} are shared equally between {k} classrooms. How many per classroom?",
            f"A baker makes {a} muffins in one tray and {b} in another, then packs them equally into {k} boxes. How many per box?",
            f"If {tot} {it1} are divided into {k} equal shares, what is the size of one share?",
            f"Combining {a} and {b} {it1} gives a total that is shared evenly across {k} baskets. How many {it1} per basket?",
        ]
        return qs[v], _code([f"a = {a}", f"b = {b}", f"k = {k}", "result = (a + b) // k"])

    if s == 6:  # two-type sum with shuffled mention order (targets pairing)
        pa, pb = rng.randint(3, 15), rng.randint(6, 20)
        if pb == pa:
            pb += 4
        na, nb = rng.randint(4, 25), rng.randint(5, 30)
        qs = [
            f"{it1.capitalize()} cost ${pa} each and {it2} cost ${pb} each. {nm} buys {na} {it1} and {nb} {it2}. Total cost?",
            f"{nm} buys {nb} {it2} at ${pb} apiece and {na} {it1} at ${pa} apiece. What is the total bill?",
            f"The price of {it1} is ${pa} and the price of {it2} is ${pb}. Find the cost of {nb} {it2} plus {na} {it1}.",
            f"At a store, {it1} are ${pa} and {it2} are ${pb}. How much for {na} {it1} together with {nb} {it2}?",
            f"{nm} orders {nb} portions of {it2} (${pb} each) and {na} portions of {it1} (${pa} each). How much is that?",
            f"Given that {it2} sell for ${pb} while {it1} sell for ${pa}, compute the price of buying {na} {it1} and {nb} {it2}.",
        ]
        return qs[v], _code([f"pa = {pa}", f"pb = {pb}", f"na = {na}", f"nb = {nb}", "x = na * pa", "y = nb * pb", "result = x + y"])

    if s == 7:  # unit conversion (weeks->days, hours->minutes, meters->cm)
        unit_a, unit_b, factor = rng.choice([("weeks", "days", 7), ("hours", "minutes", 60), ("meters", "cm", 100), ("dozens", "items", 12)])
        n = rng.randint(2, 18)
        qs = [
            f"How many {unit_b} are in {n} {unit_a}?",
            f"{nm} measures {n} {unit_a}. Express this quantity in {unit_b}.",
            f"A project lasts {n} {unit_a}. Convert that duration to {unit_b}.",
            f"Given {n} {unit_a}, what is the equivalent number of {unit_b}?",
            f"One {unit_a.rstrip('s')} equals {factor} {unit_b}. How many {unit_b} equal {n} {unit_a}?",
            f"Convert {n} {unit_a} into {unit_b} using the standard conversion rate.",
        ]
        return qs[v], _code([f"n = {n}", f"f = {factor}", "result = n * f"])

    if s == 8:  # rate * days + offset
        r, d = rng.randint(4, 20), rng.randint(3, 12)
        off = rng.randint(10, 50)
        qs = [
            f"{nm} saves ${r} every day for {d} days and starts with ${off} already saved. Total savings?",
            f"An account starts with ${off} and gains ${r} per day for {d} days. Final balance?",
            f"If you earn ${r} daily over {d} days plus a ${off} bonus at the start, how much do you have?",
            f"A tank has {off} liters initially and adds {r} liters daily for {d} days. Final volume in liters?",
            f"Over {d} days at {r} pages per day, {nm} reads plus an extra {off} pages. Total pages read?",
            f"Starting at {off} points and adding {r} points for each of {d} rounds, what is the score?",
        ]
        return qs[v], _code([f"r = {r}", f"d = {d}", f"o = {off}", "result = r * d + o"])

    if s == 9:  # change from cash: cash - n*p
        p = rng.randint(5, 20)
        n = rng.randint(2, 6)
        cash = n * p + rng.randint(15, 80)
        qs = [
            f"{nm} has ${cash} and buys {n} items costing ${p} each. How much change does {pr} get?",
            f"With ${cash} in hand, {nm} spends ${p} on each of {n} {it1}. How much money is left?",
            f"How much money remains from ${cash} after buying {n} {it1} priced at ${p} apiece?",
            f"An item costs ${p}; if you pay for {n} of them with a ${cash} bill, what is the change?",
            f"{nm} brings ${cash} to the store and buys {n} packs for ${p} each. Cash left after purchase?",
            f"Subtract the cost of {n} units at ${p} per unit from a budget of ${cash}. Remaining budget?",
        ]
        return qs[v], _code([f"cash = {cash}", f"n = {n}", f"p = {p}", "result = cash - n * p"])

    if s == 10:  # fraction given away -> remainder
        num, den, fw = rng.choice([(1, 2, "half"), (1, 3, "a third"), (2, 3, "two thirds"), (1, 4, "a quarter"), (3, 4, "three quarters"), (2, 5, "two fifths")])
        k = rng.randint(5, 25)
        tot = den * k
        qs = [
            f"{nm} has {tot} {it1} and gives away {fw} of them. How many {it1} remain?",
            f"Out of {tot} {it1}, {nm} eats {fw}. How many {it1} are left?",
            f"A crate contains {tot} {it1}; if {fw} are sold, how many are still in the crate?",
            f"What is the remainder after removing {fw} of {tot} {it1}?",
            f"{nm} donates {fw} of {pr} {tot} {it1}. How many {it1} does {pr} keep?",
            f"Starting with {tot} {it1}, you remove {fw} of the total. Count what is left.",
        ]
        return qs[v], _code([f"t = {tot}", "used = t * " + str(num) + " // " + str(den), "result = t - used"])

    if s == 11:  # decimal unit price * multiple count -> integer cost
        p, den = rng.choice([("0.5", 2), ("0.8", 5), ("0.25", 4), ("0.75", 4), ("0.4", 5), ("0.2", 5), ("1.5", 2), ("1.25", 4)])
        cnt = den * rng.randint(3, 20)
        qs = [
            f"Each item costs ${p}. How much do {cnt} items cost?",
            f"{nm} buys {cnt} {it1} priced at ${p} each. What is the total price?",
            f"A single sticker pack sells for ${p}; what is the bill for {cnt} packs?",
            f"Find the total cost of {cnt} units at ${p} per unit.",
            f"How much money is needed to buy {cnt} pieces when each costs ${p}?",
            f"At ${p} apiece, calculate the price of {cnt} pieces.",
        ]
        return qs[v], _code([f"n = {cnt}", f"cost = n * {p}", "result = cost"])

    if s == 12:  # two decimal rates
        p1, d1 = rng.choice([("0.5", 2), ("0.8", 5), ("0.25", 4)])
        p2, d2 = rng.choice([("1.5", 2), ("0.4", 5), ("1.2", 5), ("2.5", 2)])
        n1, n2 = d1 * rng.randint(3, 15), d2 * rng.randint(3, 15)
        qs = [
            f"{it1.capitalize()} are ${p1} and {it2} are ${p2}. Total price for {n1} {it1} and {n2} {it2}?",
            f"{nm} buys {n1} {it1} (${p1} each) and {n2} {it2} (${p2} each). How much does {pr} pay?",
            f"Compute the cost of {n2} {it2} at ${p2} together with {n1} {it1} at ${p1}.",
            f"Price per {it1} is ${p1}; price per {it2} is ${p2}. What is the bill for {n1} {it1} and {n2} {it2}?",
            f"How much for {n1} {it1} plus {n2} {it2} when their prices are ${p1} and ${p2}?",
            f"A shopper picks {n2} {it2} (${p2}) and {n1} {it1} (${p1}). Total checkout amount?",
        ]
        return qs[v], _code([f"a = {n1}", "b = " + p1, f"c = {n2}", "d = " + p2, "result = a * b + c * d"])

    if s == 13:  # percent of
        p = rng.choice([5, 10, 15, 20, 25, 40, 50, 60, 75])
        n = 100 * rng.randint(3, 40)
        qs = [
            f"What is {p}% of {n}?",
            f"{nm} gets a tip equal to {p}% of ${n}. How many dollars is the tip?",
            f"A school has {n} students and {p}% of them play an instrument. How many play an instrument?",
            f"Compute {p} percent of {n}.",
            f"Out of {n} items, {p}% pass inspection. How many items pass?",
            f"Find {p}% of the quantity {n}.",
        ]
        return qs[v], _code([f"n = {n}", f"result = n * {p} // 100"])

    if s == 14:  # percent discount price
        p = rng.choice([10, 20, 25, 30, 40, 50])
        price = 100 * rng.randint(4, 30)
        qs = [
            f"A jacket costs ${price} and is on sale for {p}% off. What is the sale price?",
            f"An item originally priced at ${price} has a {p}% discount. Final price after discount?",
            f"{nm} buys a bag for ${price} minus a {p}% discount. How much does {pr} pay?",
            f"After a {p}% reduction on ${price}, what is the new price?",
            f"Calculate the discounted price of ${price} with {p}% off.",
            f"A store reduces ${price} by {p}%. How much does the customer pay?",
        ]
        return qs[v], _code([f"pz = {price}", f"disc = pz * {p} // 100", "result = pz - disc"])

    if s == 15:  # percent increase
        p = rng.choice([10, 20, 25, 50])
        price = 100 * rng.randint(4, 25)
        qs = [
            f"A population of {price} grows by {p}%. What is the new population?",
            f"An investment of ${price} gains {p}% interest. What is its new value?",
            f"The price of ${price} increases by {p}%. Find the increased price.",
            f"{nm} had {price} points and earns {p}% more points. New point total?",
            f"If ${price} rises by {p} percent, how much is it worth now?",
            f"Calculate ${price} plus a {p}% markup.",
        ]
        return qs[v], _code([f"pz = {price}", f"inc = pz * {p} // 100", "result = pz + inc"])

    if s == 16:  # multi-person equal addition (Mode B grounding)
        k = rng.choice([2, 3])
        ppl = ["two", "three"][k - 2]
        tot = rng.choice([20, 30, 36, 45, 60, 72])
        y = rng.choice([4, 5, 6, 10])
        qs = [
            f"A group of {ppl} friends has {tot} marbles in all. If each friend receives {y} more marbles, how many marbles do they have together?",
            f"The combined count for {ppl} people is {tot}. Each of the {ppl} people adds {y} to their count. What is the new combined count?",
            f"{tot} candies are shared among {ppl} children. Then every one of the {ppl} children gets {y} extra candies. How many candies in total now?",
            f"If {ppl} students together scored {tot} points and each gains {y} bonus points, what is their new total score?",
            f"Altogether {ppl} teammates own {tot} cards. Each teammate buys {y} more cards. Total cards now?",
            f"A group of {ppl} people collectively has {tot} coins. If each person gets {y} more coins, how many coins do they have now?",
        ]
        return qs[v], _code([f"tot = {tot}", f"y = {y}", "result = tot + " + str(k) + " * y"])

    if s == 17:  # ratio partition a:b total T -> part a
        a, b = rng.choice([(1, 3), (1, 4), (2, 3), (2, 5), (3, 5), (1, 2)])
        part = rng.randint(8, 25)
        ta, tb = a * part, b * part
        tot = ta + tb
        qs = [
            f"{nm} and Tom split ${tot} in the ratio {a}:{b}. How much money does {nm} (the {a} share) receive?",
            f"A mixture of juice and water is in the ratio {a}:{b} and totals {tot} liters. How many liters of juice ({a} part) are there?",
            f"Red and blue beads are in ratio {a}:{b} with {tot} beads total. How many red beads are there?",
            f"Two numbers are in the ratio {a}:{b} and add up to {tot}. Find the smaller/larger {a}-part share.",
            f"Divide {tot} in the ratio {a}:{b}. What is the value of the {a} part?",
            f"For every {a} units of A there are {b} units of B in a total of {tot} units. How many units of A?",
        ]
        return qs[v], _code([f"t = {tot}", "part = t // " + str(a + b), f"result = part * {a}"])

    if s == 18:  # rectangle area
        l, w = rng.randint(4, 25), rng.randint(3, 20)
        qs = [
            f"A rectangle is {l} meters long and {w} meters wide. What is its area in square meters?",
            f"Find the area of a garden measuring {l} m by {w} m.",
            f"What is the area of a floor with length {l} and width {w}?",
            f"A rectangle has dimensions {l} cm and {w} cm. Compute its area.",
            f"Calculate the area of a {l} by {w} rectangle.",
            f"How many square tiles fit in a {l} by {w} rectangle (1 tile per square unit)?",
        ]
        return qs[v], _code([f"l = {l}", f"w = {w}", "result = l * w"])

    if s == 19:  # perimeter
        l, w = rng.randint(5, 30), rng.randint(3, 22)
        qs = [
            f"Find the perimeter of a rectangle with length {l} and width {w}.",
            f"A fence surrounds a rectangular yard {l} m long and {w} m wide. How many meters of fence are needed?",
            f"Compute the perimeter of a {l} by {w} rectangle.",
            f"What is the total boundary length around a rectangle of sides {l} and {w}?",
            f"A picture frame measures {l} cm by {w} cm. How long is its outer perimeter?",
            f"Sum of all four sides of a rectangle with length {l} and width {w}?",
        ]
        return qs[v], _code([f"l = {l}", f"w = {w}", "result = 2 * (l + w)"])

    if s == 20:  # missing side from area
        w = rng.randint(3, 18)
        l = rng.randint(4, 20)
        area = l * w
        qs = [
            f"A rectangle has area {area} square units and width {w}. What is its length?",
            f"The area of a garden is {area} m² and its width is {w} m. Find its length.",
            f"If a rectangle covers {area} square cm with one side {w} cm, find the other side.",
            f"Given area = {area} and height = {w}, calculate the base length.",
            f"A rug is {area} square feet in area and {w} feet wide. How long is it?",
            f"What side length multiplies by {w} to give area {area}?",
        ]
        return qs[v], _code([f"area = {area}", f"w = {w}", "result = area // w"])

    if s == 21:  # average of 3 integers exact
        q1 = rng.randint(6, 40)
        a = q1 - 3
        b = q1 + 1
        c = 3 * q1 - a - b
        qs = [
            f"Three test scores are {a}, {b}, and {c}. What is their average score?",
            f"A student scores {a}, {b}, and {c} on three quizzes. Find the mean score.",
            f"Compute the arithmetic mean of {a}, {b}, and {c}.",
            f"The heights of three plants are {a}, {b}, and {c} cm. What is the average height?",
            f"Find the average of the three numbers {a}, {b}, {c}.",
            f"{nm} ran {a}, {b}, and {c} laps on three days. Average laps per day?",
        ]
        return qs[v], _code([f"a = {a}", f"b = {b}", f"c = {c}", "result = (a + b + c) // 3"])

    if s == 22:  # x is k more than y -> y = x - k
        k = rng.randint(4, 35)
        y = rng.randint(12, 90)
        x = y + k
        qs = [
            f"{nm} has {x} points, which is {k} more than Leo. How many points does Leo have?",
            f"A red stick is {x} cm long — {k} cm longer than a blue stick. Find the blue stick length.",
            f"Anna has {k} more stickers than {nm}. Anna has {x} stickers. How many does {nm} have?",
            f"Box A weighs {x} kg and is {k} kg heavier than Box B. Weight of Box B?",
            f"{x} is {k} greater than some number y. What is y?",
            f"Team Red scored {x}, beating Team Blue by {k} points. How many did Team Blue score?",
        ]
        return qs[v], _code([f"x = {x}", f"k = {k}", "result = x - k"])

    if s == 23:  # x - a - b + c 4-step chain
        x = rng.randint(40, 100)
        a, b = rng.randint(5, 25), rng.randint(5, 20)
        c = rng.randint(10, 30)
        qs = [
            f"{nm} starts with {x} coins, spends {a} at one shop and {b} at another, then earns {c}. Coins left?",
            f"A box has {x} items; {a} are removed in the morning, {b} in the afternoon, and {c} are added at night. Final count?",
            f"Begin with {x}, subtract {a} and {b}, then add {c}. Result?",
            f"From {x} apples, {a} are eaten and {b} given away; afterwards {c} new apples are bought. Total now?",
            f"A bank account starts at ${x}, withdraws ${a} then ${b}, and deposits ${c}. Balance?",
            f"Count {x} minus {a} minus {b} plus {c}.",
        ]
        return qs[v], _code([f"x = {x}", f"a = {a}", f"b = {b}", f"c = {c}", "result = x - a - b + c"])

    if s == 24:  # two-leg distance speed*time
        v1, t1 = rng.randint(5, 25), rng.randint(2, 8)
        v2, t2 = rng.randint(6, 30), rng.randint(2, 7)
        qs = [
            f"A car drives {t1} hours at {v1} mph, then {t2} hours at {v2} mph. Total distance traveled?",
            f"{nm} cycles for {t1} hours at {v1} km/h and walks for {t2} hours at {v2} km/h. Total distance?",
            f"First leg covers {v1} speed for {t1} time units; second leg covers {v2} speed for {t2} units. Total distance?",
            f"How far does a train go in {t1} hours at {v1} km/h plus {t2} hours at {v2} km/h?",
            f"A bird flies {t1} hours at {v1} m/s and glides at {v2} m/s for {t2} hours. Total distance?",
            f"Sum the distance of a {t1}-hour trip at {v1} per hour and a {t2}-hour trip at {v2} per hour.",
        ]
        return qs[v], _code([f"v1 = {v1}", f"t1 = {t1}", f"v2 = {v2}", f"t2 = {t2}", "d1 = v1 * t1", "d2 = v2 * t2", "result = d1 + d2"])

    if s == 25:  # profit = n*(sell - buy)
        buy = rng.randint(10, 30)
        sell = buy + rng.randint(3, 15)
        n = rng.randint(10, 60)
        qs = [
            f"A shop buys {n} items at ${buy} each and sells them all at ${sell} each. Total profit?",
            f"{nm} buys {it1} wholesale for ${buy} and resells each for ${sell}. Profit on {n} units?",
            f"Cost per unit is ${buy}, selling price per unit is ${sell}; profit for selling {n} units?",
            f"Find the total profit from selling {n} items bought at ${buy} and sold at ${sell}.",
            f"Each unit earns a margin of ${sell} minus ${buy}. Profit on {n} units?",
            f"Revenue is ${sell} per unit on {n} sales against a cost of ${buy} per unit. Net profit?",
        ]
        return qs[v], _code([f"b = {buy}", f"s = {sell}", f"n = {n}", "result = n * (s - b)"])

    # ---------------- HELD-OUT SCHEMAS 26..31 (never in SFT) ----------------
    if s == 26:  # fraction given away then replenished: t - t*n//d + extra
        num, den = rng.choice([(1, 3), (1, 4), (1, 2), (2, 5)])
        k = rng.randint(6, 20)
        t = den * k
        ex = rng.randint(5, 25)
        qs = [
            f"{nm} had {t} apples, gave away {num}/{den} of them, and then received {ex} new apples. How many apples now?",
            f"Start with {t} coins, lose {num}/{den} of them, then win {ex} more. Final amount?",
            f"A shelf holds {t} books; after removing {num}/{den} of them, {ex} books are added. Final book count?",
            f"From {t} stickers, give away {num}/{den} and later buy {ex} more. How many stickers total?",
            f"{t} minus {num}/{den} of {t}, plus {ex} — what is the result?",
            f"A farmer harvests {t} carrots, sells {num}/{den} of them, and harvests {ex} more the next day. Total now?",
        ]
        return qs[v], _code([f"t = {t}", "used = t * " + str(num) + " // " + str(den), f"ex = {ex}", "result = t - used + ex"])

    if s == 27:  # discount then tax/fee flat integer: price - price*p//100 + fee (choose fee int)
        p = rng.choice([10, 20, 25, 50])
        price = 100 * rng.randint(5, 20)
        fee = rng.choice([5, 8, 12, 15])
        qs = [
            f"A coat priced at ${price} is discounted by {p}%, and a ${fee} shipping fee is added. Final cost?",
            f"Item ${price} gets {p}% off plus ${fee} handling charge. How much is paid?",
            f"Apply a {p}% discount to ${price}, then add ${fee} in tax. Final bill?",
            f"Sale reduces ${price} by {p}%; a ${fee} fee is then added. Total?",
            f"What do you pay for a ${price} item with {p}% off plus a ${fee} delivery fee?",
            f"${price} minus {p}% of itself, then plus ${fee}. Compute the total.",
        ]
        return qs[v], _code([f"pz = {price}", f"d = pz * {p} // 100", f"f = {fee}", "result = pz - d + f"])

    if s == 28:  # three product sums (<=8 locals: a,b,c,n1,n2,n3? write result inline without 7 extra locals)
        pa, pb, pc = 2, 3, 5
        na, nb, nc = rng.randint(4, 20), rng.randint(5, 22), rng.randint(3, 18)
        qs = [
            f"Three items cost $2, $3, and $5 each. How much do {na} of the first, {nb} of the second, and {nc} of the third cost?",
            f"{nm} buys {na} $2 items, {nb} $3 items, and {nc} $5 items. Total bill?",
            f"Compute the sum of {na}×2 dollars plus {nb}×3 dollars plus {nc}×5 dollars.",
            f"A basket has {na} apples at $2, {nb} pears at $3, and {nc} mangos at $5. Total value?",
            f"Order {na} at $2, {nb} at $3, {nc} at $5. What is the combined price?",
            f"Sum {na}*$2 + {nb}*$3 + {nc}*$5.",
        ]
        return qs[v], _code([f"na = {na}", f"nb = {nb}", f"nc = {nc}", "result = 2 * na + 3 * nb + 5 * nc"])

    if s == 29:  # average share after redistribution: (a+b)//2
        q1 = rng.randint(10, 40)
        a, b = 2 * q1 - 4, 2 * q1 + 4
        qs = [
            f"Alice has {a} marbles and Bob has {b} marbles. They pool them and share equally. How many does each get?",
            f"Tank A has {a} liters and Tank B has {b} liters. After equalizing both tanks, how many liters in each?",
            f"Two friends have {a} and {b} cards. If they split their cards equally, how many cards each?",
            f"Find the amount per person if {a} coins and {b} coins are combined and divided equally between 2 people.",
            f"{a} and {b} points are averaged between two players. What is each player's average?",
            f"Equalize {a} and {b} into two equal piles. Size of each pile?",
        ]
        return qs[v], _code([f"a = {a}", f"b = {b}", "result = (a + b) // 2"])

    if s == 30:  # work rate two days different rates: r1*d1 + r2*d2
        r1, d1 = rng.randint(5, 25), rng.randint(2, 6)
        r2, d2 = rng.randint(8, 30), rng.randint(2, 6)
        qs = [
            f"A worker makes {r1} parts per day for {d1} days, then {r2} parts per day for {d2} days. Total parts made?",
            f"Machine A produces {r1} units/hour for {d1} hours and Machine B {r2} units/hour for {d2} hours. Combined output?",
            f"{nm} types {r1} words/min for {d1} minutes and {r2} words/min for {d2} minutes. Total words typed?",
            f"First shift makes {r1} items in {d1} hours; second shift makes {r2} in {d2} hours. Total items?",
            f"Compute {r1}×{d1} plus {r2}×{d2}.",
            f"Output of {r1} per hour over {d1} hours combined with {r2} per hour over {d2} hours?",
        ]
        return qs[v], _code([f"r1 = {r1}", f"d1 = {d1}", f"r2 = {r2}", f"d2 = {d2}", "result = r1 * d1 + r2 * d2"])

    # s == 31: sequential percent off integer then double (clean integer via chosen bases)
    n = 200 * rng.randint(3, 20)
    qs = [
        f"{nm} buys {n} shares. Each share doubles in value and then half are sold. How many shares does {nm} have left?",
        f"A colony of {n} bacteria doubles, and then half are removed. How many bacteria remain?",
        f"Start with {n} items; double the amount and give away half. How many left?",
        f"If {n} is doubled and then halved, what is the result?",
        f"{nm} had {n} coins; their value doubled so coin count is unchanged? No: coin count doubles then half are spent. Remaining count?",
        f"Double {n} coins in a pot and withdraw half of the pot. Coins remaining?",
        f"A pile starts at {n} tiles, is doubled to twice its size, and half are removed. How many tiles remain?",
    ]
    return qs[v], _code([f"n = {n}", "doubled = n * 2", "result = doubled // 2"])


def make_optionb_sft_example(tok, rng: random.Random):
    """Sample from training pool ONLY (schemas 0..25, variants 0..4)."""
    for _ in range(25):
        s = rng.choice(TRAIN_SCHEMAS)
        v = rng.choice(TRAIN_VARIANTS)
        q, code = gen_pair(rng, s, v)
        cp = compile_clean_program(tok, q, code, max_seq_len=900, min_ops=1)
        if cp is not None:
            d = make_sft_dict(cp, fam="optb_sft")
            d["schema_id"] = s
            d["variant"] = v
            return d
    return None


def make_optionb_eval_items(tok, split: str, n: int = 400, seed: int = 555):
    """Deterministic benchmark items with exact gold answers.
    split in {'id_template', 'ood_phrasing', 'ood_schema'}.
    """
    rng = random.Random(seed)
    items = []
    while len(items) < n:
        if split == "ood_phrasing":
            s = rng.choice(TRAIN_SCHEMAS)
            v = HELDOUT_VARIANT
        elif split == "id_template":
            s = rng.choice(TRAIN_SCHEMAS)
            v = rng.choice(TRAIN_VARIANTS)
        elif split == "ood_schema":
            s = rng.choice(HELDOUT_SCHEMAS)
            v = rng.randrange(6)
        else:
            raise ValueError(split)
        q, code = gen_pair(rng, s, v)
        cp = compile_clean_program(tok, q, code, max_seq_len=900, min_ops=1)
        if cp is not None:
            items.append({"fam": f"optb_{split}", "prompt": cp.prompt, "gold": cp.ans, "schema_id": s, "variant": v})
    return items
