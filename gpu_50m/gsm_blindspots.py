"""Targeted clean schemas for measured GSM8K blind spots (float-ISA compatible, VM-verified).

12 relation schemas x 12-14 paraphrases each:
  0: inverse fraction ("X is n/d of total, X given -> total")
  1: inverse percent discount ("after p% off, paid $c -> original price")
  2: inverse fraction spent ("gave away n/d, left $l -> starting amount")
  3: comparison direction - "how much more do A cost than B" (positive)
  4: comparison direction - "how much less do A cost than B" (positive)
  5: hourly rate prorating for 15/30-minute session (exact integer)
  6: pads/week x 4 weeks/month x sheets/pad (implicit monthly weeks=4)
  7: decimal multiple ("k.5 times as far/many as X", exact integer via even base)
  8: two-entity noun-slot selection (bananas & apples; question noun selects slot, including unmodified noun!)
  9: sequential fraction of remainder (exact integer chain)
  10: percent markup + discount chain (exact integers)
  11: dozens + loose units conversion (d*12 + loose)
"""
from __future__ import annotations

import random

from tinyllmvm.clean_compiler_f32 import compile_f32_program, make_f32_sft_dict
from tinyllmvm.rl_tasks import RLTask

NAMES = ["Marco", "Maya", "Tom", "Nora", "Leo", "Zoe", "Sam", "Anna", "Eli", "Mia", "Noah", "Ruby", "Ben", "Sofia"]
ITEMS = ["bananas", "apples", "oranges", "mangoes", "peaches", "pears"]
PENS = [("pens", "notebooks"), ("shirts", "hats"), ("pencils", "erasers"), ("muffins", "cookies"), ("roses", "tulips")]
SP = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six"}


def _code(lines):
    body = "\n".join(f"    {ln}" for ln in lines + ["return result"])
    return f"def simple_math_problem() -> int:\n{body}\n"


def _cap(s):
    return s[0].upper() + s[1:]


def blindspot_pair(rng: random.Random, s: int, v: int = -1):
    v = v % 12 if v >= 0 else rng.randrange(12)
    nm = rng.choice(NAMES)
    s_idx = s
    if s == 0:  # x is n/d of total -> total = x*d//n exact
        num, den, w = rng.choice([(1, 2, "half"), (1, 3, "a third"), (3, 4, "three quarters"), (2, 5, "two fifths"), (1, 4, "a quarter")])
        u = rng.randint(6, 40)
        tot = den * u
        x = num * u
        qs = [
            f"{nm} read {x} pages today, which is {w} of the whole book. How many pages are in the book?",
            f"{x} students are absent, and that is {num}/{den} of the whole class. How many students are in the class?",
            f"{nm} has {x} {it if (it:=ITEMS[s_idx%6]) else ''} in a basket. If {x} is {w} of {pr if (pr:='their') else ''} total collection, how many does {nm} own altogether?" if False else f"{nm} gathered {x} shells. If {x} is {w} of the pile on the beach, how many shells are in the full pile?",
            f"{w.capitalize()} of a number equals {x}. What is the number?",
            f"A store sold {x} tickets, which is {num}/{den} of its total stock of tickets. How many tickets did it have in total?",
            f"Nine novels written last year is not here; {x} novels is {w} of the total written this year. How many novels were written this year?".replace("Nine novels written last year is not here; ", ""),
            f"{num}/{den} of {nm}'s collection is {x} items. How many items make up the entire collection?",
            f"If {x} represents {w} of the total amount, find the total amount.",
            f"{nm} spent {x} dollars, which equals {w} of the money {pr if (pr:='he or she') else ''} brought." if False else f"{nm} spent {x} dollars, which equals {w} of the money {('she' if nm in ('Maya','Nora','Zoe','Anna','Mia','Ruby','Sofia') else 'he')} brought. How many dollars did {nm} bring at first?",
            f"Given that {x} is {num}/{den} of a total quantity Q, find Q.",
            f"{x} out of a full jar is {w} of the jar's capacity. How many would fill the whole jar?",
            f"{nm} saved {x} dollars this month, which is {w} of the savings goal. What is the full savings goal in dollars?",
        ]
        return qs[v], _code([f"x = {x}", f"n = {num}", f"d = {den}", "result = x * d // n"])

    if s == 1:  # inverse percent discount
        p = rng.choice([10, 20, 25, 50])
        u = rng.randint(4, 40)
        orig = 100 * u
        c = (100 - p) * u
        qs = [
            f"After a {p}% discount, a jacket cost ${c}. What was its original price before the discount?",
            f"A store takes {p}% off the regular price, and {nm} pays ${c}. What was the regular price?",
            f"With {p}% taken off, the sale price is ${c}. Find the original marked price.",
            f"Paid ${c} after a {p}% reduction. What price was reduced?",
            f"If {p}% of an original price is discounted and you pay ${c}, what was the original price in dollars?",
            f"A coupon for {p}% off lowers a bill to ${c}. What was the bill before the coupon?",
            f"${c} is what {nm} paid after a {p}% discount. Calculate the pre-discount price.",
            f"The discounted price is ${c}, which is after subtracting {p} percent from the original. Original?",
            f"An item was marked down by {p}% to ${c}. What did it originally cost?",
            f"Find the original price given a {p}% discount results in a final price of ${c}.",
            f"{nm} got {p}% off and paid ${c}. How many dollars did the item cost originally?",
            f"A {p}% discount reduces an unknown original price P to ${c}. Solve for P.",
        ]
        return qs[v], _code([f"c = {c}", f"p = {p}", "result = c * 100 // (100 - p)"])

    if s == 2:  # inverse fraction given away -> starting amount
        num, den, w = rng.choice([(1, 2, "half"), (1, 3, "a third"), (1, 4, "a quarter"), (2, 5, "two fifths")])
        u = rng.randint(8, 45)
        orig = den * u
        left = (den - num) * u
        qs = [
            f"{nm} gave away {w} of {pr if (pr:='her') else ''} marbles and has {left} left. How many marbles did {pr} have at first?" if False else f"{nm} gave away {w} of the marbles and has {left} left. How many marbles did {nm} have at first?",
            f"After spending {w} of the money in a wallet, {left} dollars remain. How many dollars were in the wallet originally?",
            f"{nm} ate {w} of a bag of candy and {left} pieces are still in the bag. How many pieces were in the full bag?",
            f"A tank loses {num}/{den} of its water and now holds {left} liters. How many liters did it hold initially?",
            f"When {w} of a quantity is removed and {left} remains, what was the original quantity?",
            f"{left} items are left in a box after {w} of its contents were taken out. How many items were originally inside?",
            f"{nm} sold {num}/{den} of {('his' if nm not in ('Maya','Nora','Zoe','Anna','Mia','Ruby','Sofia') else 'her')} apples and has {left} apples remaining. How many did {nm} harvest originally?",
            f"Spent {w} of a budget; {left} dollars left. Original budget?",
            f"{num}/{den} of an initial sum of money was withdrawn, leaving {left} dollars. What was the initial sum?",
            f"Find the starting total if removing {w} of it leaves exactly {left}.",
            f"A bookshelf lost {w} of its books to a move and {left} books stayed on the shelf. How many books were on it at the start?",
            f"{nm} used up {w} of a pack of flour and {left} cups remain. How many cups were in the full pack?",
        ]
        return qs[v], _code([f"l = {left}", f"n = {num}", f"d = {den}", "result = l * d // (d - n)"])

    if s in (3, 4):  # comparison direction - pure arithmetic locals, exact direction
        i1, i2 = rng.choice(PENS)
        # sample until ca > cb for s==3 ("more"), cb > ca for s==4 ("less")
        for _try in range(30):
            qa, qb = rng.randint(3, 12), rng.randint(2, 10)
            pa, pb = rng.randint(4, 20), rng.randint(3, 18)
            ca, cb = qa * pa, qb * pb
            if (s == 3 and ca > cb) or (s == 4 and cb > ca):
                break
        diff = abs(ca - cb)
        if s == 3:
            qs = [
                f"{qa} {i1} cost ${pa} each and {qb} {i2} cost ${pb} each. How much more do {qa} {i1} cost than {qb} {i2}?",
                f"{nm} buys {qa} {i1} at ${pa} each and {qb} {i2} at ${pb} each. How much more does the {i1} purchase cost than the {i2} purchase?",
                f"A set of {qa} {i1} (at ${pa} apiece) costs more than {qb} {i2} (at ${pb} apiece) by how many dollars?",
                f"How much more do you pay for {qa} {i1} at ${pa} each compared to {qb} {i2} at ${pb} each?",
                f"Compute the extra cost of buying {qa} {i1} at ${pa} over buying {qb} {i2} at ${pb}.",
                f"One group of {i1} has {qa} items at ${pa} each and another group of {i2} has {qb} at ${pb} each. Difference of larger group cost minus smaller group cost?",
                f"Subtract the total price of {qb} {i2} ($${pb} each) from the total price of {qa} {i1} ($${pa} each).".replace("$$", "$"),
                f"{nm} spends money on {i1} ({qa} at ${pa}) and on {i2} ({qb} at ${pb}). By how much is the {i1} total larger?",
                f"Price gap: cost of {qa} {i1} at ${pa} minus cost of {qb} {i2} at ${pb}. What is it?",
                f"Given {i1} at ${pa} times {qa} units versus {i2} at ${pb} times {qb} units, how many more dollars go to the {i1} purchase?",
                f"{i1.capitalize()} line item ({qa} × ${pa}) versus {i2} line item ({qb} × ${pb}). Find how much more the first line item costs than the second.",
                f"Compare ${ca} (${pa}×{qa}) for {i1} with ${cb} (${pb}×{qb}) for {i2}: what is the difference in their favor?",
            ]
            qs[11] = f"Compare the total bill ${pa} × {qa} for {i1} with ${pb} × {qb} for {i2}. How much more is the {i1} bill?"
            code = [f"ca = {qa} * {pa}", f"cb = {qb} * {pb}", "result = ca - cb"]
        else:
            qs = [
                f"{qa} {i1} cost ${pa} each and {qb} {i2} cost ${pb} each. How much less do {qa} {i1} cost than {qb} {i2}?",
                f"{nm} spends ${pa} on each of {qa} {i1} and ${pb} on each of {qb} {i2}. How much less is spent on the {i1} purchase than on the {i2} purchase?",
                f"How much cheaper is buying {qa} {i1} at ${pa} each than buying {qb} {i2} at ${pb} each?",
                f"Find the amount saved by buying {qa} {i1} at ${pa} rather than {qb} {i2} at ${pb}.",
                f"Subtract the cost of {qa} {i1} (at ${pa} each) from the larger cost of {qb} {i2} (at ${pb} each).",
                f"A {i1} order totals {qa} × ${pa} and an {i2} order totals {qb} × ${pb}. What is the positive difference from {i2} down to {i1}?".replace("A ", "An "),
                f"Two totals: {i2} = {qb} × ${pb}, {i1} = {qa} × ${pa}. Compute the {i2} total minus the {i1} total.",
                f"{nm} paid for {i1} (${pa} × {qa}) instead of {i2} (${pb} × {qb}). How much less did {nm} pay compared to the {i2} choice?".replace("How much less", "How much less"),
                f"Cost of {i2} ({qb} at ${pb}) exceeds cost of {i1} ({qa} at ${pa}) by how many dollars?",
                f"What is the positive gap between the {i2} cost ({qb}×${pb}) and the {i1} cost ({qa}×${pa}), larger minus smaller?",
                f"Calculate ({qb} × {pb}) - ({qa} × {pa}) in dollars for {i2} versus {i1}.",
                f"For {i1} you spend ${pa}×{qa} and for {i2} you spend ${pb}×{qb}. How many dollars smaller is the {i1} total than the {i2} total?",
            ]
            code = [f"ca = {qa} * {pa}", f"cb = {qb} * {pb}", "result = cb - ca"]
        return qs[v], _code(code)

    if s == 5:  # hourly prorating
        m, per_hr_mult = rng.choice([(15, 4), (30, 2)])
        k = rng.randint(3, 15)
        r = per_hr_mult * k  # r * m / 60 = k (if m=15 r=4k -> 4k*15/60 = k; for larger total use hours count h)
        h = rng.randint(2, 8)
        qs = [
            f"A tutor charges ${r} per hour. How much does {nm} pay for {m} minutes of tutoring?" if h == 1 else f"A tutor charges ${r} per hour and {nm} takes {h} lessons of {m} minutes each. Total tutoring cost?",
            f"A bike rental costs ${r} per hour. Renting for {m} minutes for {h} separate trips costs how much in total?",
            f"Consulting rate is ${r} per hour. A meeting lasts {m} minutes and there are {h} such meetings in a day. Total billing for that day?",
            f"At ${r} per hour, calculate the fee for {h} sessions lasting {m} minutes apiece.",
            f"An attorney bills ${r} per hour; a client books {h} consultations of {m} minutes each. Total bill in dollars?",
            f"If parking costs ${r} per hour, how much do {h} stops of {m} minutes each cost?",
            f"{nm} pays ${r} for every hour of labor. {h} workers' jobs? No, one job takes {m} minutes repeated {h} times at that hourly wage — total wages?".replace("workers' jobs? No, one job takes", "job takes") if False else f"Labor costs ${r} per hour. What is the total cost of {h} jobs, each taking {m} minutes?",
            f"Each appointment is {m} minutes long at an hourly rate of ${r}. What is the total price for {h} appointments?",
            f"Compute the charge for {m} minutes {h} times when the hourly rate is ${r}.",
            f"Music lessons cost ${r} an hour and run for {m} minutes per lesson. {nm} attends {h} lessons. How much does {pr} pay?" if False else f"Music lessons cost ${r} an hour and run for {m} minutes per lesson. {nm} attends {h} lessons. Total amount paid?",
            f"Rate: ${r}/hour. Duration billed: {m} minutes × {h}. Find the dollar total.",
            f"{h} half-hours" if m == 30 else f"{h} quarter-hours",  # placeholder replaced below
        ]
        if m == 15:
            qs[11] = f"An activity billed at ${r} per hour is done for 15 minutes a day. Over {h} days, how much does it cost?"
        else:
            qs[11] = f"A machine runs at a cost of ${r} per hour for 30 minutes each day. Running cost over {h} days?"
        return qs[v], _code([f"r = {r}", f"m = {m}", f"h = {h}", "result = r * m // 60 * h"])

    if s == 6:  # pads/week -> month (4 weeks)
        n = rng.randint(1, 5)
        sh = rng.randint(20, 80)
        qs = [
            f"{nm} uses {n} pads of paper a week. If there are {sh} sheets of paper in a pad, how many sheets does {nm} use in a month (4 weeks)?",
            f"A student goes through {n} notebooks every week, each with {sh} pages. How many pages do {n} notebooks a week amount to over a 4-week month?".replace("pages", "pages") if False else f"{nm} uses {n} notepads per week, each containing {sh} sheets. How many sheets are used in a month of 4 weeks?",
            f"Each week {n} packs of {sh} sheets are used. Find how many sheets are consumed in {4} weeks.",
            f"If {nm} uses {n} pads of paper weekly and each pad has {sh} sheets, calculate monthly sheet usage for 4 weeks.",
            f"A printer consumes {n} paper pads per week ({sh} sheets per pad). How many sheets does it consume in 4 weeks?",
            f"{n} pads a week, {sh} sheets per pad — total sheets in four weeks?",
            f"In one week, {nm} uses {n} packs of paper with {sh} sheets per pack. Using 4 weeks per month, how many sheets per month is that?",
            f"Weekly consumption is {n} packs of {sh} sheets. Compute the 4-week total in sheets.",
            f"{nm} buys {n} pads each week to write {sh} sheets per pad. How many sheets are written in a 4-week month?",
            f"Rate of {n} pads per week and {sh} sheets per pad: what is the total number of sheets in 4 weeks?",
            f"Every week {n} notebooks with {sh} pages each get filled. Over a 4-week month, how many pages is that?",
            f"{n} packs of {sh}-sheet paper are used weekly. How many sheets are used monthly (4 weeks)?",
        ]
        return qs[v], _code([f"n = {n}", f"sh = {sh}", "w = 4", "result = n * w * sh"])

    if s == 7:  # decimal multiple (x.5 times)
        mult_s, mult_f = rng.choice([("1.5", "1.5"), ("2.5", "2.5"), ("3.5", "3.5")])
        a = 2 * rng.randint(6, 35)
        if mult_s == "1.5":
            # b = a + 0.5*a
            extra = a // 2
            b_expr = f"{a} + {extra}"
        else:
            # for 2.5/3.5: b = m*a exact since a even -> compute via int(2.5*a)
            b_expr = f"{int(float(mult_s) * a)}"
        qs = [
            f"Runner A ran {a} miles. Runner B ran {mult_s} times as far as Runner A. How many miles did Runner B run?",
            f"{nm} collected {a} shells, and her friend collected {mult_s} times as many shells. How many shells did the friend collect?",
            f"Box B holds {mult_s} times as many marbles as Box A, and Box A holds {a} marbles. How many marbles are in Box B?",
            f"A tower is {mult_s} times as tall as a {a}-meter pole. How tall is the tower in meters?",
            f"Last month a shop sold {a} bikes. This month it sold {mult_s} times as many. How many bikes were sold this month?",
            f"Find {mult_s} times {a}.",
            f"Multiply {a} by {mult_s} to find the scaled quantity.",
            f"If one stack has {a} books and another has {mult_s} times that many, how many books are in the taller stack?",
            f"{nm} earned ${a} on Monday and ${mult_s} times that amount on Tuesday. How many dollars did {nm} earn on Tuesday?".replace(f"${mult_s}", mult_s),
            f"A recipe uses {a} grams of flour for one loaf and {mult_s} times that for a larger loaf. How many grams of flour for the large loaf?",
            f"B's distance is {mult_s} times A's distance of {a} km. Distance run by B in km?",
            f"Compute {mult_s} multiplied by {a}.",
        ]
        return qs[v], _code([f"a = {a}", "result = int(a * " + mult_s + ")"])

    if s == 8:  # two-entity noun-slot selection (apples asked unchanged vs bananas changed)
        b1 = rng.randint(40, 160)
        a1 = rng.randint(20, 90)
        g = rng.randint(5, 35)
        apple_qs = [
            f"{nm} has {b1} bananas and {a1} apples. {nm} gives away {g} bananas. How many apples does {nm} have now?",
            f"In a basket there are {b1} bananas and {a1} apples. If {g} bananas are eaten, how many apples are left?",
            f"A bowl holds {b1} bananas and {a1} apples. Removing {g} bananas from the bowl changes the apple count to how many?",
            f"There are {b1} bananas and {a1} apples on a counter. {nm} takes {g} bananas for lunch. How many apples are on the counter?",
            f"Initially a store stocks {b1} bananas and {a1} apples. After selling {g} bananas, how many apples does the store stock?",
            f"{nm} owns {b1} bananas alongside {a1} apples, and loses {g} bananas on a trip. How many apples does {nm} still own?",
        ]
        banana_qs = [
            f"{nm} buys {b1} bananas and {a1} apples. Then {nm} donates {g} bananas. What is the current number of bananas?",
            f"A bowl holds {b1} bananas and {a1} apples. Removing {g} bananas from the bowl changes the banana count to how many?",
            f"Given {b1} bananas and {a1} apples, subtracting {g} bananas leaves what number of bananas?",
            f"{nm} gathered {b1} bananas and picked {a1} apples, then gave {g} of the bananas away. How many bananas did {nm} keep?",
            f"Inventory before: bananas {b1}, apples {a1}. Inventory change: -{g} bananas. New banana inventory?",
            f"If there are {b1} bananas and {a1} apples, and {g} bananas are removed, how many bananas remain?",
        ]
        if v < 6:
            return apple_qs[v], _code([f"b = {b1}", f"a = {a1}", f"g = {g}", "result = a"])
        else:
            return banana_qs[v - 6], _code([f"b = {b1}", f"a = {a1}", f"g = {g}", "result = b - g"])

    if s == 9:  # sequential fraction remainder
        d1 = rng.choice([2, 3, 4, 5])
        n1 = rng.randint(1, d1 - 1)
        d2 = rng.choice([2, 3, 4])
        n2 = rng.randint(1, d2 - 1)
        t = d1 * d2 * rng.randint(3, 12)
        u1 = t * n1 // d1
        r1 = t - u1
        # make r1 divisible by d2 exactly: choose t multiple of d1*d2 ensures t - t*n1/d1 = (d1-n1)*d2*k -> divisible by d2!
        w1 = f"{n1}/{d1}"
        w2 = f"{n2}/{d2}"
        qs = [
            f"{nm} starts with {t} beads, gives away {w1} of them, and then uses {w2} of the remaining beads. How many beads are left?",
            f"A box has {t} items. {n1}/{d1} of the items are removed first, and then {w2} of what is left are sold. Final count?",
            f"Of {t} apples, {nm} eats {w1} and later eats {w2} of the rest. How many apples remain?",
            f"First remove {w1} of {t} {ITEMS[1]}, then take {w2} of the remainder. How many {ITEMS[1]} remain?",
            f"Starting with {t} coins, lose {w1} of them, then spend {w2} of the remaining coins. Coins left?",
            f"A tank contains {t} liters; {w1} of it is drained, and {w2} of the remaining water is used. Liters remaining?",
            f"{t} points minus {w1} of {t}, then minus {w2} of the new total — what is the result?",
            f"Step 1: reduce {t} by {w1}. Step 2: reduce that result by {w2}. Final value?",
            f"{nm} had {t} stickers, traded away {w1} of them, and gave {w2} of the leftovers to a sibling. Stickers now?",
            f"Two successive reductions: {t} reduced by fraction {w1}, then the answer reduced by fraction {w2}. Compute final number.",
            f"From {t} units, take {w1} away and afterwards take {w2} of what remains. Units left?",
            f"{nm} keeps what is left after giving {w1} of {t} away and then removing {w2} of the remainder. How many does {nm} keep?",
        ]
        return qs[v], _code([f"t = {t}", f"u1 = t * {n1} // {d1}", f"r1 = t - u1", f"u2 = r1 * {n2} // {d2}", "result = r1 - u2"])

    if s == 10:  # percent markup then discount (exact integers)
        p1 = rng.choice([10, 20, 25, 50])
        p2 = rng.choice([10, 20, 25, 50])
        price = 100 * rng.randint(5, 60)
        qs = [
            f"A ${price} item is marked up by {p1}% and then discounted by {p2}% on the new price. Final price?",
            f"An investment of ${price} gains {p1}% in value and then drops by {p2}% of the higher value. What is it worth now?",
            f"Start with ${price}, increase it by {p1}%, then decrease that amount by {p2}%. Final value?",
            f"Price rises {p1}% from ${price} and later falls {p2}% from the risen price. Final price?",
            f"A population of {price} grows by {p1}% and then shrinks by {p2}%. New population?",
            f"{nm} has ${price}, earns {p1}% interest on it, and then spends {p2}% of the new total. How much money remains?",
            f"Compute ${price} plus {p1}% of itself, minus {p2}% of that new sum.",
            f"Apply a {p1}% increase to {price}, and then apply a {p2}% decrease to the result.",
            f"An original price of ${price} gets a {p1}% surcharge followed by a {p2}% discount on the surcharged price. Pay how much?",
            f"First increase {price} by {p1} percent, then decrease by {p2} percent of the increased amount. Result?",
            f"Two percentage changes in sequence on ${price}: +{p1}% then -{p2}%. Final dollar amount?",
            f"By the end of two weeks a stock starting at ${price} went up {p1}% in week 1 and down {p2}% in week 2. Ending price?",
        ]
        return qs[v], _code([f"pz = {price}", f"up = pz + pz * {p1} // 100", f"result = up - up * {p2} // 100"])

    # s == 11: dozens + loose units
    d = rng.randint(2, 15)
    loose = rng.randint(1, 11)
    per = rng.randint(2, 9)  # price per egg? use per-item total value question or count -> ask total count
    qs = [
        f"A farmer packs {d} dozen eggs into cartons and also has {loose} loose eggs. How many individual eggs does {nm} have in total?".replace("A farmer packs", f"{nm} packs"),
        f"{nm} buys {d} dozen oranges plus {loose} single oranges. How many oranges is that altogether?",
        f"Convert {d} dozen items plus {loose} extra items into a total item count.",
        f"A bakery makes {d} dozen muffins and {loose} more muffins. Total muffins baked?",
        f"How many individual pieces are in {d} dozen pieces combined with {loose} loose pieces?",
        f"{nm} collects {d} dozen seashells and finds {loose} more on the sand. How many shells total?",
        f"Count {d} dozen plus {loose} (12 items per dozen).",
        f"An egg order contains {d} full dozens and {loose} additional eggs. Total eggs?",
        f"If a dozen means 12 items, what is {d} dozen plus {loose}?",
        f"Add {loose} loose eggs to {d} cartons of one dozen eggs each. How many eggs in all?",
        f"{d} twelve-packs and {loose} extras — how many items total?",
        f"A shop has {d} dozen pencils and {loose} open single pencils. Total pencil count?",
    ]
    return qs[v], _code([f"d = {d}", f"loose = {loose}", "result = d * 12 + loose"])


def make_blindspot_sft_example(tok, rng: random.Random):
    for _ in range(30):
        s = rng.randrange(12)
        v = rng.randrange(12)
        q, code = blindspot_pair(rng, s, v)
        min_ops = 0 if (s == 8 and v < 6) else 1
        cp = compile_f32_program(tok, q, code, max_seq_len=900, min_ops=min_ops)
        if cp is not None:
            d = make_f32_sft_dict(cp, fam="blindspot_sft")
            d["schema_id"] = s
            return d
    return None


def make_blindspot_rl_task(tok, rng: random.Random) -> RLTask:
    for _ in range(30):
        s = rng.randrange(12)
        q, code = blindspot_pair(rng, s)
        cp = compile_f32_program(tok, q, code, max_seq_len=900, min_ops=1)
        if cp is not None and isinstance(cp.ans, int):
            return RLTask(fam="bs_rl", prompt=cp.prompt, gold=int(cp.ans), target_seq=[int(cp.ans)], soft_max_prints=4)
    raise RuntimeError("could not build blindspot RL task")
