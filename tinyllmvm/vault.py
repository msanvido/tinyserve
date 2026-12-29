"""Long-context retrieval-into-code task generator for the 1k-context (10.5M) model.

Buries `The vault combination is X.` among ~150..800 tokens of numeric distractor sentences and
asks `Q: What is the vault combination plus b? A:`. Prompts longer than 256 tokens physically
overflow a `max_seq_len=256` model, whereas the 1024-context model copies `X` into a tiny
`<exec>` program computing `X + b`.
"""
from __future__ import annotations

import random

from .algos import _AlgoBuilder, _push_const
from .isa import ACTION_ID as A

VAULT_SENTENCES = [
    "the locker number is {n}", "a notebook has {n} pages", "the bus carries {n} people",
    "maya counted {n} shells", "the box weighs {n} kilos", "sam sold {n} apples",
    "the library is open until {n} today", "a class has {n} desks", "the ladder is {n} steps tall",
    "there are {n} chairs in the room", "the shelf holds {n} books", "leo bought {n} pencils",
    "the train leaves in {n} minutes", "the garden has {n} flowers", "nora packed {n} shirts",
    "the jar contains {n} beans", "the ticket costs {n} coins", "the wall is {n} meters long",
    "the drawer holds {n} pens", "a tray carries {n} cups",
]

_VAULT_BANK: dict[int, list[str]] = {}


def _vault_bank(tok) -> list[str]:
    key = id(tok)
    if key not in _VAULT_BANK:
        _VAULT_BANK[key] = [
            t.format(n=n) + "."
            for t in VAULT_SENTENCES
            for n in (3, 17, 42, 88, 135, 260, 471, 809)
        ]
    return _VAULT_BANK[key]


def make_vault_task(tok, rng: random.Random, pos_range: tuple[int, int] = (40, 760)) -> dict:
    """Build one long-context vault retrieval example in the standard train.py dict format."""
    bank = _vault_bank(tok)
    x = rng.randint(10, 99)
    b_val = rng.randint(3, 49)
    target = x + b_val
    goal = rng.randint(*pos_range)
    before_s: list[str] = []
    approx = 0
    while approx < goal:
        s = rng.choice(bank)
        before_s.append(s)
        approx += len(s) // 2 + 3
    after_s: list[str] = []
    after_chars = 0
    after_goal = rng.randint(80, 220)
    while after_chars < after_goal:
        s = rng.choice(bank)
        after_s.append(s)
        after_chars += len(s)

    marker_body = "".join(before_s) + f" The vault combination is {x}. " + " ".join(after_s)
    prompt = marker_body.strip() + f" Q: What is the vault combination plus {b_val}? A:"
    code = _push_const(x) + _push_const(b_val) + [A["<i32.add>"], A["<print>"]]
    bb = _AlgoBuilder(tok)
    bb.prompt(prompt).emit_text(" Compute ").emit([A["<exec>"]] + code).obs(f"={target};").emit([A["<end>"]]).emit_text(f" The answer is {target}.")
    ids, mask = bb.finish()

    prompt_ids = tok.encode(prompt)
    char_idx = prompt.index("The vault combination is ") + len("The vault combination is ")
    acc, marker_tok_pos = 0, 0
    for i, tid in enumerate(prompt_ids):
        n_ch = len(tok.decode([tid]))
        if acc + n_ch > char_idx:
            marker_tok_pos = i
            break
        acc += n_ch

    return dict(
        fam="vault", prompt=prompt, target=[target], faults=[], tools=None,
        expect_text=f"The answer is {target}.", expect_obs=[f"={target};"],
        prompt_ids=prompt_ids, ids=ids, loss_mask=mask, marker_pos=marker_tok_pos,
    )
