"""Verifiable RL task environments for tinyllmvm (MIT 6.006 curriculum + RAM/bitwise + oracle loops).

For GRPO/PPO training, the policy sees ONLY `task.prompt` (and optional `task.tools` via `<call>`).
No reference bytecode is needed at training time: reward is computed purely from executed VM outputs,
RAM contents and fault lists via `score_rollout(task, out, ram=..., ...)`.

`task.ref_blocks` is a compact reference `<exec>...<end>` trace list included so offline tests can:
  (a) prove every task is executable by `Interpreter` under `valid_ids()` masking,
  (b) confirm Python oracle gold labels match real VM execution,
  (c) confirm the verifier gives full reward on correct traces and <0.5 on wrong/fake-RAM traces.
They are also usable for optional SFT warm-start on hard families if initial pass@K is near zero.

New families (level 0/1/2 control N / capacity / string size):
  - kadane       max subarray sum (MIT 6.006 L1 / greedy)                 [locals + <if> max]
  - house_robber max sum of non-adjacent values (L1 / DP)                 [locals DP]
  - sort4        4-element sorting network (L3)                          [compare-swap <if> on locals]
  - equilibrium  left-sum == right-sum index or -1 (array classic)        [RAM sums + <if>]
  - rampart      Dutch-national-flag two-zone RAM partition (#9)          [dynamic RAM store + RAM check]
  - argmax       index of maximum value in RAM (linear scan)              [RAM load + branch update]
  - hashprobe    linear-probing hash table in RAM (L4 Hashing)            [key % M addressing, expect_ram]
  - hamming      bitwise mask algebra & Hamming distance                  [<i32.and/or/xor/popcnt>]
  - mask_query   count RAM values matching bitmask filter                 [RAM + bitwise + filter]
  - bfs_bitmask  multi-block BFS closure via bitmasks (L9 Graph BFS)      [<i32.or/and/popcnt>, locals across <end>]
  - coinchange   min-coins unbounded DP table in RAM (L18 DP)             [multi-block RAM DP, expect_ram]
  - knapsack01   0/1 knapsack 1D RAM DP (L18 DP)                          [descending cap unroll, expect_ram]
  - editdist     Levenshtein distance on strings over '1234' (L16 DP)     [ping-pong RAM rows across <end>]
  - probe_search hidden-number search via <call>probe (interactive)
  - blackbox     discover f(x) = (a*x + b) % m via <call>f queries (interactive)

Plus adapters wrapping existing repo `algos`, `ramtasks`, `wordmath` generators and unified
factory `make_rl_task(tok, rng, fam=..., level=..., pool=...)`.

Reward invariants:
  - Partial reward lies in [0, 0.45]; full-correct reward lies in [0.72, 1.0].
  - Tasks with `expect_ram` require matching RAM slice for correctness (cannot fake answer without RAM).
  - Scoring NEVER parses numbers from model prose.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import importlib.util
import random

from .algos import _push_const, make_algo_task
from .isa import ACTION_ID as A, Interpreter, make_probe_oracle
from .ramtasks import make_ram_task

EX, END, IF, ELSE = A["<exec>"], A["<end>"], A["<if>"], A["<else>"]
PRINT, OBS, CALL = A["<print>"], A["<observe>"], A["<call>"]
ADD, SUB, MUL, DIV, REM = A["<i32.add>"], A["<i32.sub>"], A["<i32.mul>"], A["<i32.div>"], A["<i32.rem>"]
LT, EQZ, NEG = A["<i32.lt>"], A["<i32.eqz>"], A["<i32.neg>"]
AND, OR, XOR, POPCNT = A["<i32.and>"], A["<i32.or>"], A["<i32.xor>"], A["<i32.popcnt>"]
LOAD, STORE = A["<load>"], A["<store>"]
DUP, DROP, SWAP = A["<dup>"], A["<drop>"], A["<swap>"]


# ------------------------------------------------------------------ bytecode micro-helpers (all stack-exact)

def P(v: int) -> list[int]:
    """Push integer v (negatives emitted as positive digits + <i32.neg>)."""
    return _push_const(int(v))


def LG(k: int) -> list[int]:
    return [A["<local.get>"], 48 + int(k)]


def LS(k: int) -> list[int]:
    return [A["<local.set>"], 48 + int(k)]


def LD(addr: int) -> list[int]:
    return P(addr) + [LOAD]


def ST(addr: int, val: int) -> list[int]:
    return P(addr) + P(val) + [STORE]


def call_op(name: str, tok) -> list[int]:
    return [CALL] + list(tok.encode(name))


def if_then(cond: list[int], body: list[int]) -> list[int]:
    return cond + [IF] + body + [END]


def max_from_local(dst: int, cand: int) -> list[int]:
    """If local[cand] > local[dst]: local[dst] = local[cand]. Net stack effect 0."""
    return if_then(LG(dst) + LG(cand) + [LT], LG(cand) + LS(dst))


@dataclass
class RLTask:
    fam: str
    prompt: str
    gold: int | None                        # None means expected NO <print> outputs (e.g. fault-only task)
    expected_prints: list[int] | None = None  # if set (non-empty), last len(p) prints must equal p
    target_seq: list[int] = field(default_factory=list)
    expect_ram: object = None  # (base, vals) or list of (base, vals) slices
    expect_faults: list[str] | None = field(default_factory=lambda: [])
    tools: dict | None = None
    allow_extra_faults: bool = False
    level: int = 1
    free_calls: int = 0
    soft_max_prints: int = 4
    ref_blocks: list[list[int]] = field(default_factory=list)
    _pending_script: object = None


def score_rollout(task: RLTask, out: list[int], *, ram: list[int] | None = None,
                  faults: list[str] | None = None, finished: bool = True,
                  calls: int = 0) -> dict:
    """Score one rollout from executed VM state only. Returns {'reward': float, 'correct': bool}."""
    out = [int(x) for x in (out or [])]
    fl = [str(f) for f in (faults or [])]
    exp_fl = task.expect_faults or []
    faults_ok = task.allow_extra_faults or (fl == exp_fl)

    if task.gold is None:
        out_ok = (len(out) == 0)
    else:
        out_ok = bool(out) and out[-1] == task.gold
    if task.expected_prints:
        p = task.expected_prints
        out_ok = out_ok and len(out) >= len(p) and out[-len(p):] == p

    slices = []
    if task.expect_ram is not None:
        if isinstance(task.expect_ram, list):
            slices = list(task.expect_ram)
        else:
            slices = [task.expect_ram]
    ram_frac = 1.0
    ram_ok = True
    if slices:
        if ram is None:
            ram_ok = False
            ram_frac = 0.0
        else:
            tot_cells = sum(len(v) for _, v in slices)
            matched_cells = 0
            ram_ok = True
            for base, vals in slices:
                got = list(ram[base:base + len(vals)])
                if len(got) != len(vals):
                    ram_ok = False
                m_cnt = sum(1 for a, b in zip(got, vals) if a == b)
                matched_cells += m_cnt
                if m_cnt != len(vals):
                    ram_ok = False
            ram_frac = matched_cells / max(1, tot_cells)

    correct = bool(out_ok and ram_ok and faults_ok)

    if task.target_seq:
        m_len = min(len(out), len(task.target_seq))
        matches = sum(1 for j in range(m_len) if out[j] == task.target_seq[j])
        step_frac = matches / max(1, len(task.target_seq))
    else:
        step_frac = 1.0 if out_ok else 0.0
    # Partial credit only from real signals (no flat free floor on wrong non-RAM answers):
    #   up to 0.30 from matching expected step outputs, up to 0.10 from RAM cells (RAM tasks only),
    #   plus 0.04 clean-format credit (finished cleanly with >=1 print and expected faults).
    clean_fmt = 1.0 if (finished and out and faults_ok) else 0.0
    partial = step_frac * (0.30 if task.target_seq else 0.0) + (ram_frac * 0.10 if slices else 0.0) + 0.04 * clean_fmt
    partial = max(0.0, min(0.40, partial))

    extra_prints = max(0, len(out) - task.soft_max_prints)
    if not finished:
        partial *= 0.5
    partial = max(0.0, partial - 0.01 * extra_prints)
    if partial < 0.005:
        partial = 0.0

    if correct:
        reward = 1.0 if finished else 0.8
        if calls > task.free_calls:
            reward -= min(0.18, 0.012 * (calls - task.free_calls))
        reward -= min(0.06, 0.01 * extra_prints)
        reward = max(0.72, min(1.0, reward))
    else:
        reward = partial

    return {"reward": float(reward), "correct": bool(correct)}


def _pack(*bodies: list[int]) -> list[list[int]]:
    return [[EX] + list(b) + [END] for b in bodies]


# ================================================================== New curriculum / RAM / bitwise families

def make_kadane_task(rng: random.Random, level: int = 1) -> RLTask:
    n = [6, 9, 13][level]
    vals = [rng.randint(-25, 45) for _ in range(n)]
    prompt = rng.choice([
        f"kadane: {' '.join(map(str, vals))} =>",
        f"max subarray sum [{', '.join(map(str, vals))}] =>",
        f"maximum contiguous subarray sum: {' '.join(map(str, vals))}",
    ])
    best = cur = vals[0]
    for v in vals[1:]:
        cur = max(v, cur + v)
        best = max(best, cur)

    # locals: 0=best, 1=cur, 2=cand; split into multi-block chunks so each <exec> stays compact
    first_chunk = P(vals[0]) + LS(0) + P(vals[0]) + LS(1)
    blocks = [[EX] + first_chunk + LG(0) + [OBS, END]]
    items_code = []
    for v in vals[1:]:
        c = P(v) + LG(1) + [ADD] + LS(2) + P(v) + LS(1) + max_from_local(1, 2) + max_from_local(0, 1)
        items_code.append(c)
    for i in range(0, len(items_code), 4):
        chunk = sum(items_code[i:i + 4], [])
        last = (i + 4 >= len(items_code))
        tail = (LG(0) + [PRINT]) if last else (LG(1) + [OBS])
        blocks.append([EX] + chunk + tail + [END])
    return RLTask(fam="kadane", prompt=prompt, gold=best, target_seq=[best], level=level,
                  ref_blocks=blocks)


def make_house_robber_task(rng: random.Random, level: int = 1) -> RLTask:
    n = [5, 8, 12][level]
    vals = [rng.randint(1, 45) for _ in range(n)]
    prompt = rng.choice([
        f"houses: {' '.join(map(str, vals))} =>",
        f"max non-adjacent sum: {' '.join(map(str, vals))} =>",
        f"house robber loot {' '.join(map(str, vals))} =>",
    ])
    prev2, prev1 = 0, vals[0]
    for v in vals[1:]:
        prev2, prev1 = prev1, max(prev1, prev2 + v)

    # locals: 0=prev2, 1=prev1, 2=tmp
    code = P(0) + LS(0) + P(vals[0]) + LS(1)
    for v in vals[1:]:
        code += LG(0) + P(v) + [ADD] + LS(2) + LG(1) + LS(0) + max_from_local(1, 2)
    code += LG(1) + [PRINT]
    return RLTask(fam="house_robber", prompt=prompt, gold=prev1, target_seq=[prev1],
                  level=level, ref_blocks=_pack(code))


def make_sort4_task(rng: random.Random, level: int = 1) -> RLTask:
    spread = [20, 99, 999][level]
    vals = [rng.randint(-spread, spread) for _ in range(4)]
    prompt = rng.choice([
        f"sort4: {' '.join(map(str, vals))} =>",
        f"sort these 4 numbers ascending: {', '.join(map(str, vals))} =>",
        f"arrange low to high: {' '.join(map(str, vals))}",
    ])
    gold = sorted(vals)
    code = []
    for i, v in enumerate(vals):
        code += P(v) + LS(i)
    for a, b in [(0, 1), (2, 3), (0, 2), (1, 3), (1, 2)]:
        cond = LG(b) + LG(a) + [LT]
        body = LG(a) + LS(7) + LG(b) + LS(a) + LG(7) + LS(b)
        code += if_then(cond, body)
    pr = []
    for i in range(4):
        pr += LG(i) + [PRINT]
    return RLTask(fam="sort4", prompt=prompt, gold=gold[-1], expected_prints=gold,
                  target_seq=gold, soft_max_prints=4, level=level,
                  ref_blocks=_pack(code + pr))


def make_equilibrium_task(rng: random.Random, level: int = 1) -> RLTask:
    n = [7, 10, 14][level]
    vals = [rng.randint(-15, 20) for _ in range(n)]
    if rng.random() < 0.7:
        i0 = rng.randrange(1, n - 1)
        vals[-1] += sum(vals[:i0]) - sum(vals[i0 + 1:])
    prompt = rng.choice([
        f"equilibrium index: {' '.join(map(str, vals))} =>",
        f"index where left sum == right sum ({' '.join(map(str, vals))}): ",
        f"eqindex: {' '.join(map(str, vals))} =>",
    ])
    tot = sum(vals)
    left = 0
    gold = -1
    for i, v in enumerate(vals):
        if left == tot - left - v and gold == -1:
            gold = i
        left += v

    # locals persist across <end>: 0=total, 1=left, 2=ans, 3=found, 4=right
    init = P(tot) + LS(0) + P(0) + LS(1) + P(-1) + LS(2) + P(0) + LS(3)
    blocks = [[EX] + init + [END]]
    for i0 in range(0, n, 5):
        body = []
        for i in range(i0, min(n, i0 + 5)):
            body += LG(0) + LG(1) + [SUB] + P(vals[i]) + [SUB] + LS(4)
            body += if_then(LG(3) + [EQZ], if_then(LG(1) + LG(4) + [SUB, EQZ], P(i) + LS(2) + P(1) + LS(3)))
            body += LG(1) + P(vals[i]) + [ADD] + LS(1)
        last = (i0 + 5 >= n)
        tail = (LG(2) + [PRINT]) if last else (LG(1) + [OBS])
        blocks.append([EX] + body + tail + [END])
    return RLTask(fam="equilibrium", prompt=prompt, gold=gold, target_seq=[gold],
                  level=level, ref_blocks=blocks)


def make_rampart_task(rng: random.Random, level: int = 1) -> RLTask:
    n = [8, 11, 15][level]
    vals = [v for v in (rng.choice([x for x in range(-35, 36) if x != 0]) for _ in range(n))]
    prompt = rng.choice([
        f"rampart: {' '.join(map(str, vals))} =>",
        f"partition negatives to ram 64+ and nonnegatives to ram 128+: {' '.join(map(str, vals))} =>",
        f"ram partition {n} vals {' '.join(map(str, vals))} =>",
    ])
    negs = [v for v in vals if v < 0]
    poss = [v for v in vals if v >= 0]

    # locals: 0=neg write addr (starts 64), 1=pos write addr (starts 128), 2=val; output print = local0 - 64
    blocks = [[EX] + P(64) + LS(0) + P(128) + LS(1) + [END]]
    for i0 in range(0, n, 4):
        body = []
        for v in vals[i0:i0 + 4]:
            body += P(v) + LS(2)
            cond = LG(2) + P(0) + [LT]
            nb = LG(0) + LG(2) + [STORE] + LG(0) + P(1) + [ADD] + LS(0)
            pb = LG(1) + LG(2) + [STORE] + LG(1) + P(1) + [ADD] + LS(1)
            body += cond + [IF] + nb + [ELSE] + pb + [END]
        last = (i0 + 4 >= n)
        tail = (LG(0) + P(64) + [SUB, PRINT]) if last else (LG(0) + [OBS])
        blocks.append([EX] + body + tail + [END])
    return RLTask(fam="rampart", prompt=prompt, gold=len(negs), target_seq=[len(negs)],
                  expect_ram=[(64, negs), (128, poss)], level=level, ref_blocks=blocks)


def make_argmax_task(rng: random.Random, level: int = 1) -> RLTask:
    n = [8, 12, 18][level]
    vals = rng.sample(range(-60, 160), n)
    prompt = rng.choice([
        f"argmax: {' '.join(map(str, vals))} =>",
        f"index of largest (0-based) {' '.join(map(str, vals))} =>",
        f"which position holds the maximum? {' '.join(map(str, vals))}",
    ])
    gold = max(range(n), key=lambda i: vals[i])

    # locals: 0=best_val, 1=best_idx (persist across <end>)
    blocks = [[EX] + P(vals[0]) + LS(0) + P(0) + LS(1) + [END]]
    for i0 in range(1, n, 6):
        body = []
        for i in range(i0, min(n, i0 + 6)):
            body += if_then(LG(0) + P(vals[i]) + [LT], P(vals[i]) + LS(0) + P(i) + LS(1))
        last = (i0 + 6 >= n)
        tail = (LG(1) + [PRINT]) if last else (LG(1) + [OBS])
        blocks.append([EX] + body + tail + [END])
    return RLTask(fam="argmax", prompt=prompt, gold=gold, target_seq=[gold],
                  level=level, ref_blocks=blocks)


def make_hashprobe_task(rng: random.Random, level: int = 1) -> RLTask:
    m = [8, 11, 13][level]
    n = [4, 6, 8][level]
    keys = rng.sample(range(10, 250), n)
    prompt = rng.choice([
        f"hashprobe m={m}: {' '.join(map(str, keys))} =>",
        f"linear probing hash slots 0..{m-1}, insertion probe steps total: {' '.join(map(str, keys))} =>",
        f"hash {m} slots keys {' '.join(map(str, keys))} =>",
    ])
    # Oracle: each insertion checks slots until first empty slot (slot == 0); count slot checks.
    tab = [0] * m
    total_checks = 0
    for k in keys:
        s = k % m
        while True:
            total_checks += 1
            if tab[s] == 0:
                tab[s] = k
                break
            s = (s + 1) % m

    # local4 = total_checks (starts at 0); one clean <exec> block per key insertion
    tab_sim = [0] * m
    blocks = []
    for ki, k in enumerate(keys):
        body = []
        slot = k % m
        while True:
            body += LG(4) + P(1) + [ADD] + LS(4)  # one slot check counted
            if tab_sim[slot] == 0:
                body += ST(slot, k)
                tab_sim[slot] = k
                break
            slot = (slot + 1) % m
        last = (ki == len(keys) - 1)
        tail = (LG(4) + [PRINT]) if last else (LG(4) + [OBS])
        blocks.append([EX] + body + tail + [END])
    return RLTask(fam="hashprobe", prompt=prompt, gold=total_checks, target_seq=[total_checks],
                  expect_ram=(0, tab), soft_max_prints=4, level=level,
                  ref_blocks=blocks)


def make_hamming_task(rng: random.Random, level: int = 1) -> RLTask:
    hi = [255, 4095, 65535][level]
    a, b, c = rng.randint(1, hi), rng.randint(1, hi), rng.randint(1, hi)
    mode = rng.randrange(3)
    if mode == 0:
        gold = bin(a ^ b).count("1")
        prompt = f"hamming: {a} {b} =>"
        code = P(a) + P(b) + [XOR, POPCNT, PRINT]
    elif mode == 1:
        gold = bin((a & b) | c).count("1") - bin(a & b).count("1")
        prompt = f"bitdiff popcnt((a&b)|c) - popcnt(a&b): {a} {b} {c} =>"
        code = (P(a) + P(b) + [AND, DUP] + LS(2) + P(c) + [OR, POPCNT] + LS(0)
                + LG(2) + [POPCNT] + LS(1) + LG(0) + LG(1) + [SUB, PRINT])
    else:
        gold = bin(b ^ (a & b)).count("1")
        prompt = f"bits in {b} not in {a} (count) =>"
        code = P(b) + P(a) + P(b) + [AND, XOR, POPCNT, PRINT]
    return RLTask(fam="hamming", prompt=prompt, gold=gold, target_seq=[gold],
                  level=level, ref_blocks=_pack(code))


def make_mask_query_task(rng: random.Random, level: int = 1) -> RLTask:
    n = [8, 12, 16][level]
    mask = rng.choice([3, 5, 6, 7, 12, 15])
    target = rng.randint(0, mask)
    vals = [rng.randint(0, 63) for _ in range(n)]
    prompt = f"maskcount (val & {mask}) == {target}: {' '.join(map(str, vals))} =>"
    gold = sum(1 for v in vals if (v & mask) == target)

    blocks = [[EX] + P(0) + LS(0) + [END]]
    for i0 in range(0, n, 5):
        body = []
        for i in range(i0, min(n, i0 + 5)):
            cond = P(vals[i]) + P(mask) + [AND] + P(target) + [SUB, EQZ]
            body += if_then(cond, LG(0) + P(1) + [ADD] + LS(0))
        last = (i0 + 5 >= n)
        tail = (LG(0) + [PRINT]) if last else (LG(0) + [OBS])
        blocks.append([EX] + body + tail + [END])
    return RLTask(fam="mask_query", prompt=prompt, gold=gold, target_seq=[gold],
                  level=level, ref_blocks=blocks)


def make_bfs_bitmask_task(rng: random.Random, level: int = 1) -> RLTask:
    n = [4, 5, 7][level]
    p_edge = [0.38, 0.32, 0.26][level]
    masks = []
    for i in range(n):
        m = 0
        for j in range(n):
            if j != i and rng.random() < p_edge:
                m |= (1 << j)
        masks.append(m)
    start = rng.randrange(n)

    vis = 1 << start
    n_rounds = 0
    for _ in range(n):
        nxt = vis
        for i in range(n):
            if vis & (1 << i):
                nxt |= masks[i]
        n_rounds += 1
        if nxt == vis:
            break
        vis = nxt
    gold = bin(vis).count("1")

    prompt = (f"bfs_bitmask n={n} start={start} adj_masks={' '.join(map(str, masks))} "
              f"(bit j of mask i = edge i->j; print reachable node count) =>")

    # local0 = frontier/visited closure (persists in VM locals across <end>)
    setup = []
    for i in range(n):
        setup += ST(i, masks[i])
    setup += P(1 << start) + LS(0)
    blocks = [[EX] + setup + LG(0) + [OBS, END]]
    for r in range(max(1, n_rounds)):
        code = LG(0) + LS(1)
        for i in range(n):
            cond = LG(0) + P(1 << i) + [AND]
            body = LG(1) + LD(i) + [OR] + LS(1)
            code += if_then(cond, body)
        code += LG(1) + LS(0)
        code += (LG(0) + [POPCNT, PRINT]) if r == max(1, n_rounds) - 1 else (LG(0) + [OBS])
        blocks.append([EX] + code + [END])

    return RLTask(fam="bfs_bitmask", prompt=prompt, gold=gold, target_seq=[gold],
                  level=level, ref_blocks=blocks)


def make_coinchange_task(rng: random.Random, level: int = 1) -> RLTask:
    cap = [8, 10, 12][level]
    pool = [3, 4, 5, 7, 9]
    coins = sorted(rng.sample(pool, 2) + [1])
    coins_str = " ".join(map(str, coins))
    prompt = rng.choice([
        f"coinchange: cap={cap} coins={coins_str} (keep dp[0..{cap}] in ram[0..{cap}], print dp[{cap}]) =>",
        f"min coins to make {cap} from [{coins_str}]: store dp table in ram 0..{cap} then print last =>",
        f"min coins cap={cap} coins={coins_str} ram dp table ram[0..{cap}] =>",
    ])
    dp = [0] * (cap + 1)
    for a in range(1, cap + 1):
        dp[a] = min(dp[a - c] + 1 for c in coins if c <= a)
    gold = dp[cap]

    # locals: 2=best, 3=cand; RAM[0..cap] = dp table
    blocks = [[EX] + ST(0, 0) + P(0) + [OBS, END]]
    chunk = 3
    for lo in range(1, cap + 1, chunk):
        hi = min(cap, lo + chunk - 1)
        body = []
        for a in range(lo, hi + 1):
            body += P(a) + LS(2)  # coin 1 always present -> dp[a] <= a
            for c in coins:
                if c > a:
                    continue  # statically impossible -> no runtime guard needed in reference trace
                body += LD(a - c) + P(1) + [ADD] + LS(3)
                body += if_then(LG(3) + LG(2) + [LT], LG(3) + LS(2))
            body += P(a) + LG(2) + [STORE]
        body += LD(hi) + [OBS]
        blocks.append([EX] + body + [END])
    blocks.append([EX] + LD(cap) + [PRINT] + [END])

    return RLTask(fam="coinchange", prompt=prompt, gold=gold, target_seq=[gold],
                  expect_ram=(0, dp), level=level, ref_blocks=blocks)


def make_knapsack_task(rng: random.Random, level: int = 1) -> RLTask:
    cap = [8, 10, 12][level]
    n_items = [3, 3, 4][level]
    items = [(rng.randint(1, 8), rng.randint(2, 22)) for _ in range(n_items)]

    dp = [0] * (cap + 1)
    for w, v in items:
        for c in range(cap, w - 1, -1):
            cand = dp[c - w] + v
            if cand > dp[c]:
                dp[c] = cand
    gold = dp[cap]

    wv = ",".join(f"{w}:{v}" for w, v in items)
    prompt = rng.choice([
        f"knapsack cap={cap} w:v={wv} (keep dp[0..{cap}] in ram[0..{cap}], print ram[{cap}]) =>",
        f"0/1 knapsack cap {cap} items [{wv}]: store final dp row in ram[0..{cap}] and print last =>",
        f"knap {cap} {wv} ram[0..{cap}] dp =>",
    ])

    blocks = []
    for w, v in items:
        caps = list(range(cap, w - 1, -1))  # descending capacity -> safe in-place 1D DP
        for i in range(0, len(caps), 6):
            sub = caps[i:i + 6]
            body = []
            for c in sub:
                body += LD(c - w) + P(v) + [ADD] + LS(2)
                body += if_then(LD(c) + LG(2) + [LT], P(c) + LG(2) + [STORE])
            body += LD(sub[-1]) + [OBS]
            blocks.append([EX] + body + [END])
    blocks.append([EX] + LD(cap) + [PRINT] + [END])

    return RLTask(fam="knapsack01", prompt=prompt, gold=gold, target_seq=[gold],
                  expect_ram=(0, dp), level=level, ref_blocks=blocks)


def make_editdist_task(rng: random.Random, level: int = 1) -> RLTask:
    n1 = [3, 3, 4][level]
    n2 = [2, 3, 3][level]
    s1 = "".join(rng.choice("1234") for _ in range(n1))
    s2 = "".join(rng.choice("1234") for _ in range(n2))
    prompt = rng.choice([
        f"editdist: {s1} {s2} =>",
        f"levenshtein distance (digits 1-4 symbols): {s1} vs {s2} =>",
        f"edit distance of {s1} and {s2} (alphabet 1234): ",
    ])
    m, n = len(s1), len(s2)
    prev = list(range(n + 1))
    for i in range(1, m + 1):
        cur = [i] + [0] * n
        for j in range(1, n + 1):
            cost = 0 if s1[i - 1] == s2[j - 1] else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    gold = prev[n]

    # Ping-pong RAM rows (base 0 and base 32); locals 1=del,2=ins,3=sub,4=mismatch,5=best
    init = []
    for j in range(n + 1):
        init += ST(j, j)
    blocks = [[EX] + init + [END]]

    prev_base, cur_base = 0, 32
    last_row_vals = None
    for i in range(1, m + 1):
        body = ST(cur_base, i)
        row_vals = [i]
        for j in range(1, n + 1):
            cost = 0 if s1[i - 1] == s2[j - 1] else 1
            # static mismatch cost known per literal cell -> emit clean arithmetic candidates
            body += LD(prev_base + j) + P(1) + [ADD] + LS(1)      # del
            body += LD(cur_base + j - 1) + P(1) + [ADD] + LS(2)   # ins
            body += LD(prev_base + j - 1) + P(cost) + [ADD] + LS(3)  # sub
            body += LG(3) + LS(5)
            body += if_then(LG(1) + LG(5) + [LT], LG(1) + LS(5))
            body += if_then(LG(2) + LG(5) + [LT], LG(2) + LS(5))
            body += P(cur_base + j) + LG(5) + [STORE]
            row_vals.append(min(prev[j] + 1, row_vals[j - 1] + 1, prev[j - 1] + cost))
        prev = row_vals
        last_row_vals = row_vals
        body += LD(cur_base + n2) + [OBS]
        blocks.append([EX] + body + [END])
        prev_base, cur_base = cur_base, prev_base

    blocks.append([EX] + LD(prev_base + n2) + [PRINT] + [END])
    return RLTask(fam="editdist", prompt=prompt, gold=gold, target_seq=[gold],
                  level=level, ref_blocks=blocks)


# ------------------------------------------------------------------ interactive families

def make_probe_search_task(rng: random.Random, level: int = 1) -> RLTask:
    r = [16, 32, 64][level]
    secret = rng.randrange(0, r)
    oracle = make_probe_oracle(secret)  # 0 = too low, 1 = exact, 2 = too high
    prompt = rng.choice([
        f"search: 0..{r - 1} =>",
        f"find secret in 0..{r - 1} using <call>probe (0=low,1=match,2=high) then print secret =>",
    ])

    # Simulate binary-search script for offline reference trace (filled with tok later)
    lo, hi = 0, r - 1
    script = []
    while lo <= hi:
        m = (lo + hi) // 2
        resp = oracle(m)
        script.append((m, resp))
        if resp == 1:
            break
        if resp == 0:
            lo = m + 1
        else:
            hi = m - 1

    task = RLTask(fam="probe_search", prompt=prompt, gold=secret, target_seq=[secret],
                  tools={"probe": oracle}, free_calls=5, soft_max_prints=14, level=level)
    task._pending_script = ("probe", script)
    return task


def make_blackbox_task(rng: random.Random, level: int = 1) -> RLTask:
    m = [53, 97, 101][level]
    a = rng.randint(1, m - 1)
    b = rng.randint(0, m - 1)
    xt = rng.randint(0, m - 1)
    gold = (a * xt + b) % m
    oracle = lambda x, a=a, b=b, m=m: (a * x + b) % m
    prompt = rng.choice([
        f"blackbox: query tool f(x) (rule f(x)=(a*x+b)%{m}, unknown a,b) then print f({xt}) =>",
        f"discover f(x) mod {m} using <call>f and compute f({xt}) =>",
    ])
    task = RLTask(fam="blackbox", prompt=prompt, gold=gold, target_seq=[gold],
                  tools={"f": oracle}, free_calls=2, soft_max_prints=8, level=level)
    task._pending_script = ("blackbox", (m, xt))
    return task


def finalize_task_tokens(tok, task: RLTask) -> RLTask:
    """Attach tokenizer-dependent reference blocks for interactive tasks (offline tests/warm-start only)."""
    pend = task._pending_script
    if pend is None:
        return task
    kind, data = pend
    if kind == "probe":
        blocks = []
        for m, resp in data:
            if resp == 1:
                blocks.append([EX] + P(m) + [PRINT, END])
            else:
                # call probe(m) -> result on stack; save to local0; <observe> it so block compacts cleanly
                blocks.append([EX] + P(m) + call_op("probe", tok) + LS(0) + LG(0) + [OBS, END])
        task.ref_blocks = blocks
    elif kind == "blackbox":
        m, xt = data
        b1 = [EX] + P(0) + call_op("f", tok) + LS(0) + LG(0) + [OBS, END]
        b2 = [EX] + P(1) + call_op("f", tok) + LS(1) + LG(1) + [OBS, END]
        # a = (f1 - f0 + m) % m; result = (a*xt + f0) % m
        b3 = (LG(1) + LG(0) + [SUB] + P(m) + [ADD] + P(m) + [REM] + LS(2)
              + LG(2) + P(xt) + [MUL] + LG(0) + [ADD] + P(m) + [REM] + [PRINT])
        task.ref_blocks = [b1, b2, [EX] + b3 + [END]]
    task._pending_script = None
    return task


# ================================================================== Adapters for existing repo generators

def wrap_existing_task(d: dict, kind: str) -> RLTask:
    target = [int(x) for x in d.get("target", [])]
    fam = str(d.get("fam", kind))
    exp_faults = list(d.get("faults") or [])
    is_ram = "expect_ram" in d and d.get("expect_ram") is not None

    if target:
        gold: int | None = target[-1]
        expected_prints = target if (kind != "ram" and not is_ram and len(target) > 1) else None
        soft_max = max(4, len(target) + 3)
    else:
        gold = None  # fault-only quad case
        expected_prints = None
        soft_max = 4

    task = RLTask(
        fam=fam, prompt=d["prompt"], gold=gold, expected_prints=expected_prints,
        target_seq=target, expect_ram=d.get("expect_ram") if is_ram else None,
        expect_faults=exp_faults, tools=d.get("tools"), soft_max_prints=soft_max,
    )
    # Reconstruct policy-emitted sequence from loss_mask==1 for offline simulation test
    pol = [t for t, m in zip(d["ids"], d["loss_mask"]) if m == 1]
    task._pending_script = ("policy_ids", pol)
    return task


def _policy_ids_to_blocks(pol: list[int]) -> list[list[int]]:
    blocks = []
    cur: list[int] = []
    depth = 0
    for t in pol:
        if t == EX and not cur:
            cur = [EX]
            depth = 0
            continue
        if cur:
            cur.append(t)
            if t == IF:
                depth += 1
            elif t == END:
                if depth == 0:
                    blocks.append(cur)
                    cur = []
                else:
                    depth -= 1
    return blocks


# ================================================================== Unified factory

NEW_FAMILIES = [
    "kadane", "house_robber", "sort4", "equilibrium", "rampart", "argmax", "hashprobe",
    "hamming", "mask_query", "bfs_bitmask", "coinchange", "knapsack01", "editdist",
    "probe_search", "blackbox",
]

_EXISTING_ALGO_FAMS = ["gcd", "quad", "sort3", "collatz"]
_HAS_WORDMATH = importlib.util.find_spec("tinyllmvm.wordmath") is not None
_DEFAULT_EXISTING = _EXISTING_ALGO_FAMS + ["ram0", "ram2", "ram4", "ram7"] + (["wordmath"] if _HAS_WORDMATH else [])

_MAKERS = {
    "kadane": make_kadane_task, "house_robber": make_house_robber_task,
    "sort4": make_sort4_task, "equilibrium": make_equilibrium_task,
    "rampart": make_rampart_task, "argmax": make_argmax_task,
    "hashprobe": make_hashprobe_task, "hamming": make_hamming_task,
    "mask_query": make_mask_query_task, "bfs_bitmask": make_bfs_bitmask_task,
    "coinchange": make_coinchange_task, "knapsack01": make_knapsack_task,
    "editdist": make_editdist_task, "probe_search": make_probe_search_task,
    "blackbox": make_blackbox_task,
}



def make_gsm8k_train_task(rng: random.Random, data_path: str, max_prompt_tokens: int = 150, tok=None) -> RLTask:
    """Outcome-only GSM8K *train* RL task: uses prompt + gold #### answer only (no solution trace)."""
    import json
    rows = getattr(make_gsm8k_train_task, "_cache", {}).get(data_path)
    if rows is None:
        rows = [json.loads(l) for l in open(data_path) if l.strip()]
        cache = getattr(make_gsm8k_train_task, "_cache", {})
        cache[data_path] = rows
        make_gsm8k_train_task._cache = cache
    for _ in range(30):
        g = rows[rng.randrange(len(rows))]
        prompt = f"Q: {g['question'].strip()} A:"
        if tok is None or len(tok.encode(prompt)) <= max_prompt_tokens:
            gold = int(g["answer"].split("####")[-1].replace(",", "").strip().lstrip("$"))
            return RLTask(fam="gsm8k_train", prompt=prompt, gold=gold, target_seq=[gold],
                          soft_max_prints=6, level=1)
    raise RuntimeError("could not sample short GSM8K train prompt")

def make_rl_task(tok, rng: random.Random, fam: str | None = None, level: int | None = None,
                 split: str = "train", pool: str = "mixed") -> RLTask:
    """Unified RL task factory. pool in {'mixed', 'new', 'existing'}; fam overrides pool."""
    if fam is None:
        if pool == "new":
            fam = rng.choice(NEW_FAMILIES)
        elif pool == "existing":
            fam = rng.choice(_DEFAULT_EXISTING)
        else:
            fam = rng.choice(NEW_FAMILIES if rng.random() < 0.5 else _DEFAULT_EXISTING)

    if level is None:
        level = rng.choice([0, 1, 2])

    task: RLTask
    if fam in _MAKERS:
        task = _MAKERS[fam](rng, level=level)
    elif fam in _EXISTING_ALGO_FAMS:
        sp = split if split in ("train", "test") else "train"
        task = wrap_existing_task(make_algo_task(tok, rng, fam=fam, split=sp), "algo")
    elif fam.startswith("ram") and fam[3:].isdigit():
        sp = split if split in ("train", "test") else "train"
        task = wrap_existing_task(make_ram_task(tok, rng, split=sp, fam=int(fam[3:])), "ram")
    elif fam == "wordmath":
        if not _HAS_WORDMATH:
            raise ValueError("tinyllmvm/wordmath.py is not present in this checkout")
        from .wordmath import make_wordmath_task
        task = wrap_existing_task(make_wordmath_task(tok, rng), "wordmath")
    else:
        raise ValueError(f"unknown RL family {fam!r}")

    # fill pending scripts that need tok or policy-id grouping
    pend = task._pending_script
    if pend is not None and pend[0] == "policy_ids":
        task.ref_blocks = _policy_ids_to_blocks(pend[1])
        task._pending_script = None
    finalize_task_tokens(tok, task)
    return task
