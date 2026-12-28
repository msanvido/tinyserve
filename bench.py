"""Comprehensive benchmark for tiny-serve (v4).

    python bench.py

Evaluates:
  1. In-distribution accuracy across all 13 task families (260 held-out instances, seed 777)
     - greedy constrained, sample (temp 0.8) constrained, hot sample (temp 1.5) constrained vs unconstrained
  2. Compositional OOD generalization (60 unseen expressions from 3 held-out operator combos)
  3. Interactive binary search on all 16 held-out secrets (s % 4 == 1)
  4. Real-world Iris dataset (all 150 flowers in iris_demo_data.json)
  5. Fair decode speed benchmark: KV-cached engine (both unconstrained & constrained) vs
     cacheless naive recompute over identical token streams
"""
from __future__ import annotations

import argparse
import json
import random
import time

import torch

from tinyserve import TinyEngine, GreedyController, SamplingController, make_probe_oracle
from tinyserve.algos import ALGO_FAMILIES, make_algo_task, make_ood_algo_tasks
from tinyserve.deepstack import make_deep_task
from tinyserve.tasks import (
    FAMILIES, OOD_SEARCH_SECRETS, make_ood_dyntool_tasks, make_ood_expr_tasks,
    make_ood_verbal_tasks, make_task,
)


def _check_task(res, t) -> bool:
    if not res.success or res.output != t["target"] or res.faults != t["faults"]:
        return False
    if t.get("expect_text") and t["expect_text"] not in res.text:
        return False
    if t.get("expect_obs") and any(o not in res.observations for o in t["expect_obs"]):
        return False
    return True


def bench_accuracy(eng, n_per_family: int = 20, seed: int = 777):
    tok = eng.tok
    rng = random.Random(seed)
    tasks = [make_task(tok, rng, fam=fam, split="train") for fam in FAMILIES for _ in range(n_per_family)]
    print(f"1) In-distribution accuracy: {len(tasks)} held-out tasks ({n_per_family}/family, {len(FAMILIES)} families), seed {seed}")
    settings = [
        ("greedy (constrained)", lambda: GreedyController(), True),
        ("sample 0.8 (constrained)", lambda: SamplingController(temp=0.8, top_k=50), True),
        ("hot 1.5 (constrained)", lambda: SamplingController(temp=1.5, top_k=200), True),
        ("hot 1.5 (unconstrained)", lambda: SamplingController(temp=1.5, top_k=200), False),
    ]
    for name, make_ctrl, constrained in settings:
        per, tot_ok, tot_cost, errs = {}, 0, 0, 0
        for i, t in enumerate(tasks):
            res = eng.generate(t["prompt"], make_ctrl(), max_new=128, seed=i,
                               constrained=constrained, tools=t.get("tools"))
            ok = _check_task(res, t)
            s = per.setdefault(t["fam"], [0, 0])
            s[0] += int(ok); s[1] += 1
            tot_ok += int(ok); tot_cost += res.cost; errs += int(res.error is not None)
        print(f"   {name:<26} {tot_ok:3d}/{len(tasks)} ({100*tot_ok/len(tasks):5.1f}%)  "
              f"grammar errors {errs:>2}  mean cost {tot_cost / len(tasks):.1f} pos")
        if name == "greedy (constrained)":
            print("      " + "  ".join(f"{f} {per[f][0]}/{per[f][1]}" for f in FAMILIES))


def bench_ood(eng):
    ood = make_ood_expr_tasks(n_per_pattern=20, seed=999)
    per = {}
    tot_ok = 0
    for t in ood:
        res = eng.generate(t["prompt"], GreedyController(), max_new=128)
        ok = _check_task(res, t)
        s = per.setdefault(t["fam"], [0, 0])
        s[0] += int(ok); s[1] += 1
        tot_ok += int(ok)
    print(f"\n2) Compositional OOD expressions (3 held-out patterns, NEVER seen in training): "
          f"{tot_ok}/{len(ood)} ({100*tot_ok/len(ood):.1f}%)")
    print("      " + "  ".join(f"{k} {v[0]}/{v[1]}" for k, v in per.items()))

    # Held-out verbal grounding: ('twice', 'week') NEVER paired in training!
    v_ood = make_ood_verbal_tasks()
    v_ok = sum(int(_check_task(eng.generate(t["prompt"], GreedyController(), max_new=128), t)) for t in v_ood)
    print(f"\n2b) Verbal OOD grounding (('twice', 'week') NEVER paired in training): "
          f"{v_ok}/{len(v_ood)} ({100*v_ok/len(v_ood):.1f}%)")

    # Held-out dynamic external tool names ('test', 'gizmo', 'zork', 'magic' NEVER seen in training!)
    d_ood = make_ood_dyntool_tasks()
    d_ok = sum(int(_check_task(eng.generate(t["prompt"], GreedyController(), max_new=128, tools=t["tools"]), t)) for t in d_ood)
    print(f"\n2c) Zero-shot dynamic <call> tools ('test', 'gizmo', 'zork', 'magic' NEVER in training): "
          f"{d_ok}/{len(d_ood)} ({100*d_ok/len(d_ood):.1f}%)")

    # Modular stack algorithms (ID 20/algo + zero-shot length generalization!)
    arng = random.Random(888)
    algo_tasks = [make_algo_task(eng.tok, arng, fam, split="train") for fam in ALGO_FAMILIES for _ in range(20)]
    aper = {}
    a_ok = 0
    for t in algo_tasks:
        res = eng.generate(t["prompt"], GreedyController(), max_new=220)
        ok = _check_task(res, t)
        s = aper.setdefault(t["fam"], [0, 0])
        s[0] += int(ok); s[1] += 1
        a_ok += int(ok)
    print(f"\n2d) Modular stack algorithms (ID, 20/algo, 4 algos): {a_ok}/{len(algo_tasks)} ({100*a_ok/len(algo_tasks):.1f}%)")
    print("      " + "  ".join(f"{f} {aper[f][0]}/{aper[f][1]}" for f in ALGO_FAMILIES))

    a_ood = make_ood_algo_tasks(eng.tok)
    ao_per = {}
    ao_ok = 0
    for t in a_ood:
        res = eng.generate(t["prompt"], GreedyController(), max_new=220)
        ok = _check_task(res, t)
        s = ao_per.setdefault(t["fam"], [0, 0])
        s[0] += int(ok); s[1] += 1
        ao_ok += int(ok)
    print(f"\n2e) Zero-shot algorithmic length generalization (gcd 5-10 steps, collatz 9-10 steps): "
          f"{ao_ok}/{len(a_ood)} ({100*ao_ok/len(a_ood):.1f}%)")
    print("      " + "  ".join(f"{k} {v[0]}/{v[1]}" for k, v in ao_per.items()))

    # Held-out interactive binary search secrets
    search_ok = 0
    probe_counts = []
    for s in OOD_SEARCH_SECRETS:
        res = eng.generate("search: 0..63 =>", GreedyController(), max_new=128,
                           tools={"probe": make_probe_oracle(s)})
        ok = res.success and res.output == [s]
        search_ok += int(ok)
        probe_counts.append(sum(1 for tr in res.trace if tr.startswith("<call:probe>")))
    print(f"\n3) Interactive binary search on {len(OOD_SEARCH_SECRETS)} held-out secrets (s % 4 == 1): "
          f"{search_ok}/{len(OOD_SEARCH_SECRETS)} ({100*search_ok/len(OOD_SEARCH_SECRETS):.1f}%)  "
          f"mean probes {sum(probe_counts)/len(probe_counts):.2f}")

    # Real 150-flower Iris dataset
    with open("iris_demo_data.json") as f:
        iris = json.load(f)["iris"]
    correct = 0
    rule_match = 0
    for sl, sw, pl, pw, label in iris:
        res = eng.generate(f"iris: {sl} {sw} {pl} {pw} =>", GreedyController(), max_new=128)
        pred = res.output[0] if (res.success and res.output) else -1
        rule = 0 if pl < 25 else (1 if pw < 17 else 2)
        correct += int(pred == label)
        rule_match += int(pred == rule)
    print(f"\n4) Real Iris dataset (150 flowers): {correct}/150 ({100*correct/150:.1f}% species acc, "
          f"{rule_match}/150 match classic tree)")

    # Prose retention: free English prompts must stay in TEXT mode (0 spurious <exec> calls)
    prose_prompts = [
        "the quick fox jumped over",
        "Once upon a time",
        "One day a small dog",
        "Lily wanted to",
        "The little bird flew",
        "He was very happy to",
        "In a big forest",
        "Tom had a red ball",
        "She opened the door and",
        "Every morning the cat",
    ]
    prose_ok = 0
    for p in prose_prompts:
        res = eng.generate(p, GreedyController(), max_new=24)
        prose_ok += int(res.error is None and res.blocks == 0 and "<exec>" not in res.text and len(res.text.strip()) > 0)
    print(f"\n5) Prose retention (no spurious <exec> on free English): {prose_ok}/{len(prose_prompts)} ({100*prose_ok/len(prose_prompts):.1f}%)")


def bench_speed(eng, n: int = 64):
    print(f"\n6) Decode speed: {n} greedy tokens over identical sequences (KV cache vs naive full recompute)")
    for name, ids in [("short prompt (10 tok)", eng.tok.encode("expr: 837 * 946 =>")),
                      ("long prompt (64 tok)", [3 + (i * 37) % 1020 for i in range(64)])]:
        # 1) KV-cached with static ISA constrained decoding (exact production path)
        t0 = time.perf_counter()
        res_c = eng.generate(ids, GreedyController(), max_new=n, stop_on_end=False, stop_on_eos=False, constrained=True)
        t_c = time.perf_counter() - t0

        # 2) Pure KV-cached decode over the EXACT same full token stream (isolates model vs validator cost)
        stream_ids = list(res_c.full_ids)
        steps = len(stream_ids)
        t0 = time.perf_counter()
        _, cache = eng._prefill(ids)
        for tid in stream_ids[:-1]:
            _ = eng._decode_one(tid, cache)
        t_kv = time.perf_counter() - t0
        kv_pos = len(ids) + max(0, steps - 1)

        # 3) Naive cacheless recompute over the EXACT same full token stream
        full_seq = list(ids) + stream_ids
        t0 = time.perf_counter()
        with torch.no_grad():
            for i in range(steps):
                _ = eng.model(torch.tensor([full_seq[:len(ids) + i]]))[0, -1]
        t_naive = time.perf_counter() - t0
        naive_pos = sum(len(ids) + i for i in range(steps))
        print(f"   {name:<22} ({steps:2d} steps)  naive {t_naive*1000:6.1f} ms ({naive_pos:5d} pos) | "
              f"KV {t_kv*1000:5.1f} ms ({kv_pos:3d} pos, {t_naive/t_kv:.1f}x) | "
              f"KV+ISA {t_c*1000:5.1f} ms ({res_c.cost:3d} pos, {t_naive/t_c:.1f}x)")


def bench_deep(eng):
    """Deep-stack (>16) and long-context (>256 prompt+trace tokens) evaluation for the 10M model."""
    from tinyserve.deepstack import make_deep_task
    print("\n7) Deep-stack & 1k-context benchmarks (tinyserve/deepstack.py, held-out seed 4242)")
    rng = random.Random(4242)
    plan = [
        ("sumlist (stack depth 16..104)", [make_deep_task(eng.tok, rng, kind=0) for _ in range(24)]),
        ("rpn (mixed ops, peak stack 12..72)", [make_deep_task(eng.tok, rng, kind=1) for _ in range(24)]),
        ("peeksum (deep stack + text <ref>)", [make_deep_task(eng.tok, rng, kind=2) for _ in range(24)]),
        ("acclist (>500 tok traces in local 1)", [t for t in (make_deep_task(eng.tok, rng, kind=3) for _ in range(48)) if len(t["ids"]) > 500][:24]),
    ]
    summary = {}
    for label, tasks in plan:
        ok = 0
        long_ok, long_n = 0, 0
        for i, t in enumerate(tasks):
            budget = eng.cfg.max_seq_len - len(t["prompt_ids"]) - 4
            max_new = min(max(64, budget), 980)
            r = eng.generate(t["prompt"], GreedyController(), max_new=max_new, constrained=True)
            hit = _check_task(r, t)
            ok += int(hit)
            if len(t["ids"]) > 256:
                long_n += 1
                long_ok += int(hit)
        n = len(tasks)
        summary[label] = (ok, n, long_ok, long_n)
        print(f"   {label:<40} {ok:2d}/{n:2d} ({100.0*ok/max(1,n):.1f}%)   [traces >256 tok: {long_ok}/{long_n}]")
    # Extra out-of-range stack-depth probe: push 110..124 items (above train peak ~104)
    probe_tasks = []
    for k in (112, 120):
        for _ in range(4):
            vals = [rng.randint(1, 30) for _ in range(k)]
            s = sum(vals)
            prompt = f"sumlist: {' '.join(str(v) for v in vals)} =>"
            probe_tasks.append(dict(fam="deep_probe", prompt=prompt, target=[s], faults=[],
                                    expect_text=f"The sum is {s}.", expect_obs=[f"={s};"]))
    pok = 0
    for t in probe_tasks:
        budget = eng.cfg.max_seq_len - len(eng.tok.encode(t["prompt"])) - 4
        r = eng.generate(t["prompt"], GreedyController(), max_new=min(max(64, budget), 990), constrained=True)
        pok += int(_check_task(r, t))
    summary["sumlist OOD depth 112-124"] = (pok, len(probe_tasks), pok, pok)
    print(f"   {'sumlist OOD stack depth 112-120':<40} {pok:2d}/{len(probe_tasks):2d} ({100.0*pok/max(1,len(probe_tasks)):.1f}%)")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="weights", help="checkpoint directory with fc.pt & tokenizer.json")
    ap.add_argument("--deep", action="store_true", help="also run deep-stack and >256-token context benchmarks")
    a = ap.parse_args()
    eng = TinyEngine(a.weights)
    nparams = sum(p.numel() for p in eng.model.parameters())
    print(f"tiny-serve v4 — {nparams:,} params (vocab {eng.cfg.vocab_size} = 1024 BPE + "
          f"{eng.cfg.vocab_size - 1024} action tokens, d_model {eng.cfg.d_model}, "
          f"{eng.cfg.n_layers} layers, {eng.cfg.n_heads} heads, ctx {eng.cfg.max_seq_len}) — {a.weights}/fc.pt\n")
    bench_accuracy(eng)
    bench_ood(eng)
    bench_speed(eng)
    if a.deep:
        bench_deep(eng)


if __name__ == "__main__":
    main()
