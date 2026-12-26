"""Small benchmark.

    python bench.py

1. function-calling accuracy on 220 synthetic tasks (20 per family, 11 families)
   - greedy / sampling, constrained decoding (ISA validator masks invalid tokens)
   - hot sampling (temp 1.5) constrained vs unconstrained -> shows the validator prevents errors
2. decode speed: KV-cached engine vs a cacheless loop that recomputes the prefix every token
3. model size
"""
from __future__ import annotations

import random
import time

import torch

from tinyserve import TinyEngine, GreedyController, SamplingController
from tinyserve.tasks import FAMILIES, make_task


def bench_accuracy(eng, n_per_family=20, seed=777):
    tok = eng.tok
    rng = random.Random(seed)
    tasks = [make_task(tok, rng, fam) for fam in FAMILIES for _ in range(n_per_family)]
    print(f"1) task accuracy: {len(tasks)} held-out tasks ({n_per_family} per family, {len(FAMILIES)} families), seed {seed}")
    settings = [
        ("greedy (constrained)", lambda: GreedyController(), True),
        ("sample (constrained)", lambda: SamplingController(temp=0.8, top_k=50), True),
        ("hot sample constrained", lambda: SamplingController(temp=1.5, top_k=200), True),
        ("hot sample unconstrained", lambda: SamplingController(temp=1.5, top_k=200), False),
    ]
    for name, make_ctrl, constrained in settings:
        per, tot_ok, tot_cost, errs = {}, 0, 0, 0
        for i, t in enumerate(tasks):
            res = eng.generate(t["prompt"], make_ctrl(), max_new=64, seed=i, constrained=constrained)
            ok = res.success and res.output == t["target"]
            s = per.setdefault(t["fam"], [0, 0])
            s[0] += int(ok); s[1] += 1
            tot_ok += int(ok); tot_cost += res.cost; errs += int(res.error is not None)
        print(f"   {name:<26} {tot_ok}/{len(tasks)}  interpreter errors {errs:>2}  mean cost {tot_cost / len(tasks):.1f} pos")
        if name == "greedy (constrained)":
            print("      " + "  ".join(f"{f} {per[f][0]}/{per[f][1]}" for f in FAMILIES))


def bench_speed(eng, n=64):
    print(f"2) speed: greedy generation of {n} new tokens, KV-cached engine vs naive recompute")
    for name, ids in [("5-token prompt", eng.tok.encode("calc: 3 + 4 =>")),
                      ("64-token prompt", [3 + (i * 37) % 1020 for i in range(64)])]:
        t0 = time.time()
        seq = list(ids)
        with torch.no_grad():
            for _ in range(n):
                lg = eng.model(torch.tensor([seq]))[0, -1]
                seq.append(int(lg.argmax()))
        t_naive = time.time() - t0
        naive_pos = sum(len(ids) + i for i in range(n))
        t0 = time.time()
        res = eng.generate(ids, GreedyController(), max_new=n, stop_on_end=False, constrained=False)
        t_eng = time.time() - t0
        print(f"   {name:<15} naive {t_naive * 1000:6.1f} ms ({n / t_naive:5.0f} tok/s, {naive_pos:5d} positions)  |  "
              f"engine {t_eng * 1000:5.1f} ms ({n / t_eng:5.0f} tok/s, {res.cost:4d} positions)  -> "
              f"{t_naive / t_eng:.1f}x faster")


def main():
    eng = TinyEngine("weights")
    nparams = sum(p.numel() for p in eng.model.parameters())
    print(f"tiny-serve — model {nparams:,} params (vocab {eng.cfg.vocab_size} = 1024 BPE + {eng.cfg.vocab_size - 1024} action tokens, "
          f"d_model {eng.cfg.d_model}, {eng.cfg.n_layers} layers, {eng.cfg.n_heads} heads, ctx {eng.cfg.max_seq_len})\n")
    bench_accuracy(eng)
    print()
    bench_speed(eng)
    print(f"3) model: {nparams:,} params = 984,192 (TinyStories base) + {eng.cfg.vocab_size - 1024} x 128 action-token rows; 3.9 MB fp32")


if __name__ == "__main__":
    main()
