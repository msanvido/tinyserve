"""One-shot CLI.

    python -m tinyserve.cli "calc: 3 + 4"
    python -m tinyserve.cli "mem: sq(17) + 11" --sample --seed 1
"""
from __future__ import annotations

import argparse

from .controllers import GreedyController, SamplingController
from .engine import TinyEngine


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prompt")
    ap.add_argument("--sample", action="store_true", help="sampling (temp 0.8, top-k 50) instead of greedy")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_new", type=int, default=48)
    ap.add_argument("--weights", default="weights")
    a = ap.parse_args()

    eng = TinyEngine(a.weights)
    ctrl = SamplingController() if a.sample else GreedyController()
    res = eng.generate(a.prompt, ctrl, max_new=a.max_new, seed=a.seed)
    print(f"prompt : {a.prompt!r}")
    print(f"program: {res.text}")
    print(f"output : {res.output}   success={res.success}  error={res.error}")
    print(f"trace  : {res.trace}")
    print(f"cost   : {res.cost} forward positions in {res.calls} calls  "
          f"(vocab {eng.cfg.vocab_size}, params {sum(p.numel() for p in eng.model.parameters()):,})")


if __name__ == "__main__":
    main()
