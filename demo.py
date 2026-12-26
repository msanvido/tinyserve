"""Tiny demo: action tokens are executed by the inference engine the moment they are generated,
and the observation printed by <print> is fed back into the context ("=v;").

    python demo.py
"""
from tinyserve import TinyEngine, GreedyController, SamplingController, GoalGreedyController, MustPrintGuard, ACTION_ID


def live(prompt, eng, controller=None):
    print(f"\n>> {prompt!r}   (live stream: token -> engine reaction)")
    for ev in eng.stream(prompt, controller or GreedyController(), max_new=64):
        if ev["type"] == "token":
            it = ev["interp"]
            print(f"   {ev['piece']:<12} stack={it.stack} locals={it.locals[:3]} out={it.out}")
        elif ev["type"] == "observation":
            print(f"   [feedback injected: token {ev['piece']!r}  ({ev['text']!r})]")
        else:
            r = ev["result"]
            print(f"   => program : {r.text}")
            print(f"   => output  : {r.output}   trace: {r.trace}   success: {r.success}   cost: {r.cost} positions")


def main():
    eng = TinyEngine("weights")
    print(f"tiny-serve: {sum(p.numel() for p in eng.model.parameters()):,} parameters, vocab {eng.cfg.vocab_size} "
          f"({eng.cfg.vocab_size - 1024} action tokens)")

    # 1) arithmetic: <i32.const> <i32.const> <i32.add> <print> -> observation "=7;" -> <end>
    live("calc: 3 + 4 =>", eng)

    # 2) feedback: print mix(72) = 22, the engine injects "=22;", the model then COPIES 22 from the
    #    feedback to print it again (mix is a hash-like tool the model cannot compute itself)
    live("echo: mix(72) =>", eng)

    # 3) control flow: <if>/<else>/<end> + locals -> max(a, b)
    live("bigger: 17 13 =>", eng)

    # 4) sampling + the goal-aware guard controller (no <end> before a value is printed)
    print("\n>> sampling and controllers:")
    for prompt, expect in [("div: 25 / 3 =>", [8]), ("do: sq(7) =>", [49]), ("lt: 13 2 =>", [0]),
                           ("zero: 0 =>", [1]), ("mem: double(8) + 5 =>", [21])]:
        g = eng.generate(prompt, GreedyController(), max_new=64)
        s = eng.generate(prompt, SamplingController(), max_new=64, seed=1)
        guard = MustPrintGuard(GoalGreedyController([ACTION_ID["<end>"]], M=6))
        c = eng.generate(prompt, guard, max_new=64)
        print(f"   {prompt:<26} greedy {g.output}  sample {s.output}  guarded-goal {c.output}  "
              f"(expect {expect})  program: {g.text}")


if __name__ == "__main__":
    main()
