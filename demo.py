"""Live demo of tiny-serve (v4): inline action-token execution, mode switching,
observable faults, dynamic tools, and causal observation-driven reasoning.

    python demo.py
"""
from tinyserve import (
    TinyEngine, GreedyController, SamplingController,
    GoalGreedyController, MustPrintGuard, ACTION_ID, make_probe_oracle,
)


def live(prompt, eng, controller=None, tools=None, title=None):
    if title:
        print(f"\n=== {title} ===")
    print(f">> {prompt!r}")
    for ev in eng.stream(prompt, controller or GreedyController(), max_new=128, tools=tools):
        if ev["type"] == "token":
            mode = "EXEC" if ev["in_exec"] else "TEXT"
            p1 = ev["top5"][0]["prob"] * 100.0 if ev["top5"] else 0.0
            print(f"   [{mode}] {ev['piece']:<14} p={p1:5.1f}%  stack={ev['stack']} locals={ev['locals'][:4]} out={ev['out']}")
        elif ev["type"] == "observation":
            print(f"   [OBS ] injected {ev['piece']!r}   ({ev['text']!r})")
        elif ev["type"] == "compact":
            print(f"   [CMP ] evicted {ev['evicted']} ISA tok -> kept {ev['kept']!r} (ctx={ev['context_pos']} pos)")
        elif ev["type"] == "done":
            r = ev["result"]
            print(f"   => transcript : {r.full_text}")
            print(f"   => context    : {r.context_text}  (pos={r.context_pos}, evicted={r.compacted_tokens})")
            print(f"   => output     : {r.output}   faults={r.faults}   success={r.success}   cost={r.cost} pos")


def main():
    eng = TinyEngine("weights")
    nparams = sum(p.numel() for p in eng.model.parameters())
    print(f"tiny-serve v4: {nparams:,} params | vocab {eng.cfg.vocab_size} "
          f"(1024 BPE + {eng.cfg.vocab_size - 1024} action tokens)")

    # 1) Exact compositional expression (unseen OOD combination: (a + b) * (c - d))
    live("expr: (12 + 34) * (20 - 8) =>", eng,
         title="1. Compositional Expression Compiler (held-out OOD pattern)")

    # 2) Interactive binary search: causal multi-turn observation-driven loop!
    #    Secret 41 was HELD OUT from training (never returned =1; during training).
    live("search: 0..63 =>", eng, tools={"probe": make_probe_oracle(41)},
         title="2. Causal Observation Loop: Binary Search (held-out secret = 41)")

    # 3) Observable runtime fault: 10 / 0 traps cleanly instead of mutating into <i32.lt>!
    live("expr: 10 / 0 =>", eng,
         title="3. Observable Runtime Fault (div-by-zero -> '=ERR:div0;')")

    # 4) Mode-switched natural language + inline <exec>...<end> + dynamic pluggable tools
    live("<call:test>this function is called when a test value is requested</call> add 4 to the test value", eng,
         tools={"test": lambda: 10},
         title="4. Zero-Shot Dynamic Pluggable Tool (<call>test -> test()=10, +4 = 14)")
    live("compute the root of 4", eng,
         title="5. Bare Imperative Math (no Q:/A: needed -> <i32.sqrt>)")
    live("Q: the quick fox jumped over the fence twice per day, how many times did he jump in a week? A:", eng,
         title="6. Zero-Shot Verbal Grounding (('twice', 'week') held out from training!)")
    live("Q: Maya buys 12 books at 15 each and 8 pens at 4 each. Total cost? A:", eng,
         title="7. Two <exec> Blocks Sharing Persistent Scratchpad (locals[0])")
    live("Q: Share 24 apples among 0 friends. How many each? A:", eng,
         title="8. Prose + Fault Recovery (reads '=ERR:div0;' -> 'Cannot divide by zero.')")

    # 5) Mode-switching contrast: free English stays in TEXT mode (zero spurious <exec>)
    print("\n=== 9. Prose Retention (stays in TEXT mode, 0 <exec>) ===")
    for p in ("the quick fox jumped over", "Once upon a time"):
        rp = eng.generate(p, GreedyController(), max_new=24)
        print(f"   {p!r} -> {rp.text!r}  (blocks={rp.blocks}, out={rp.output})")

    # 6) Summary of additional capabilities (lossless tool override, clamp, modular stack algorithms, controllers)
    print("\n=== 10. Modular Stack Algorithms (tinyserve/algos.py) ===")
    for prompt, note in [
        ("gcd: 89 55 =>", "Euclidean GCD — 9-step OOD Fibonacci length generalization (train <= 4)!"),
        ("quad: 1 -5 6 =>", "Quadratic solver x^2 - 5x + 6 = 0 -> roots [2, 3]"),
        ("quad: 1 0 4 =>", "Quadratic x^2 + 4 = 0 -> traps '=ERR:neg;' -> 'No real roots.'"),
        ("sort3: 74 12 50 =>", "3-element compare-and-swap sorting network -> [12, 50, 74]"),
        ("collatz: 13 =>", "Collatz 3n+1 — 9-step OOD length generalization (train <= 8)!"),
    ]:
        ra = eng.generate(prompt, GreedyController(), max_new=220)
        extra = f" text={ra.text.split('<end>')[-1]!r}" if ra.faults else ""
        print(f"   {prompt:<22} out={ra.output!s:<26} faults={ra.faults}{extra}  ({note})")

    print("\n=== 11. Quick Capability Checks ===")
    checks = [
        ("expr: 837 * 946 =>", None, "exact 3-digit mul (791,802)"),
        ("expr: mix(72) * 5 =>", None, "held-out OOD mix(a)*b"),
        ("compute 2 to the power of 10", None, "<i32.pow> -> 1024"),
        ("subtract 7 from 25", None, "<swap><i32.sub> -> 18"),
        ("compute the root of -9", None, "negative sqrt -> '=ERR:neg;'"),
        ("Q: What is sq(sq(500))? A:", None, "signed i32 overflow -> '=ERR:ovf;'"),
        ("adapt: mix(72) + 5 =>", {"mix": lambda x: -50}, "lossless <dup> with negative override (-50)"),
        ("clamp: 95 10 80 =>", None, "nested <if>/<else> + 3 locals"),
        ("sort2: 74 50 =>", None, "scratchpad locals + <if>/<else>"),
    ]
    for prompt, tools, note in checks:
        g = eng.generate(prompt, GreedyController(), tools=tools)
        s = eng.generate(prompt, SamplingController(), seed=1, tools=tools)
        print(f"   {prompt:<26} greedy={g.output!s:<14} sample={s.output!s:<14} ({note})")

    guard = MustPrintGuard(GoalGreedyController([ACTION_ID["<end>"]], M=6))
    r = eng.generate("expr: 3 + 4 =>", guard)
    print(f"   MustPrintGuard hook        output={r.output}  transcript={r.full_text}")


if __name__ == "__main__":
    main()
