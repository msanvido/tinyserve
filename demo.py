"""Tiny demo: action tokens are executed by the inference engine the moment they are generated.

    python demo.py
"""
from tinyserve import TinyEngine, GreedyController, SamplingController


def live_trace(prompt, eng):
    """print each committed token together with the scratchpad state right after it ran."""
    print(f"\n>> {prompt!r}   (live stream: token -> engine reaction)")

    def on_token(tid, piece, interp):
        note = f"stack={interp.stack}"
        if interp.locals[0]:
            note += f" locals[0]={interp.locals[0]}"
        if piece.startswith("<call") or piece in ("<print>", "<end>"):
            note = "ACTION -> " + (interp.trace[-1] if interp.trace else note)
        print(f"   {piece:<12} {note}")

    res = eng.generate(prompt, GreedyController(), max_new=48, on_token=on_token)
    print(f"   => program: {res.text}")
    print(f"   => output : {res.output}   trace: {res.trace}   success: {res.success}")


def main():
    eng = TinyEngine("weights")
    print(f"tiny-serve: {sum(p.numel() for p in eng.model.parameters()):,} parameters, vocab {eng.cfg.vocab_size}")
    live_trace("calc: 3 + 4", eng)
    live_trace("mem: sq(17) + 11", eng)

    print("\n>> batch of tasks, greedy vs sampling:")
    for prompt, expect in [("calc: 7 - 14", -7), ("do: inc(3)", 4), ("chain: inc double(15)", 32),
                           ("sum: 12 + 13 then sq", 625), ("mem: double(8) + 5", 21)]:
        r_g = eng.generate(prompt, GreedyController(), max_new=48)
        r_s = eng.generate(prompt, SamplingController(), max_new=48, seed=1)
        print(f"   {prompt:<26} greedy {r_g.output} {'OK' if r_g.output == [expect] else 'FAIL'}   sample {r_s.output} "
              f"{'OK' if r_s.output == [expect] else 'FAIL'}   {r_g.text}")


if __name__ == "__main__":
    main()
