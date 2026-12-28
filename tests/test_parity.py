"""Cross-runtime parity test: verifies Python (PyTorch fp32) == JS (pure-JS fp16)
across ALL flagship demos, web presets, and CLI examples.

    python tests/test_parity.py
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tinyserve import GreedyController, TinyEngine, make_probe_oracle
from tinyserve.tokenizer import BPETokenizer


def eng_tok_global():
    if not hasattr(eng_tok_global, "tok"):
        eng_tok_global.tok = BPETokenizer.load(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "weights", "tokenizer.json"))
    return eng_tok_global.tok

CASES = [
    ("expr_ood", "expr: (12 + 34) * (20 - 8) =>", None, 220),
    ("big_mul", "expr: 837 * 946 =>", None, 220),
    ("expr_mix_ood", "expr: mix(72) * 5 =>", None, 220),
    ("word_stack", "Q: Maya buys 12 and 34 apples at 5 each. Total cost? A:", None, 220),
    ("div0_fault", "Q: Share 24 apples among 0 friends. How many each? A:", None, 220),
    ("fox_verbal_ood", "Q: the quick fox jumped over the fence twice per day, how many times did he jump in a week? A:", None, 220),
    ("two_block_locals", "Q: Maya buys 12 books at 15 each and 8 pens at 4 each. Total cost? A:", None, 220),
    ("dyn_call_test", "<call:test>this function is called when a test value is requested</call> add 4 to the test value", "test=10", 220),
    ("dyn_call_gizmo", "<call:gizmo>computes gizmo on x</call> compute gizmo of 10 plus 5", "gizmo=3x+2", 220),
    ("gcd_natural", "compute the greatest common divisor of 10 and 20", None, 220),
    ("gcd_fib9", "gcd: 89 55 =>", None, 220),
    ("gcd_no_arrow", "gcd: 89 55", None, 220),
    ("collatz_13", "collatz: 13 =>", None, 220),
    ("quad_neg", "quad: 1 0 4 =>", None, 220),
    ("quad_roots", "quad: 1 -5 6 =>", None, 220),
    ("sort3", "sort3: 74 12 50 =>", None, 220),
    ("bsearch_41", "search: 0..63 =>", "probe=41", 220),
    ("sqrt_4", "compute the root of 4", None, 220),
    ("sqrt_neg", "compute the root of -9", None, 220),
    ("pow_2_10", "compute 2 to the power of 10", None, 220),
    ("swap_sub", "subtract 7 from 25", None, 220),
    ("prose_free", "the quick fox jumped over", None, 24),
]

JS_RUNNER = r"""
import fs from "node:fs";
import { BPETokenizer, TinyModel, TinyEngine, makeProbeOracle } from "./docs/tinyserve.js";

const cases = JSON.parse(fs.readFileSync(0, "utf8"));
const meta = JSON.parse(fs.readFileSync(process.env.MODEL_JSON || "./docs/model.json", "utf8"));
const binBuf = fs.readFileSync(process.env.MODEL_BIN || "./docs/model.bin");
const bin = binBuf.buffer.slice(binBuf.byteOffset, binBuf.byteOffset + binBuf.byteLength);
const tokData = JSON.parse(fs.readFileSync("./docs/tokenizer.json", "utf8"));
const eng = new TinyEngine(
  new TinyModel(meta, bin),
  new BPETokenizer(tokData.merges, tokData.vocab_size),
  { compactExec: Boolean(meta.compact_exec) },
);

const out = [];
for (const [name, prompt, toolKey, maxNew] of cases) {
  let tools = null;
  if (toolKey === "test=10") tools = { test: () => 10 };
  else if (toolKey === "gizmo=3x+2") tools = { gizmo: (x) => 3 * x + 2 };
  else if (toolKey === "probe=41") tools = { probe: makeProbeOracle(41) };
  const r = eng.generate(prompt, { tools, maxNew });
  out.push({
    name,
    fullText: r.fullText,
    contextText: r.contextText,
    contextPos: r.contextPos,
    compactedTokens: r.compactedTokens,
    output: r.output,
    faults: r.faults,
    blocks: r.blocks,
    success: r.success,
  });
}
process.stdout.write(JSON.stringify(out));
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="weights", help="checkpoint directory (default: weights)")
    ap.add_argument("--suffix", default="", help="web model suffix in docs/ (e.g. _10m -> docs/model_10m.json)")
    ap.add_argument("--deep", action="store_true", help="also run deep-stack / sumlist parity prompts")
    a = ap.parse_args()

    node = shutil.which("node")
    if not node:
        raise SystemExit("node binary not found; install Node.js to run Python <-> JS parity tests")

    cases = list(CASES)
    if a.deep:
        import random
        from tinyserve.deepstack import make_vault_task
        rng_v = random.Random(31415)
        bands = {"lo": 0, "mid": 0, "hi": 0}
        while any(v < 2 for v in bands.values()):
            tv = make_vault_task(eng_tok_global(), rng_v)
            mp = tv["marker_pos"]
            bkey = "lo" if mp <= 256 else ("mid" if mp <= 450 else "hi")
            if bands[bkey] < 2:
                bands[bkey] += 1
                cases.append((f"vault_{bkey}_{bands[bkey]}", tv["prompt"], None, 90))

    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = dict(os.environ)
    env["MODEL_JSON"] = f"./docs/model{a.suffix}.json"
    env["MODEL_BIN"] = f"./docs/model{a.suffix}.bin"
    proc = subprocess.run(
        [node, "--input-type=module", "-e", JS_RUNNER],
        input=json.dumps(cases),
        text=True,
        capture_output=True,
        cwd=repo_root,
        check=True,
        env=env,
    )
    js_results = json.loads(proc.stdout)

    eng = TinyEngine(os.path.join(repo_root, a.weights))
    mismatches = 0
    for (name, prompt, tool_key, max_new), jr in zip(cases, js_results):
        tools = None
        if tool_key == "test=10":
            tools = {"test": lambda: 10}
        elif tool_key == "gizmo=3x+2":
            tools = {"gizmo": lambda x: 3 * x + 2}
        elif tool_key == "probe=41":
            tools = {"probe": make_probe_oracle(41)}
        pr = eng.generate(prompt, GreedyController(), max_new=max_new, tools=tools)
        ok = (
            pr.full_text == jr["fullText"]
            and pr.context_text == jr["contextText"]
            and pr.context_pos == jr["contextPos"]
            and pr.compacted_tokens == jr["compactedTokens"]
            and pr.output == jr["output"]
            and pr.faults == jr["faults"]
            and pr.blocks == jr["blocks"]
        )
        if not ok:
            mismatches += 1
            print(f"FAIL [{name}] ({prompt!r}):")
            print(f"  PY: out={pr.output} faults={pr.faults} pos={pr.context_pos} ev={pr.compacted_tokens} ctx={pr.context_text!r}")
            print(f"  JS: out={jr['output']} faults={jr['faults']} pos={jr['contextPos']} ev={jr['compactedTokens']} ctx={jr['contextText']!r}")
        else:
            print(f"PASS [{name:<16}] out={str(pr.output):<30} faults={pr.faults} ctx={pr.context_pos} (-{pr.compacted_tokens} ISA)")

    # Interpreter-level <ref> parity (TEXT mode, EXEC mode, skipped branch)
    interp_js = r"""
import fs from "node:fs";
import { BPETokenizer, Interpreter, ACTION_ID } from "./docs/tinyserve.js";
const tokData = JSON.parse(fs.readFileSync("./weights/tokenizer.json", "utf8"));
const tok = new BPETokenizer(tokData.merges, tokData.vocab_size);
const snap = (it) => ({
  valid: it.validIds(), obs: [...it.observations], keep: [...it._obsKeep],
  stack: [...it.stack], locals: [...it.locals], out: [...it.out],
  trace: [...it.trace], inExec: it.inExec, pending: it.pending, skipPending: it.skipPending, error: it.error,
});
const out = {};
const t = new Interpreter(tok);
t.locals[0] = 12345; t.locals[7] = -9;
out.t0 = snap(t);
t.feed(ACTION_ID["<ref>"]); out.t1 = snap(t);
t.feed("7".charCodeAt(0)); out.t2 = snap(t);
const e = new Interpreter(tok, null, true);
e.locals[3] = 77; e.stack = [5];
e.feed(ACTION_ID["<ref>"]); e.feed("3".charCodeAt(0)); out.e = snap(e);
const s = new Interpreter(tok, null, true);
s.feed(ACTION_ID["<i32.const>"]); s.feed("0".charCodeAt(0)); s.feed(ACTION_ID["<if>"]);
s.feed(ACTION_ID["<ref>"]); out.s1 = snap(s); s.feed("2".charCodeAt(0)); out.s2 = snap(s);
process.stdout.write(JSON.stringify(out));
"""
    jip = subprocess.run([node, "--input-type=module", "-e", interp_js], text=True,
                         capture_output=True, cwd=repo_root, check=True)
    jip = json.loads(jip.stdout)
    from tinyserve.isa import Interpreter as PyInterpreter, ACTION_ID as PyAID
    pytok = eng.tok
    snap = lambda it: {
        "valid": it.valid_ids(), "obs": list(it.observations), "keep": list(it._obs_keep),
        "stack": list(it.stack), "locals": list(it.locals), "out": list(it.out),
        "trace": list(it.trace), "inExec": it.in_exec, "pending": it.pending,
        "skipPending": it.skip_pending, "error": it.error,
    }
    t = PyInterpreter(pytok); t.locals[0] = 12345; t.locals[7] = -9
    pip = {"t0": snap(t)}
    t.feed(PyAID["<ref>"]); pip["t1"] = snap(t)
    t.feed(ord("7")); pip["t2"] = snap(t)
    e = PyInterpreter(pytok, start_in_exec=True); e.locals[3] = 77; e.stack = [5]
    e.feed(PyAID["<ref>"]); e.feed(ord("3")); pip["e"] = snap(e)
    s = PyInterpreter(pytok, start_in_exec=True)
    s.feed(PyAID["<i32.const>"]); s.feed(ord("0")); s.feed(PyAID["<if>"])
    s.feed(PyAID["<ref>"]); pip["s1"] = snap(s); s.feed(ord("2")); pip["s2"] = snap(s)
    assert jip == pip, f"<ref> interpreter parity mismatch:\nPY={pip}\nJS={jip}"
    print("\nInterpreter <ref> parity (TEXT/EXEC/skipped branch): 3/3")

    print(f"\nPython <-> JS exact parity: {len(CASES) - mismatches}/{len(CASES)}")
    assert mismatches == 0, f"{mismatches} parity mismatch(es)!"


if __name__ == "__main__":
    main()
