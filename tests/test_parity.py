"""Cross-runtime parity test: verifies Python (PyTorch fp32) == JS (pure-JS fp16)
across ALL flagship demos, web presets, and CLI examples.

    python tests/test_parity.py
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tinyserve import GreedyController, TinyEngine, make_probe_oracle

CASES = [
    ("expr_ood", "expr: (12 + 34) * (20 - 8) =>", None, 220),
    ("big_mul", "expr: 837 * 946 =>", None, 220),
    ("expr_mix_ood", "expr: mix(72) * 5 =>", None, 220),
    ("word_stack", "Q: Maya buys 12 and 34 apples at 5 each. Total cost? A:", None, 220),
    ("div0_fault", "Q: Share 24 apples among 0 friends. How many each? A:", None, 220),
    ("fox_verbal_ood", "Q: the quick fox jumped over twice per day, how many times did he jump in a week? A:", None, 220),
    ("two_block_locals", "Q: Maya buys 12 books at 15 each and 8 pens at 4 each. Total cost? A:", None, 220),
    ("dyn_call_test", "<call:test>this function is called when a test value is requested</call>ad 4 to the test value", "test=10", 220),
    ("dyn_call_gizmo", "<call:gizmo>computes gizmo on x</call> compute gizmo of 10 plus 5", "gizmo=3x+2", 220),
    ("gcd_natural", "compute the greatest common denominator of 10 and 20", None, 220),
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
import path from "node:path";
import { BPETokenizer, TinyModel, TinyEngine, makeProbeOracle } from "./docs/tinyserve.js";

const cases = JSON.parse(fs.readFileSync(0, "utf8"));
const meta = JSON.parse(fs.readFileSync("./docs/model.json", "utf8"));
const binBuf = fs.readFileSync("./docs/model.bin");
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
    node = shutil.which("node") or "/Users/marco/.local/bin/node"
    if not os.path.exists(node):
        raise SystemExit("node binary not found; install Node.js to run Python <-> JS parity tests")

    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    proc = subprocess.run(
        [node, "--input-type=module", "-e", JS_RUNNER],
        input=json.dumps(CASES),
        text=True,
        capture_output=True,
        cwd=repo_root,
        check=True,
    )
    js_results = json.loads(proc.stdout)

    eng = TinyEngine(os.path.join(repo_root, "weights"))
    mismatches = 0
    for (name, prompt, tool_key, max_new), jr in zip(CASES, js_results):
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

    print(f"\nPython <-> JS exact parity: {len(CASES) - mismatches}/{len(CASES)}")
    assert mismatches == 0, f"{mismatches} parity mismatch(es)!"


if __name__ == "__main__":
    main()
