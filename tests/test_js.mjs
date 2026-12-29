/**
 * Comprehensive JS interpreter, engine, and web-demo test suite for tinyllmvm.
 * Mirrors tests/test_quick.py so both Python and JavaScript interpreters are verified identically.
 *
 * Run from repo root:
 *   node tests/test_js.mjs
 */
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { execFileSync } from "node:child_process";
import { fileURLToPath } from "node:url";

import {
  ACTION_ID,
  BPETokenizer,
  Interpreter,
  TinyEngine,
  TinyModel,
  makeProbeOracle,
} from "../docs/tinyllmvm.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(__dirname, "..");
const docsDir = path.join(repoRoot, "docs");

const modelSuffix = process.env.MODEL_SUFFIX || "";
const meta = JSON.parse(fs.readFileSync(path.join(docsDir, `model${modelSuffix}.json`), "utf8"));
const binBuf = fs.readFileSync(path.join(docsDir, `model${modelSuffix}.bin`));
const bin = binBuf.buffer.slice(binBuf.byteOffset, binBuf.byteOffset + binBuf.byteLength);
const tokData = JSON.parse(fs.readFileSync(path.join(docsDir, "tokenizer.json"), "utf8"));

const tok = new BPETokenizer(tokData.merges, tokData.vocab_size);
const model = new TinyModel(meta, bin);
const eng = new TinyEngine(model, tok, { compactExec: Boolean(meta.compact_exec) });

// 1. Model metadata & compaction enabled
assert.equal(meta.config.vocab_size, 1055);
assert.equal(meta.action_names.length, 31);
assert.ok(meta.action_names.includes("<ref>") && meta.action_names.includes("<load>") && meta.action_names.includes("<i32.popcnt>"));
assert.equal(eng.compactExec, true);
console.log("1. fp16 web model load & compactExec metadata (vocab 1055, 31 VM actions)  OK");

// 2. Compositional expressions: 3-digit mul, negative numbers, remainder, nested parens, OOD
for (const [prompt, expected] of [
  ["expr: 837 * 946 =>", [791802]],
  ["expr: -17 + 42 =>", [25]],
  ["expr: 25 % 4 =>", [1]],
  ["expr: (12 + 34) * (9 - 4) =>", [230]],
  ["expr: (12 + 34) * (20 - 8) =>", [552]],
  ["expr: ((12 + 34) * (20 - 8)) * 10 =>", [5520]],
  ["expr: ((8 + 4) * 3 - 6) / 5 =>", [6]],
  ["expr: mix(72) * 5 =>", [110]],
]) {
  const r = eng.generate(prompt);
  assert.ok(r.success, `${prompt} failed: ${JSON.stringify(r)}`);
  assert.deepEqual(r.output, expected, `${prompt} output mismatch`);
}
console.log("2. compositional & OOD expressions (837*946=791802, -17+42=25, (12+34)*(20-8)=552)  OK");

// 3. Observable runtime faults (div0, neg, ovf)
{
  const r = eng.generate("expr: 10 / 0 =>");
  assert.ok(r.success && r.output.length === 0);
  assert.deepEqual(r.faults, ["div0"]);
  assert.deepEqual(r.observations, ["=ERR:div0;"]);

  const rNeg = eng.generate("compute the root of -9");
  assert.ok(rNeg.success && rNeg.faults.includes("neg"));

  const rOvf = eng.generate("Q: What is sq(sq(500))? A:");
  assert.ok(rOvf.success && rOvf.faults.includes("ovf") && rOvf.text.includes("Overflow error."));
}
console.log("3. observable runtime faults (=ERR:div0;, =ERR:neg;, =ERR:ovf;)  OK");

// 4. Zero speculative tool calls during constrained decoding
{
  let calls = 0;
  const r = eng.generate("expr: 837 * 946 =>", {
    constrained: true,
    tools: { mix: (x) => { calls++; return (((7 * x + 3) % 97) + 97) % 97; } },
  });
  assert.ok(r.success && calls === 0, `speculative tool call bug! calls=${calls}`);
}
console.log("4. static validator: 0 speculative tool calls during unrelated program  OK");

// 5. ISA safety invariants (skipped-branch depth/digits, local bounds, i32 ovf trap, ctx overflow)
{
  // Depth limit inside skipped branch
  const it = new Interpreter(tok, null, true);
  it.feed(ACTION_ID["<i32.const>"]);
  it.feed("0".charCodeAt(0));
  it.feed(ACTION_ID["<if>"]);
  for (let i = 0; i < 10; i++) it.feed(ACTION_ID["<if>"]);
  assert.equal(it.error, "if: depth limit");

  // Local index bounds 0..7
  const itLoc = new Interpreter(tok, null, true);
  itLoc.feed(ACTION_ID["<local.get>"]);
  const validLoc = new Set(itLoc.validIds());
  assert.ok(!validLoc.has("8".charCodeAt(0)) && validLoc.has("7".charCodeAt(0)));

  // Exact i32 overflow trap
  const itOvf = new Interpreter(tok, null, true);
  itOvf.stack = [100000, 100000];
  itOvf.feed(ACTION_ID["<i32.mul>"]);
  assert.deepEqual(itOvf.faults, ["ovf"]);
  assert.deepEqual(itOvf.observations, ["=ERR:ovf;"]);

  // Tightened skipped-branch digit rule (no stray digit after <if> or <print>)
  const itSkip = new Interpreter(tok, null, true);
  itSkip.feed(ACTION_ID["<i32.const>"]);
  itSkip.feed("0".charCodeAt(0));
  itSkip.feed(ACTION_ID["<if>"]);
  assert.ok(!new Set(itSkip.validIds()).has("3".charCodeAt(0)), "stray digit allowed in skipped branch");
  itSkip.feed(ACTION_ID["<i32.const>"]);
  assert.ok(new Set(itSkip.validIds()).has("3".charCodeAt(0)), "digit blocked after <i32.const> in skipped branch");
  itSkip.feed("3".charCodeAt(0));
  itSkip.feed(ACTION_ID["<print>"]);
  assert.ok(!new Set(itSkip.validIds()).has("3".charCodeAt(0)), "stray digit allowed after <print> in skipped branch");

  // Context overflow truncation guard
  const longPrompt = " ".repeat(meta.config.max_seq_len - 4);
  const rTrunc = eng.generate(longPrompt, { maxNew: 32, constrained: true });
  assert.equal(rTrunc.error, null);
}
console.log("5. ISA safety invariants (depth, locals, i32 ovf, skipped-branch digits, ctx guard)  OK");

// 6. Lossless <dup> tool override (negative & 6-digit values)
for (const customVal of [-50, 123456]) {
  const r = eng.generate("adapt: mix(72) + 5 =>", { tools: { mix: () => customVal } });
  assert.ok(r.success, `adapt override ${customVal} failed`);
  assert.deepEqual(r.output, [customVal, customVal + 5]);
}
console.log("6. lossless <dup> tool override (-50 and 123456)  OK");

// 7. Interactive binary search on held-out secrets (s % 4 == 1)
for (const secret of [1, 17, 41, 61]) {
  const r = eng.generate("search: 0..63 =>", { tools: { probe: makeProbeOracle(secret) } });
  assert.ok(r.success, `search secret ${secret} failed: ${JSON.stringify(r)}`);
  assert.deepEqual(r.output, [secret], `search should only <print> secret, got ${JSON.stringify(r.output)}`);
  assert.equal(r.contextText, `search: 0..63 =>=${secret};`);
}
console.log("7. interactive binary search (held-out secrets 1, 17, 41, 61; clean output=[secret])  OK");

// 8. Mode-switched prose + inline <exec>...<end> + verbal OOD + 2-block locals + imperative math
{
  const rWord = eng.generate("Q: Maya buys 12 and 34 apples at 5 each. Total cost? A:");
  assert.ok(rWord.success && rWord.output[0] === 230 && rWord.text.includes("230"));

  const rDiv0 = eng.generate("Q: Share 24 apples among 0 friends. How many each? A:");
  assert.ok(rDiv0.success && rDiv0.faults[0] === "div0" && rDiv0.text.includes("Cannot divide by zero"));

  const rVerbal = eng.generate("Q: Maya swam twice per day, how many times did she swim in a week? A:");
  assert.ok(rVerbal.success && rVerbal.output[0] === 14 && rVerbal.text.includes("14"));

  const rRam = eng.generate("ramset: 120 45 =>");
  assert.ok(rRam.success && rRam.output[0] === 125);

  const r2b = eng.generate("Q: Maya buys 12 books at 15 each and 8 pens at 4 each. Total cost? A:");
  assert.ok(r2b.success && r2b.blocks === 2);
  assert.deepEqual(r2b.output, [180, 212]);

  const rRt = eng.generate("compute the root of 4");
  assert.ok(rRt.success && rRt.output[0] === 2);

  const rPow = eng.generate("compute 2 to the power of 10");
  assert.ok(rPow.success && rPow.output[0] === 1024);

  const rSw = eng.generate("subtract 7 from 25");
  assert.ok(rSw.success && rSw.output[0] === 18 && rSw.text.includes("<swap>"));

  const rAbs = eng.generate("compute abs(-42)");
  assert.ok(rAbs.success && rAbs.output[0] === 42);
}
console.log("8. prose + inline <exec>, verbal OOD, 2-block locals, imperative math  OK");

// 9. Zero-shot dynamic <call> tools (0-arg, 2-tool, 1-arg; exact call count = 1)
{
  let testCalls = 0;
  const r1 = eng.generate(
    "<call:test>this function is called when a test value is requested</call> add 4 to the test value",
    { tools: { test: () => { testCalls++; return 10; } } },
  );
  assert.ok(r1.success && r1.output[0] === 14 && testCalls === 1, `testCalls=${testCalls}`);

  const r2 = eng.generate(
    "<call:test>returns the test value</call><call:magic>returns the magic value</call> add the test value and the magic value",
    { tools: { test: () => 12, magic: () => 23 } },
  );
  assert.ok(r2.success && r2.output[0] === 35);

  const r3 = eng.generate(
    "<call:gizmo>computes gizmo on x</call> compute gizmo of 10 plus 5",
    { tools: { gizmo: (x) => 3 * x + 2 } },
  );
  assert.ok(r3.success && r3.output[0] === 37);
}
console.log("9. zero-shot dynamic <call> tools (test, magic, gizmo; 0 speculative calls)  OK");

// 10. Modular stack algorithms + length generalization + natural phrasing + without '=>'
{
  const rG1 = eng.generate("gcd: 89 55 =>");
  assert.ok(rG1.success);
  assert.deepEqual(rG1.output, [1]);
  assert.equal(rG1.contextText, "gcd: 89 55 =>=1;");
  assert.ok(rG1.compactedTokens >= 120);

  if (!modelSuffix) {
    const rGNoArrow = eng.generate("gcd: 89 55");
    assert.ok(rGNoArrow.success);
    assert.deepEqual(rGNoArrow.output, [1]);
  }

  const rGNat = eng.generate("compute the greatest common divisor of 10 and 20");
  assert.ok(rGNat.success && rGNat.text.includes("The gcd is 10."));
  assert.deepEqual(rGNat.output, [10]);

  const rQ1 = eng.generate("quad: 1 -5 6 =>");
  assert.ok(rQ1.success);
  assert.deepEqual(rQ1.output, [2, 3]);

  const rQ2 = eng.generate("quad: 1 0 4 =>");
  assert.ok(rQ2.success && rQ2.faults[0] === "neg" && rQ2.text.includes("No real roots."));

  const rS3 = eng.generate("sort3: 74 12 50 =>");
  assert.ok(rS3.success);
  assert.deepEqual(rS3.output, [12, 50, 74]);

  const rCol = eng.generate("collatz: 13 =>");
  assert.ok(rCol.success);
  assert.deepEqual(rCol.output, [40, 20, 10, 5, 16, 8, 4, 2, 1]);
}
console.log("10. modular stack algorithms (gcd, gcd without '=>', quad, sort3, collatz)  OK");

// 11. Prose retention + empty prompt guard
{
  for (const p of ["the quick fox jumped over", "Once upon a time"]) {
    const rp = eng.generate(p, { maxNew: 24 });
    assert.equal(rp.error, null);
    assert.equal(rp.blocks, 0);
    assert.deepEqual(rp.output, []);
    assert.ok(!rp.text.includes("<exec>"));
  }
  const rEmpty = eng.generate("", { maxNew: 8 });
  assert.equal(rEmpty.error, null);
}
console.log("11. prose retention (0 spurious <exec>) & empty prompt guard  OK");

// 12. Ephemeral <exec> context compaction + streaming top-5 & compact events
{
  let sawCompact = false;
  let tokCount = 0;
  let finalRes = null;
  for (const ev of eng.stream("collatz: 13 =>")) {
    if (ev.type === "token") {
      tokCount++;
      assert.ok(ev.top5 && ev.top5.length >= 1 && ev.top5[0].id === ev.id);
    } else if (ev.type === "compact") {
      sawCompact = true;
      assert.ok(ev.evicted >= 150 && ev.contextPos < 60);
    } else if (ev.type === "done") {
      finalRes = ev.result;
    }
  }
  assert.ok(sawCompact && tokCount > 0 && finalRes);
  assert.ok(!finalRes.contextText.includes("<exec>") && !finalRes.contextText.includes("<i32."));
  assert.ok(finalRes.contextText.includes("=40;") && finalRes.contextText.includes("=1;"));
}
console.log("12. ephemeral <exec> compaction + stream top-5 / compact events  OK");

// 13. Web demo ES-module syntax check (docs/shared.js, docs/index.html, docs/chat.html, docs/embeddings.html)
execFileSync(process.execPath, ["--check", path.join(docsDir, "shared.js")], { stdio: ["ignore", "inherit", "inherit"] });
for (const file of ["index.html", "chat.html", "embeddings.html"]) {
  const html = fs.readFileSync(path.join(docsDir, file), "utf8");
  const m = html.match(/<script type="module">([\s\S]*?)<\/script>/);
  assert.ok(m, `missing inline module script in docs/${file}`);
  execFileSync(process.execPath, ["--input-type=module", "--check"], { input: m[1], stdio: ["pipe", "inherit", "inherit"] });
}
console.log("13. web demo ES-module syntax (docs/shared.js, index.html, chat.html, embeddings.html)  OK");

// 14. Scratchpad references: <ref> <0..7> peeks locals directly (TEXT or EXEC mode, no stack effect)
{
  const LOCAL_DIGITS = Array.from({ length: 8 }, (_, i) => 48 + i);
  const itRef = new Interpreter(tok);
  itRef.locals[0] = 12345;
  itRef.locals[2] = -7;
  assert.ok(itRef.validIds().includes(ACTION_ID["<ref>"]), "text mode must allow <ref>");
  itRef.feed(ACTION_ID["<ref>"]);
  assert.deepEqual(itRef.validIds(), LOCAL_DIGITS);
  itRef.feed("0".charCodeAt(0));
  assert.deepEqual(itRef.observations, ["=12345;"]);
  assert.deepEqual(itRef._obsKeep, [true]);
  assert.deepEqual(itRef.out, []);
  assert.deepEqual(itRef.stack, []);
  assert.equal(itRef.inExec, false);
  assert.equal(itRef.error, null);
  itRef.popObservationsMeta();
  itRef.feed(ACTION_ID["<ref>"]);
  itRef.feed("2".charCodeAt(0));
  assert.deepEqual(itRef.observations, ["=-7;"]);
  assert.equal(itRef.trace[itRef.trace.length - 1], "ref 2 -> -7");

  const itRefEx = new Interpreter(tok, null, true);
  itRefEx.stack = [99];
  itRefEx.locals[2] = -7;
  assert.ok(itRefEx.validIds().includes(ACTION_ID["<ref>"]), "exec mode must allow <ref> with empty stack");
  itRefEx.feed(ACTION_ID["<ref>"]);
  assert.deepEqual(itRefEx.validIds(), LOCAL_DIGITS);
  itRefEx.feed("2".charCodeAt(0));
  assert.deepEqual(itRefEx.observations, ["=-7;"]);
  assert.deepEqual(itRefEx._obsKeep, [true]);
  assert.deepEqual(itRefEx.stack, [99]);
  assert.deepEqual(itRefEx.out, []);
  assert.equal(itRefEx.error, null);
  itRefEx.popObservationsMeta();
  itRefEx.locals[1] = 7;
  itRefEx.feed(ACTION_ID["<ref>"]);
  itRefEx.feed("1".charCodeAt(0));
  assert.deepEqual(itRefEx.observations, ["=7;"]);
  assert.deepEqual(itRefEx.stack, [99]);

  const itRefSkip = new Interpreter(tok, null, true);
  itRefSkip.feed(ACTION_ID["<i32.const>"]);
  itRefSkip.feed("0".charCodeAt(0));
  itRefSkip.feed(ACTION_ID["<if>"]);
  assert.ok(itRefSkip.validIds().includes(ACTION_ID["<ref>"]));
  itRefSkip.feed(ACTION_ID["<ref>"]);
  assert.deepEqual(itRefSkip.validIds(), LOCAL_DIGITS);
  itRefSkip.feed("3".charCodeAt(0));
  assert.deepEqual(itRefSkip.observations, []);
  assert.equal(itRefSkip.error, null);
  assert.equal(itRefSkip.skipPending, "ref");
  assert.equal(itRefSkip.skipBuf, "3");

  // Engine-level: the trained model emits <ref> and injects the referenced local into context
  const rRecall = eng.generate("recall: 42 =>");
  assert.ok(rRecall.success && rRecall.text.includes("<ref>0"), JSON.stringify(rRecall));
  assert.deepEqual(rRecall.observations, ["=42;"]);
  assert.ok(rRecall.text.includes("It is 42."));
  const rSum = eng.generate("sum: 12 34 =>");
  assert.ok(rSum.success && rSum.text.includes("<ref>0") && rSum.text.includes("<ref>1"), JSON.stringify(rSum));
  assert.deepEqual(rSum.output, [46]);
  assert.ok(rSum.text.includes("Total is 46."));
}
console.log("14. scratchpad <ref> context peeks (TEXT/EXEC mode, no stack effect, repeated slots, skipped-branch grammar, trained model recall/sum)  OK");

// 15. 256-deep stack (MAX_STACK=256, MAX_STEPS=2048): push/fold past 400 steps, overflow mask at 256
{
  const itDeep = new Interpreter(tok, null, true);
  for (let v = 1; v <= 256; v++) {
    itDeep.feed(ACTION_ID["<i32.const>"]);
    for (const ch of String(v)) itDeep.feed(ch.charCodeAt(0));
  }
  itDeep.feed(ACTION_ID["<print>"]);
  assert.equal(itDeep.error, null);
  assert.deepEqual(itDeep.out, [256]);
  assert.equal(itDeep.stack.length, 255);
  for (let i = 0; i < 254; i++) itDeep.feed(ACTION_ID["<i32.add>"]);
  itDeep.feed(ACTION_ID["<print>"]);
  assert.equal(itDeep.error, null);
  assert.equal(itDeep.out.reduce((a, b) => a + b, 0), (256 * 257) / 2);
  assert.ok(itDeep.steps > 400);

  const itFull = new Interpreter(tok, null, true);
  itFull.stack = Array.from({ length: 256 }, (_, i) => i);
  const vf = new Set(itFull.validIds());
  assert.ok(!vf.has(ACTION_ID["<i32.const>"]) && !vf.has(ACTION_ID["<local.get>"]) && !vf.has(ACTION_ID["<dup>"]));
  assert.ok(vf.has(ACTION_ID["<i32.add>"]));
  assert.throws(() => itFull._push(1), /stack overflow/);
}
console.log("15. 256-deep stack push/fold (512 steps) & overflow mask at 256  OK");

console.log("\nAll 15 JS checks passed!");
