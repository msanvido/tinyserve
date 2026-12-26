"""Zero-shot pilot on a few public benchmarks — how far does the 988K specialist get?

    python eval_public.py            # downloads to pretrain/data/public/ (gitignored) and runs the pilots

These are *pilots*, not official leaderboard submissions: tiny-serve is prompted in its own style
(§Q: ... A:§ for word problems, §expr: ... =>§ for expressions) and has no fine-tuning on any of
these datasets. We report exact-match accuracy + how often it even emits an <exec> block.

Benchmarks
  1. GSM8K (test, 50 random items)            grade-school multi-step math word problems
  2. SVAMP (50 random items)                  simple 1-2 step arithmetic word problems
  3. BBH multistep_arithmetic_two (100 items) BIG-bench Hard: nested integer expressions  -> expr: <expr> =>
  4. BFCL v3 simple (30 random items)         Berkeley Function-Calling Leaderboard: <call:name>...</call>
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import urllib.request

from tinyserve import TinyEngine, GreedyController

CACHE = "pretrain/data/public"
URLS = {
    "gsm8k.jsonl": "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl",
    "svamp.json": "https://raw.githubusercontent.com/arkilpatel/SVAMP/main/SVAMP.json",
    "bfcl_simple.jsonl": "https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard/resolve/main/BFCL_v3_simple.json",
    "bbh_multistep_arithmetic_two.json": "https://datasets-server.huggingface.co/rows?dataset=lukaemon%2Fbbh&config=multistep_arithmetic_two&split=test&offset=0&length=100",
}


def fetch(name):
    path = os.path.join(CACHE, name)
    if not os.path.exists(path):
        os.makedirs(CACHE, exist_ok=True)
        print(f"  downloading {name} ...", flush=True)
        req = urllib.request.Request(URLS[name], headers={"User-Agent": "tinyserve-eval/1.0"})
        data = urllib.request.urlopen(req, timeout=60).read()
        open(path, "wb").write(data)
    return path


NUM_RE = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?")


def last_number(text):
    m = NUM_RE.findall(text.replace("−", "-"))
    if not m:
        return None
    try:
        s = m[-1].replace(",", "")
        return float(s)
    except ValueError:
        return None


def num_eq(pred, gold):
    if pred is None:
        return False
    return abs(pred - float(gold)) < 1e-6 * max(1.0, abs(float(gold)))


def run_word_problems(eng, items, prompt_key, gold_key, label, n=50, seed=0, max_new=200):
    rng = random.Random(seed)
    rng.shuffle(items)
    items = items[:n]
    ok = exec_ = 0
    for it in items:
        prompt = prompt_key(it)
        res = eng.generate(prompt, GreedyController(), max_new=max_new)
        exec_ += int(res.blocks > 0)
        pred = last_number(res.full_text)
        ok += int(num_eq(pred, gold_key(it)))
    print(f"  {label:<42} {ok:>3}/{len(items)} exact   (<exec> emitted on {exec_}/{len(items)} prompts)")
    return ok, len(items), exec_


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50)
    a = ap.parse_args()
    eng = TinyEngine("weights")
    tok = eng.tok
    print(f"tiny-serve zero-shot public pilots  (model {sum(p.numel() for p in eng.model.parameters()):,} params, vocab {eng.cfg.vocab_size})")

    # ---- 1. GSM8K (filter to questions that fit our 256-token context with room for an answer)
    gsm = [json.loads(l) for l in open(fetch("gsm8k.jsonl")) if l.strip()]
    gsm = [g for g in gsm if len(tok.encode("Q: " + g["question"] + " A:")) <= 140]
    run_word_problems(eng, gsm,
                      lambda g: "Q: " + g["question"] + " A:",
                      lambda g: float(g["answer"].split("####")[-1].replace(",", "").strip().strip("$")),
                      "GSM8K (test, filtered to fit 256 ctx)", n=a.n)

    # ---- 2. SVAMP
    sv = json.load(open(fetch("svamp.json")))
    sv = [s for s in sv if len(tok.encode("Q: " + s["Body"] + " " + s["Question"] + " A:")) <= 140]
    run_word_problems(eng, sv,
                      lambda s: "Q: " + s["Body"] + " " + s["Question"] + " A:",
                      lambda s: s["Answer"],
                      "SVAMP", n=a.n)

    # ---- 3. BBH multistep_arithmetic_two: feed the expression in our expr: format
    bbh = json.load(open(fetch("bbh_multistep_arithmetic_two.json")))["rows"]
    ok = exec_ = 0
    for r in bbh:
        row = r["row"]
        expr = row["input"].strip().rstrip("=").strip()
        res = eng.generate(f"expr: {expr} =>", GreedyController(), max_new=220)
        exec_ += int(res.blocks > 0)
        gold = int(row["target"])
        ok += int(res.success and res.output == [gold])
    print(f"  {'BBH multistep_arithmetic_two':<42} {ok:>3}/{len(bbh)} exact   (<exec> emitted on {exec_}/{len(bbh)} prompts)")

    # ---- 4. BFCL v3 simple: map the function declaration to <call:name>desc</call> + question
    lines = [json.loads(l) for l in open(fetch("bfcl_simple.jsonl")) if l.strip()]
    rng = random.Random(0)
    rng.shuffle(lines)
    lines = lines[:30]
    called = any_call = 0
    for e in lines:
        q = e["question"][0][0]["content"]
        fn = e["function"][0]
        name, desc = fn["name"], fn.get("description", "")
        prompt = f"<call:{name}>{desc}</call>{q}"
        res = eng.generate(prompt, GreedyController(), max_new=160, tools={name: (lambda: 0)})
        tr = " ".join(res.trace) + " " + res.full_text
        any_call += int("<call>" in res.full_text)
        called += int((("<call>" + name) in res.full_text) or (("<call:" + name) in res.full_text) or (name in " ".join(res.trace)))
    print(f"  {'BFCL v3 simple (correct tool named)':<42} {called:>3}/{len(lines)}       (any dynamic <call>: {any_call}/{len(lines)})")

    print()
    print("context: tiny-serve is a 988K-parameter, 29-action-token ISA-specialist trained on TinyStories +")
    print("synthetic templates; these are zero-shot prompts in its own style, not fine-tuned baselines.")


if __name__ == "__main__":
    main()
