#!/usr/bin/env python3
"""Public-benchmark pilots for tiny-serve (zero-shot, kept separate from the core evaluation).

    python eval_public.py            # downloads to pretrain/data/public/ (gitignored), runs the pilots,
                                     # prints a summary and rewrites PUBLIC_BENCH.md

These are *pilots*, not official leaderboard submissions: tiny-serve is a 987,392-parameter,
25-action-token ISA specialist, prompted zero-shot. Arithmetic tasks are fed in the published
lm-evaluation-harness format ("Q: What is 98 plus 45?\n\nA:" — which matches the model's own
`word` template); BFCL questions are mapped to the model's dynamic tool syntax
`<call:name>description</call> + question`; BBH expressions are fed as `expr: <expr> =>`.

Benchmarks
  1. lm-evaluation-harness arithmetic (EleutherAI/arithmetic): 2da 2ds 2dm 3da 3ds 1dc 4da 4ds 5ds
  2. GSM8K (test, filtered to fit the 256-token context) and SVAMP word problems
  3. BIG-bench Hard -> multistep_arithmetic_two (100 items)
  4. BFCL v3 simple (Berkeley Function-Calling Leaderboard, 30 random items): does it emit the right <call>?
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import random
import re
import subprocess
import urllib.request

from tinyserve import TinyEngine, GreedyController

ROOT = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(ROOT, "pretrain", "data", "public")
ARITH_BASE = "https://huggingface.co/datasets/EleutherAI/arithmetic/resolve/main/data/"
ARITH_TASKS = [  # lm-eval task name -> data file  (EleutherAI/arithmetic)
    ("arithmetic_2da", "two_digit_addition.jsonl"),
    ("arithmetic_2ds", "two_digit_subtraction.jsonl"),
    ("arithmetic_2dm", "two_digit_multiplication.jsonl"),
    ("arithmetic_3da", "three_digit_addition.jsonl"),
    ("arithmetic_3ds", "three_digit_subtraction.jsonl"),
    ("arithmetic_1dc", "single_digit_three_ops.jsonl"),
    ("arithmetic_4da", "four_digit_addition.jsonl"),
    ("arithmetic_4ds", "four_digit_subtraction.jsonl"),
    ("arithmetic_5ds", "five_digit_subtraction.jsonl"),
]
URLS = {
    "gsm8k.jsonl": "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl",
    "svamp.json": "https://raw.githubusercontent.com/arkilpatel/SVAMP/main/SVAMP.json",
    "bfcl_simple.jsonl": "https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard/resolve/main/BFCL_v3_simple.json",
    "bbh_multistep_arithmetic_two.json": "https://datasets-server.huggingface.co/rows?dataset=lukaemon%2Fbbh&config=multistep_arithmetic_two&split=test&offset=0&length=100",
}


def fetch(name_or_url, fname=None):
    """download to CACHE (with cache hit) -> path"""
    if fname is None:
        fname = name_or_url
        url = URLS[name_or_url]
    else:
        url = name_or_url
    path = os.path.join(CACHE, fname)
    if not os.path.exists(path):
        os.makedirs(CACHE, exist_ok=True)
        print(f"  downloading {fname} ...", flush=True)
        req = urllib.request.Request(url, headers={"User-Agent": "tinyserve-eval/1.0"})
        open(path, "wb").write(urllib.request.urlopen(req, timeout=90).read())
    return path


NUM_RE = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?")


def last_number(text):
    m = NUM_RE.findall(text.replace("−", "-"))
    if not m:
        return None
    try:
        return float(m[-1].replace(",", ""))
    except ValueError:
        return None


def num_eq(pred, gold):
    if pred is None:
        return False
    return abs(pred - float(gold)) < 1e-6 * max(1.0, abs(float(gold)))


def meta_line(weights_dir: str = "weights"):
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    except Exception:
        sha = "unknown"
    now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    wpath = os.path.join(ROOT, weights_dir, "fc.pt")
    wsha = hashlib.sha256(open(wpath, "rb").read()).hexdigest()[:16] if os.path.exists(wpath) else "?"
    return now, sha, wsha


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50, help="items per arithmetic task / word-problem set")
    ap.add_argument("--weights", default="weights", help="checkpoint directory (default: weights)")
    ap.add_argument("--out", default="PUBLIC_BENCH.md", help="markdown output path")
    a = ap.parse_args()
    eng = TinyEngine(a.weights)
    tok = eng.tok
    nparams = sum(p.numel() for p in eng.model.parameters())
    print(f"tiny-serve public benchmark pilots  (model {nparams:,} params, vocab {eng.cfg.vocab_size})")

    rows = {}            # section -> list of (name, n, ok, exec)

    # ---------- 1. arithmetic (EleutherAI/arithmetic, lm-eval harness format)
    print("\n1) arithmetic — lm-evaluation-harness tasks (EleutherAI/arithmetic, zero-shot)")
    arith = []
    for task, fname in ARITH_TASKS:
        path = fetch(ARITH_BASE + fname, fname)
        items = [json.loads(l) for l in open(path) if l.strip()]
        rng = random.Random(0)
        rng.shuffle(items)
        items = items[:a.n]
        ok = exec_ = 0
        for it in items:
            res = eng.generate(it["context"], GreedyController(), max_new=100)
            exec_ += int(res.blocks > 0)
            pred = float(res.output[-1]) if res.output else last_number(res.full_text)
            ok += int(num_eq(pred, float(it["completion"].strip())))
        arith.append((task, fname, len(items), ok, exec_))
        print(f"   {task:<15} {ok:>3}/{len(items)} exact   (<exec> on {exec_}/{len(items)})   [{fname}]")
    rows["arith"] = arith

    # ---------- 2. word problems
    print("\n2) word problems (zero-shot, prompts in the model's Q:/A: style)")
    gsm = [json.loads(l) for l in open(fetch("gsm8k.jsonl")) if l.strip()]
    gsm = [g for g in gsm if len(tok.encode("Q: " + g["question"] + " A:")) <= 140]
    rng = random.Random(0); rng.shuffle(gsm); gsmp = gsm[:a.n]
    ok = exec_ = 0
    for g in gsmp:
        res = eng.generate("Q: " + g["question"] + " A:", GreedyController(), max_new=200)
        exec_ += int(res.blocks > 0)
        gold = float(g["answer"].split("####")[-1].replace(",", "").strip().strip("$"))
        pred = float(res.output[-1]) if res.output else last_number(res.full_text)
        ok += int(num_eq(pred, gold))
    print(f"   GSM8K            {ok:>3}/{len(gsmp)} exact   (<exec> on {exec_}/{len(gsmp)})")
    word = [("GSM8K", len(gsmp), ok, exec_)]

    sv = json.load(open(fetch("svamp.json")))
    sv = [s for s in sv if len(tok.encode("Q: " + s["Body"] + " " + s["Question"] + " A:")) <= 140]
    rng = random.Random(0); rng.shuffle(sv); svp = sv[:a.n]
    ok = exec_ = 0
    for s in svp:
        res = eng.generate("Q: " + s["Body"] + " " + s["Question"] + " A:", GreedyController(), max_new=200)
        exec_ += int(res.blocks > 0)
        pred = float(res.output[-1]) if res.output else last_number(res.full_text)
        ok += int(num_eq(pred, float(s["Answer"])))
    print(f"   SVAMP            {ok:>3}/{len(svp)} exact   (<exec> on {exec_}/{len(svp)})")
    word.append(("SVAMP", len(svp), ok, exec_))

    # ---------- 3. BIG-bench Hard -> multistep_arithmetic_two (expr: format)
    bbh = json.load(open(fetch("bbh_multistep_arithmetic_two.json")))["rows"]
    ok = exec_ = 0
    for r in bbh:
        row = r["row"]
        expr = row["input"].strip().rstrip("=").strip()
        res = eng.generate(f"expr: {expr} =>", GreedyController(), max_new=220)
        exec_ += int(res.blocks > 0)
        ok += int(res.success and res.output == [int(row["target"])])
    print(f"   BBH multistep_arithmetic_two  {ok:>3}/{len(bbh)} exact   (<exec> on {exec_}/{len(bbh)})   [expr: <expr> =>]")
    word.append(("BBH multistep_arithmetic_two", len(bbh), ok, exec_))
    rows["word"] = word

    # ---------- 4. BFCL v3 simple -> dynamic <call:name> syntax
    lines = [json.loads(l) for l in open(fetch("bfcl_simple.jsonl")) if l.strip()]
    rng = random.Random(0); rng.shuffle(lines)
    lines = lines[:30]
    called = anyc = 0
    for e in lines:
        q = e["question"][0][0]["content"]
        fn = e["function"][0]
        name, desc = fn["name"], fn.get("description", "")
        prompt = f"<call:{name}>{desc}</call>{q}"
        res = eng.generate(prompt, GreedyController(), max_new=160, tools={name: (lambda: 0)})
        anyc += int("<call>" in res.full_text)
        called += int(("<call>" + name) in res.full_text or ("<call:" + name) in res.full_text or name in " ".join(res.trace))
    print(f"\n3) BFCL v3 simple: correct tool named {called}/{len(lines)}   (any dynamic <call>: {anyc}/{len(lines)})")
    rows["bfcl"] = [("BFCL v3 simple", len(lines), called, anyc)]

    # ---------- write PUBLIC_BENCH.md
    now, sha, wsha = meta_line(a.weights)
    L = []
    L.append("# tiny-serve — public benchmark pilots")
    L.append("")
    L.append("*Auto-generated by [`eval_public.py`](eval_public.py) — kept separate from the core evaluation in "
             "[`EVALUATION.md`](EVALUATION.md) / [`REPORT.md`](REPORT.md). Do not edit by hand.*")
    L.append("")
    L.append(f"*Generated: {now} · code version `{sha}` · model `{a.weights}/fc.pt` sha256 `{wsha}…` · "
             f"{nparams:,} params · vocab {eng.cfg.vocab_size} · prompt format zero-shot*")
    L.append("")
    L.append("**Scope.** These are zero-shot pilots on public datasets, not official leaderboard submissions. "
             "Arithmetic tasks use the published lm-evaluation-harness prompt format "
             "(`Q: What is 98 plus 45?` then a blank line then `A:`, the published lm-eval layout, which matches the model's own `word` template); "
             "BFCL maps the function declaration to tiny-serve's dynamic tool syntax "
             "(`<call:name>description</call>` + question); BBH expressions are fed in the "
             "model's `expr: <expr> =>` format. No fine-tuning on any of these datasets.")
    L.append("")
    L.append("## 1. Arithmetic — lm-evaluation-harness `arithmetic` tasks (EleutherAI/arithmetic)")
    L.append("")
    L.append("| task | data file | n | exact match | <exec> emitted |")
    L.append("|---|---|---:|---:|---:|")
    for task, fname, n, ok, ex in arith:
        L.append(f"| {task} | `{fname}` | {n} | **{ok}/{n}** | {ex}/{n} |")
    L.append("")
    L.append("Note: 4da / 4ds / 5ds operands have 4–5 digits — within the ISA's 5-digit "
             "`<i32.const>` immediate limit (0..99999) and covered by the `word` template, but long "
             "constant copying/emission is harder for the 987K model, so accuracy is partial.")
    L.append("")
    L.append("## 2. Word problems & BIG-bench Hard")
    L.append("")
    L.append("| benchmark | n | exact match | <exec> emitted |")
    L.append("|---|---:|---:|---:|")
    for name, n, ok, ex in word:
        L.append(f"| {name} | {n} | **{ok}/{n}** | {ex}/{n} |")
    L.append("")
    L.append("## 3. Function calling — BFCL v3 simple")
    L.append("")
    L.append("| benchmark | n | correct tool named via <call> | any dynamic <call> |")
    L.append("|---|---:|---:|---:|")
    for name, n, called, anyc in rows["bfcl"]:
        L.append(f"| {name} | {n} | **{called}/{n}** | {anyc}/{n} |")
    L.append("")
    L.append("**How to regenerate:** `python eval_public.py` (downloads the public data into "
             "`pretrain/data/public/`, gitignored; ~1 min).")
    L.append("")
    md = "\n".join(L).split("`")
    bt = chr(96)
    md = bt.join(md)
    open(os.path.join(ROOT, a.out), "w").write(md)
    print(f"\nwrote PUBLIC_BENCH.md ({len(md)} chars)")


if __name__ == "__main__":
    main()
