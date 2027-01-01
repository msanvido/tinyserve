#!/usr/bin/env python3
"""Evaluation for float-ISA (1062-vocab) checkpoints: dev GSM8K-train holdout + full seed=999 test."""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "gpu_50m"))

from tinyllmvm import GreedyController  # noqa: E402
from eval_50m import load_engine_on, eval_one_ckpt, _find_data_file  # noqa: E402
from optionb_words import make_optionb_eval_items  # noqa: E402
from optionb_paraphrases import make_para_eval_items  # noqa: E402


def eval_gsm_train_holdout(eng, n_items: int = 300, offset: int = 7000) -> dict:
    path = _find_data_file("gsm8k_train.jsonl", "/vol/eval_cache",
                           "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/train.jsonl")
    rows = [json.loads(l) for l in open(path) if l.strip()]
    sl = rows[offset:offset + n_items]
    ok = 0
    for g in sl:
        gold = float(g["answer"].split("####")[-1].replace(",", "").strip().lstrip("$"))
        r = eng.generate("Q: " + g["question"] + " A:", GreedyController(), max_new=240)
        pred = r.output[-1] if r.output else None
        ok += int(pred is not None and abs(float(pred) - gold) < 1e-6)
    return {"ok": ok, "n": len(sl), "pct": round(100 * ok / max(1, len(sl)), 2)}


def eval_optionb_op(eng, n_items: int = 120, seed: int = 555) -> dict:
    items = make_optionb_eval_items(eng.tok, "ood_phrasing", n=n_items, seed=seed)
    ok = 0
    for it in items:
        r = eng.generate(it["prompt"], GreedyController(), max_new=240)
        pred = r.output[-1] if r.output else None
        ok += int(pred is not None and abs(float(pred) - it["gold"]) < 1e-6)
    return {"ok": ok, "n": len(items), "pct": round(100 * ok / len(items), 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--ckpts", required=True)
    ap.add_argument("--mode", choices=["dev", "test"], default="dev")
    ap.add_argument("--seed", type=int, default=999)
    ap.add_argument("--out-json", default="/tmp/eval_f32_out.json")
    args = ap.parse_args()

    results = {}
    for fname in [c.strip() for c in args.ckpts.split(",") if c.strip()]:
        p = os.path.join(args.ckpt_dir, fname)
        if not os.path.exists(p):
            print("skip missing", p, flush=True)
            continue
        if args.mode == "test":
            r = eval_one_ckpt(p, quick=False, seed=args.seed)
            # Also include train-holdout for reference alongside test
            eng = load_engine_on(p, "cuda" if __import__("torch").cuda.is_available() else "cpu")
            r["gsm_train_holdout"] = eval_gsm_train_holdout(eng, 400)
        else:
            eng = load_engine_on(p, "cuda" if __import__("torch").cuda.is_available() else "cpu")
            gh = eval_gsm_train_holdout(eng, 300, offset=7000)
            op = eval_optionb_op(eng, 120, seed=555)
            idt_items = make_optionb_eval_items(eng.tok, "id_template", n=120, seed=555)
            iok = sum(1 for it in idt_items if (lambda r: r.output and abs(float(r.output[-1]) - it["gold"]) < 1e-6)(eng.generate(it["prompt"], GreedyController(), max_new=240)))
            r = {
                "gsm_holdout": gh,
                "optb_ood_phrasing": op,
                "optb_id_template": {"ok": iok, "n": len(idt_items), "pct": round(100 * iok / len(idt_items), 2)},
                "dev_score": round(gh["pct"] + 0.5 * op["pct"], 2),
            }
        results[fname] = r
        print(f"=== {fname} (mode={args.mode}, seed={args.seed}) ===", flush=True)
        for k, v in r.items():
            if isinstance(v, dict):
                print(f"  {k:<22} {v['ok']:>4}/{v['n']:<4} ({v['pct']}%)", flush=True)
        if "dev_score" in r:
            print(f"  dev_score              {r['dev_score']}", flush=True)

    with open(args.out_json, "w") as f:
        json.dump(results, f)
    print("Saved", args.out_json, flush=True)


if __name__ == "__main__":
    main()
