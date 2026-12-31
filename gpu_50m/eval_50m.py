#!/usr/bin/env python3
"""Single-pass greedy evaluation for 50M checkpoints (no verifier, no ensemble, no best-of-N)."""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "gpu_50m"))

import torch  # noqa: E402
from tinyllmvm import GreedyController  # noqa: E402
from tinyllmvm.tasks import FAMILIES, make_task, make_ood_expr_tasks  # noqa: E402
from tinyllmvm.algos import make_algo_task  # noqa: E402
from tinyllmvm.isa import Interpreter  # noqa: E402
from tinyllmvm.model import Config, Transformer  # noqa: E402
from tinyllmvm.tokenizer import BPETokenizer  # noqa: E402
from tinyllmvm import TinyEngine  # noqa: E402
from optionb_words import make_optionb_eval_items  # noqa: E402

NUM_RE = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?")


def last_number(text: str):
    m = NUM_RE.findall(text.replace("−", "-"))
    return float(m[-1].replace(",", "")) if m else None


def load_engine_on(ckpt_path: str, device: str = "cuda"):
    wdir = os.path.dirname(ckpt_path)
    eng = TinyEngine.__new__(TinyEngine)
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    eng.cfg = Config(**{k: v for k, v in ck["config"].items() if k in Config.__dataclass_fields__})
    eng.model = Transformer(eng.cfg).to(device)
    eng.model.load_state_dict(ck["model"])
    eng.model.eval()
    for p in eng.model.parameters():
        p.requires_grad_(False)
    eng.tok = BPETokenizer.load(os.path.join(wdir, "tokenizer.json"))
    eng.device = torch.device(device)
    eng.tools = None
    eng.compact_exec = bool(ck.get("compact_exec", True))
    eng.interp = None
    eng.H = eng.cfg.n_heads
    eng.D = eng.cfg.d_model // eng.H
    eng.cost = 0
    eng.calls = 0
    return eng


def check_task(res, t) -> bool:
    if not res.success or res.output != t["target"] or res.faults != t["faults"]:
        return False
    if t.get("expect_text") and t["expect_text"] not in res.text:
        return False
    if t.get("expect_obs") and any(o not in res.observations for o in t["expect_obs"]):
        return False
    return True


def eval_one_ckpt(ckpt_path: str, quick: bool = True, seed: int = 555, cache_dir: str = "/vol/eval_cache"):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    eng = load_engine_on(ckpt_path, device)
    tok = eng.tok
    out = {}

    # 1. Option B splits (primary target benchmark)
    n_opt = 200 if quick else 500
    for sp in ("id_template", "ood_phrasing", "ood_schema"):
        items = make_optionb_eval_items(tok, sp, n=n_opt, seed=seed)
        ok = 0
        for it in items:
            res = eng.generate(it["prompt"], GreedyController(), max_new=240)
            pred = res.output[-1] if res.output else None
            ok += int(pred is not None and abs(pred - it["gold"]) < 1e-6)
        out[f"optb_{sp}"] = {"ok": ok, "n": len(items), "pct": round(100 * ok / len(items), 2)}

    # 2. Full GSM8K (all 1319 in full mode, or 400 quick)
    os.makedirs(cache_dir, exist_ok=True)
    gsm_path = os.path.join(cache_dir, "gsm8k_test.jsonl")
    if not os.path.exists(gsm_path):
        import urllib.request
        urllib.request.urlretrieve("https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl", gsm_path)
    gsm = [json.loads(l) for l in open(gsm_path) if l.strip()]
    if quick:
        random.Random(0).shuffle(gsm)
        gsm = gsm[:300]
    gok_vm = gok_fb = 0
    for g in gsm:
        gold = float(g["answer"].split("####")[-1].replace(",", "").strip().lstrip("$"))
        res = eng.generate("Q: " + g["question"] + " A:", GreedyController(), max_new=240)
        pvm = res.output[-1] if res.output else None
        pfb = pvm if pvm is not None else last_number(res.full_text)
        gok_vm += int(pvm is not None and abs(pvm - gold) < 1e-6)
        gok_fb += int(pfb is not None and abs(pfb - gold) < 1e-6)
    out["gsm8k_vm"] = {"ok": gok_vm, "n": len(gsm), "pct": round(100 * gok_vm / len(gsm), 2)}
    out["gsm8k_textfb"] = {"ok": gok_fb, "n": len(gsm), "pct": round(100 * gok_fb / len(gsm), 2)}

    # 3. SVAMP (200)
    sv_path = os.path.join(cache_dir, "svamp.json")
    if not os.path.exists(sv_path):
        import urllib.request
        urllib.request.urlretrieve("https://raw.githubusercontent.com/arkilpatel/SVAMP/main/SVAMP.json", sv_path)
    sv = json.load(open(sv_path))
    random.Random(0).shuffle(sv)
    sok = 0
    ns = 200 if quick else 400
    for s in sv[:ns]:
        res = eng.generate("Q: " + s["Body"] + " " + s["Question"] + " A:", GreedyController(), max_new=240)
        pred = float(res.output[-1]) if res.output else last_number(res.full_text)
        sok += int(pred is not None and abs(pred - float(s["Answer"])) < 1e-6)
    out["svamp"] = {"ok": sok, "n": ns, "pct": round(100 * sok / ns, 2)}

    # 4. Core ID 260 (greedy, bench.py criteria) — full mode only to keep quick sweep fast
    if not quick:
        rng = random.Random(777)
        tasks = [make_task(tok, rng, fam=fam, split="train") for fam in FAMILIES for _ in range(20)]
        ok = sum(int(check_task(eng.generate(t["prompt"], GreedyController(), max_new=128, tools=t.get("tools")), t)) for t in tasks)
        out["core_id_260"] = {"ok": ok, "n": len(tasks), "pct": round(100 * ok / len(tasks), 2)}

    # 5. BBH (50 quick / 100 full) & BFCL (30)
    import urllib.request
    bbh_p = os.path.join(cache_dir, "bbh.json")
    if not os.path.exists(bbh_p):
        urllib.request.urlretrieve("https://datasets-server.huggingface.co/rows?dataset=lukaemon%2Fbbh&config=multistep_arithmetic_two&split=test&offset=0&length=100", bbh_p)
    bbh = json.load(open(bbh_p))["rows"]
    bok = 0
    nb = 50 if quick else len(bbh)
    for r in bbh[:nb]:
        row = r["row"]
        expr = row["input"].strip().rstrip("=").strip()
        res = eng.generate(f"expr: {expr} =>", GreedyController(), max_new=220)
        bok += int(res.success and res.output == [int(row["target"])])
    out["bbh"] = {"ok": bok, "n": nb, "pct": round(100 * bok / nb, 2)}

    bfcl_p = os.path.join(cache_dir, "bfcl.jsonl")
    if not os.path.exists(bfcl_p):
        urllib.request.urlretrieve("https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard/resolve/main/BFCL_v3_simple.json", bfcl_p)
    bfcl = [json.loads(l) for l in open(bfcl_p) if l.strip()]
    rbf = random.Random(0)
    rbf.shuffle(bfcl)
    cok = 0
    for e in bfcl[:30]:
        q = e["question"][0][0]["content"]
        fn = e["function"][0]
        name, desc = fn["name"], fn.get("description", "")
        res = eng.generate(f"<call:{name}>{desc}</call>{q}", GreedyController(), max_new=160, tools={name: (lambda: 0)})
        cok += int(("<call>" + name) in res.full_text or name in " ".join(res.trace))
    out["bfcl"] = {"ok": cok, "n": 30, "pct": round(100 * cok / 30, 2)}

    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", default="/vol/sft_work")
    ap.add_argument("--ckpts", default="fc.pt", help="comma-separated checkpoint filenames, or 'auto'")
    ap.add_argument("--quick", type=int, default=1)
    ap.add_argument("--seed", type=int, default=555)
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    if args.ckpts == "auto":
        files = sorted(f for f in os.listdir(args.ckpt_dir) if f.startswith("fc_step") and f.endswith(".pt"))
        files = [f"fc.pt"] + files
    else:
        files = args.ckpts.split(",")

    results = {}
    for f in files:
        p = os.path.join(args.ckpt_dir, f)
        if not os.path.exists(p):
            continue
        t0 = time.time()
        r = eval_one_ckpt(p, quick=bool(args.quick), seed=args.seed)
        r["time_s"] = round(time.time() - t0, 1)
        results[f] = r
        print(f"\n=== {f} (seed={args.seed}, quick={args.quick}, {r['time_s']}s) ===", flush=True)
        for k, v in r.items():
            if isinstance(v, dict):
                print(f"  {k:<18} {v['ok']:>4}/{v['n']:<4} ({v['pct']}%)", flush=True)

    out_p = args.out_json or os.path.join(args.ckpt_dir, f"eval_seed{args.seed}_q{args.quick}.json")
    with open(out_p, "w") as f:
        json.dump(results, f, indent=2)
    print("Saved results ->", out_p, flush=True)


if __name__ == "__main__":
    main()
