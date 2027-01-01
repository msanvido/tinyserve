#!/usr/bin/env python3
"""Single-pass greedy evaluation for 50M checkpoints (no verifier, no ensemble, no best-of-N).

Criteria match /tmp/eval_clean_sft2.py and bench.py exactly so numbers are directly comparable
to our 10.5M clean-lineage results. Uses local bundled benchmark files when present.
"""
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
from tinyllmvm.tasks import FAMILIES, make_task, _gen_ast  # noqa: E402
from tinyllmvm.isa import ACTION_ID as A  # noqa: E402
from tinyllmvm.model import Config, Transformer  # noqa: E402
from tinyllmvm.tokenizer import BPETokenizer  # noqa: E402
from tinyllmvm import TinyEngine  # noqa: E402
from optionb_words import make_optionb_eval_items  # noqa: E402
from optionb_paraphrases import make_para_eval_items  # noqa: E402

NUM_RE = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?")
UNIT_SMALL = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 24, 60, 100}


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


def _find_data_file(name: str, cache_dir: str, url: str) -> str:
    candidates = [
        os.path.join(ROOT, "data", name),
        os.path.join(ROOT, "pretrain", "data", "public", name),
        os.path.join("/root/code/data", name),
        os.path.join(cache_dir, name),
    ]
    for p in candidates:
        if os.path.exists(p) and os.path.getsize(p) > 100:
            return p
    os.makedirs(cache_dir, exist_ok=True)
    dst = os.path.join(cache_dir, name)
    import urllib.request
    urllib.request.urlretrieve(url, dst)
    return dst


def eval_one_ckpt(ckpt_path: str, quick: bool = True, seed: int = 555, cache_dir: str = "/vol/eval_cache") -> dict:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    eng = load_engine_on(ckpt_path, device)
    tok = eng.tok
    out = {}

    # 1. Option B splits (primary benchmark; non-memorization: held-out phrasing variant 5)
    n_id = 150 if quick else 500
    n_op = 200 if quick else 500
    n_os = 0 if quick else 500
    for sp, n in (("id_template", n_id), ("ood_phrasing", n_op), ("ood_schema", n_os)):
        if n <= 0:
            continue
        items = make_optionb_eval_items(tok, sp, n=n, seed=seed)
        ok = 0
        for it in items:
            res = eng.generate(it["prompt"], GreedyController(), max_new=240)
            pred = res.output[-1] if res.output else None
            ok += int(pred is not None and abs(pred - it["gold"]) < 1e-6)
        out[f"optb_{sp}"] = {"ok": ok, "n": len(items), "pct": round(100 * ok / len(items), 2)}

    n_pb = 150 if quick else 500
    pb_items = make_para_eval_items(tok, n=n_pb, seed=seed)
    pok = 0
    for it in pb_items:
        res = eng.generate(it["prompt"], GreedyController(), max_new=240)
        pred = res.output[-1] if res.output else None
        pok += int(pred is not None and abs(pred - it["gold"]) < 1e-6)
    out["optb_ood_phrasing_b"] = {"ok": pok, "n": len(pb_items), "pct": round(100 * pok / len(pb_items), 2)}

    # 2. GSM8K (full 1319 in full mode; 120 random in quick mode) + invented constant diagnostics
    gsm_path = _find_data_file(
        "gsm8k.jsonl", cache_dir,
        "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl",
    )
    gsm_all = [json.loads(l) for l in open(gsm_path) if l.strip()]
    if quick:
        idx = list(range(len(gsm_all)))
        random.Random(0).shuffle(idx)
        gsm = [gsm_all[i] for i in idx[:120]]
    else:
        gsm = gsm_all
    gok = hallu = no_exec = 0
    for g in gsm:
        res = eng.generate("Q: " + g["question"] + " A:", GreedyController(), max_new=240)
        gold = float(g["answer"].split("####")[-1].replace(",", "").strip().lstrip("$"))
        pred = float(res.output[-1]) if res.output else last_number(res.full_text)
        gok += int(pred is not None and abs(pred - gold) < 1e-6)
        if res.blocks == 0:
            no_exec += 1
        c_vals = []
        ids = res.new_ids
        j = 0
        while j < len(ids):
            if ids[j] == A["<i32.const>"]:
                s = ""
                j += 1
                while j < len(ids) and 48 <= ids[j] <= 57 and len(s) < 5:
                    s += chr(ids[j])
                    j += 1
                if s:
                    c_vals.append(int(s))
            else:
                j += 1
        pnums = set()
        for tokn in NUM_RE.findall(g["question"]):
            v = float(tokn.replace(",", ""))
            if abs(v - round(v)) < 1e-6:
                pnums.add(abs(int(round(v))))
        if c_vals and any(c not in (UNIT_SMALL | pnums) for c in c_vals):
            hallu += 1
    out["gsm8k"] = {"ok": gok, "n": len(gsm), "pct": round(100 * gok / len(gsm), 2),
                    "hallu_const_pct": round(100 * hallu / len(gsm), 1),
                    "no_exec_pct": round(100 * no_exec / len(gsm), 1)}

    # 3. SVAMP (80 quick / 200 full)
    sv_path = _find_data_file("svamp.json", cache_dir, "https://raw.githubusercontent.com/arkilpatel/SVAMP/main/SVAMP.json")
    sv_all = json.load(open(sv_path))
    sidx = list(range(len(sv_all)))
    random.Random(0).shuffle(sidx)
    sidx = sidx[: (80 if quick else 200)]
    sok = 0
    for i in sidx:
        s = sv_all[i]
        res = eng.generate("Q: " + s["Body"] + " " + s["Question"] + " A:", GreedyController(), max_new=240)
        pred = float(res.output[-1]) if res.output else last_number(res.full_text)
        sok += int(pred is not None and abs(pred - float(s["Answer"])) < 1e-6)
    out["svamp"] = {"ok": sok, "n": len(sidx), "pct": round(100 * sok / len(sidx), 2)}

    # 4. BBH multistep arithmetic (40 quick / 100 full)
    bbh_path = _find_data_file(
        "bbh_multistep_arithmetic_two.json", cache_dir,
        "https://datasets-server.huggingface.co/rows?dataset=lukaemon%2Fbbh&config=multistep_arithmetic_two&split=test&offset=0&length=100",
    )
    bbh = json.load(open(bbh_path))["rows"]
    nb = 40 if quick else len(bbh)
    bok = 0
    for r in bbh[:nb]:
        row = r["row"]
        expr = row["input"].strip().rstrip("=").strip()
        res = eng.generate(f"expr: {expr} =>", GreedyController(), max_new=220)
        bok += int(res.success and res.output == [int(row["target"])])
    out["bbh"] = {"ok": bok, "n": nb, "pct": round(100 * bok / nb, 2)}

    # 5. BFCL simple (20 quick / 30 full) — same criteria as eval_clean_sft2.py
    bfcl_path = _find_data_file(
        "bfcl_simple.jsonl", cache_dir,
        "https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard/resolve/main/BFCL_v3_simple.json",
    )
    bfcl_all = [json.loads(l) for l in open(bfcl_path) if l.strip()]
    rbf = random.Random(0)
    rbf.shuffle(bfcl_all)
    nbf = 20 if quick else 30
    bfcl = bfcl_all[:nbf]
    cok = 0
    for e in bfcl:
        q = e["question"][0][0]["content"]
        fn = e["function"][0]
        name, desc = fn["name"], fn.get("description", "")
        res = eng.generate(f"<call:{name}>{desc}</call>{q}", GreedyController(), max_new=160, tools={name: (lambda: 0)})
        cok += int(("<call>" + name) in res.full_text or name in " ".join(res.trace))
    out["bfcl"] = {"ok": cok, "n": nbf, "pct": round(100 * cok / nbf, 2)}

    # 6. Full-only extras: AST 100 and core ID 260
    if not quick:
        rng_ast = random.Random(12345)
        ast_items = []
        for i in range(100):
            d = [1, 2, 3, 4, 5][i % 5]
            node = _gen_ast(tok, rng_ast, depth=d, budget=rng_ast.randint(max(2, d), min(8, d + 4)),
                            split="train", top_level=True, tight_prob=0.0)
            ast_items.append((node["txt"], node["val"]))
        aok = 0
        for txt, val in ast_items:
            res = eng.generate(f"expr: {txt} =>", GreedyController(), max_new=240)
            aok += int(res.success and res.output == [val])
        out["ast"] = {"ok": aok, "n": len(ast_items), "pct": round(100 * aok / len(ast_items), 2)}

        rng = random.Random(777)
        tasks = [make_task(tok, rng, fam=fam, split="train") for fam in FAMILIES for _ in range(20)]
        ok = sum(int(check_task(eng.generate(t["prompt"], GreedyController(), max_new=128, tools=t.get("tools")), t))
                 for t in tasks)
        out["core_id_260"] = {"ok": ok, "n": len(tasks), "pct": round(100 * ok / len(tasks), 2)}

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
        files = ["fc.pt"] + files
    else:
        files = [f.strip() for f in args.ckpts.split(",") if f.strip()]

    out_p = args.out_json or os.path.join(args.ckpt_dir, f"eval_seed{args.seed}_q{args.quick}.json")
    results = {}
    if os.path.exists(out_p):
        try:
            results = json.load(open(out_p))
        except Exception:
            results = {}

    for f in files:
        p = os.path.join(args.ckpt_dir, f)
        if not os.path.exists(p):
            print("skip missing", p, flush=True)
            continue
        t0 = time.time()
        r = eval_one_ckpt(p, quick=bool(args.quick), seed=args.seed)
        r["time_s"] = round(time.time() - t0, 1)
        results[f] = r
        # Write incrementally after every checkpoint so partial results are never lost.
        with open(out_p, "w") as fh:
            json.dump(results, fh, indent=2)
        print(f"\n=== {f} (seed={args.seed}, quick={args.quick}, {r['time_s']}s) ===", flush=True)
        for k, v in r.items():
            if isinstance(v, dict):
                print(f"  {k:<18} {v['ok']:>4}/{v['n']:<4} ({v['pct']}%)", flush=True)

    print("Saved results ->", out_p, flush=True)


if __name__ == "__main__":
    main()
