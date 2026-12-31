#!/usr/bin/env python3
"""Single-lineage Grounding RFT-SFT on the 10.5M model.

Parent checkpoint in -> candidate rollouts from that model -> keep traces whose VM output equals
exact gold AND pass operand-provenance check -> SFT (cross-entropy gradient updates) from the same
parent checkpoint. Pure gradient descent; no weight averaging, no verifier at inference.

Usage:
  python scripts/rft_grounding.py --stage all --out-dir weights_10m_rft --threads 6
  # dry run:
  python scripts/rft_grounding.py --stage all --scale 0.02 --steps 8 --out-dir /tmp/rft_dry --threads 4
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import random
import re
import shutil
import sys
import time

MAIN_ROOT = "/Users/marco/src/tinyserve"
WORK_ROOT = "/Users/marco/src/tinyserve-rl"
sys.path.insert(0, os.path.join(WORK_ROOT, "scripts"))
sys.path.insert(0, WORK_ROOT)
sys.path.insert(0, MAIN_ROOT)  # index 0: main tinyllmvm package wins

import torch  # noqa: E402
from tinyllmvm.model import Config, Transformer  # noqa: E402
from tinyllmvm.isa import ACTION_ID as A, ACTION_NAMES, BASE  # noqa: E402
from tinyllmvm.tasks import make_dataset, make_task, _make_multistep4  # noqa: E402
from tinyllmvm.algos import make_algo_task, _AlgoBuilder, ALGO_FAMILIES  # noqa: E402
from tinyllmvm.ramtasks import make_ram_task  # noqa: E402
from tinyllmvm.wordmath import make_wordmath_task  # noqa: E402
import tinyllmvm as _main_pkg  # noqa: E402  (main tinyllmvm package loaded into sys.modules)


def _load_mod(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# register worktree submodules inside main's tinyllmvm namespace
rt_mod = _load_mod("tinyllmvm.rl_tasks", os.path.join(WORK_ROOT, "tinyllmvm", "rl_tasks.py"))
rl_vm_mod = _load_mod("rl_vm_work_rft", os.path.join(WORK_ROOT, "scripts", "rl_vm.py"))
train_mod = _load_mod("main_train_for_rft", os.path.join(MAIN_ROOT, "train.py"))
ast_sft_mod = _load_mod("tinyllmvm.ast_sft", os.path.join(WORK_ROOT, "tinyllmvm", "ast_sft.py"))

make_rl_task = rt_mod.make_rl_task
score_rollout = rt_mod.score_rollout
RecordingController = rl_vm_mod.RecordingController
run_rollout = rl_vm_mod.run_rollout
make_engine = rl_vm_mod.make_engine

NUM_RE = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?")
# small structural constants allowed even if absent from prompt text (counts, halves, unit rates)
UNIT_SMALL_CONSTS = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 24, 60, 100}
EX_ID, IF_ID, END_ID = A["<exec>"], A["<if>"], A["<end>"]


def emitted_consts_from_policy(ids: list[int], mask: list[int]) -> list[int]:
    vals = []
    j = 0
    n = len(ids)
    while j < n:
        if mask[j] == 1 and ids[j] == A["<i32.const>"]:
            s = ""
            j += 1
            while j < n and mask[j] == 1 and 48 <= ids[j] <= 57 and len(s) < 5:
                s += chr(ids[j])
                j += 1
            if s:
                vals.append(int(s))
        else:
            j += 1
    return vals


def prompt_numbers(prompt: str) -> set[int]:
    nums = set()
    for tok in NUM_RE.findall(prompt):
        v = float(tok.replace(",", ""))
        if abs(v - round(v)) < 1e-6:
            nums.add(int(round(v)))
    return nums


def provenance_clean(ids: list[int], mask: list[int], prompt: str, obs_texts: list[str]) -> tuple[bool, float]:
    """Grounded if <i32.const> values come from prompt numbers, prior VM observations (=v;), or unit smalls."""
    consts = emitted_consts_from_policy(ids, mask)
    if not consts:
        return False, 0.0
    pnums = prompt_numbers(prompt)
    pnums_pos = {abs(v) for v in pnums}
    obs_vals = set()
    for t in obs_texts or []:
        if t.startswith("=") and not t.startswith("=ERR"):
            for num in NUM_RE.findall(t):
                v = float(num.replace(",", ""))
                if abs(v - round(v)) < 1e-6:
                    obs_vals.add(abs(int(round(v))))
    unit_set = UNIT_SMALL_CONSTS
    allowed = unit_set | pnums | {abs(v) for v in pnums} | obs_vals
    bad = [c for c in consts if c not in allowed]
    # fraction of non-unit constants directly grounded in prompt or observations
    non_unit = [c for c in consts if c not in unit_set]
    grounded_non_unit = sum(1 for c in non_unit if c in (pnums_pos | obs_vals)) / max(1, len(non_unit))
    return (len(bad) == 0), grounded_non_unit


def make_sft_from_rollout(r: dict, prompt: str, fam: str) -> dict:
    ids = list(r["full_ids"])
    mask = list(r["loss_mask"])
    return {
        "fam": fam, "prompt": prompt, "target": r["result"].output,
        "faults": [], "expect_text": None, "tools": None,
        "prompt_ids": ids[:len(mask) - len(r["result"].full_ids)],
        "ids": ids, "loss_mask": mask,
    }


# ==================================================================== Stage 1: rollout mining

def generate_rft_traces(eng, out_dir: str, scale: float, seed: int = 2027) -> list[dict]:
    t0 = time.time()
    tok = eng.tok
    s = scale
    rng = random.Random(seed)

    # Candidate prompt pools with gold ground truth (all training / synthetic; no GSM8K test or SVAMP)
    gsm_all = [json.loads(l) for l in open(os.path.join(MAIN_ROOT, "pretrain/data/public/gsm8k_train.jsonl")) if l.strip()]
    gsm_short = [g for g in gsm_all if len(tok.encode("Q: " + g["question"] + " A:")) <= 165]
    random.Random(seed + 1).shuffle(gsm_short)
    gsm_pool = gsm_short[:int(900 * s)]

    wm_pool = []
    target_wm = int(1200 * s)
    while len(wm_pool) < target_wm:
        t = make_rl_task(tok, rng, fam="wordmath")
        if len(tok.encode(t.prompt)) <= 180:
            wm_pool.append(t)

    # Natural English arithmetic prompts (bridge verbal/imperative phrasing to exact AST computation)
    arith_nat = []
    wrappers = [
        "What is {e}? A:", "Compute {e}. A:", "Calculate {e} and give the answer. A:",
        "Solve: {e} =>", "evaluate {e} =>", "Find the value of {e}. A:",
        "Q: What is the result of {e}? A:", "{e} =",
    ]
    n_nat = int(1000 * s)
    ops = [("+", lambda a, b: a + b), ("-", lambda a, b: a - b), ("*", lambda a, b: a * b)]
    for i in range(n_nat):
        a, b, c, d = [rng.randint(5, 60) for _ in range(4)]
        e = f"({a} + {b}) * ({c} - {d})" if i % 2 == 0 else f"{a} * {b} + {c}"
        gold = (a + b) * (c - d) if i % 2 == 0 else a * b + c
        prompt = rng.choice(wrappers).format(e=e)
        from tinyllmvm.rl_tasks import RLTask
        arith_nat.append(RLTask(fam="nat_arith", prompt=prompt, gold=gold, target_seq=[gold], soft_max_prints=4))

    kept: list[dict] = []
    stats = {"gsm_tested": 0, "gsm_clean_rft": 0, "wm_tested": 0, "wm_clean_rft": 0,
             "nat_tested": 0, "nat_clean_rft": 0, "rollouts_run": 0,
             "gsm_correct_rejected_prov": 0, "wm_correct_rejected_prov": 0}

    def run_group(group_name: str, prompts_tasks: list, K: int, max_new: int):
        for pi, item in enumerate(prompts_tasks):
            if group_name == "gsm":
                from tinyllmvm.rl_tasks import RLTask
                gold = int(item["answer"].split("####")[-1].replace(",", "").strip().lstrip("$"))
                prompt = "Q: " + item["question"].strip() + " A:"
                task = RLTask(fam="gsm_rft", prompt=prompt, gold=gold, target_seq=[gold], soft_max_prints=4)
                target_seq = [gold]
            else:
                task = item
                prompt = item.prompt
                gold = item.target_seq[-1]
                target_seq = item.target_seq

            correct_candidates = []
            for k in range(K):
                ctrl = RecordingController(temp=0.85, top_k=40)
                r = run_rollout(eng, prompt, ctrl, max_new=max_new,
                                seed=seed + pi * 1009 + k * 77 + {"gsm": 1, "wm": 2, "nat": 3}[group_name])
                stats["rollouts_run"] += 1
                out = r["result"].output
                clean_contract = (out == target_seq) if group_name == "wm" else (out[-1] == gold if out else False)
                clean_ok = (clean_contract and r["result"].success and not r["result"].faults and not r["result"].truncated)
                prov_ok, prov_frac = provenance_clean(r["full_ids"], r["loss_mask"], prompt, r["result"].observations)
                if clean_ok:
                    if prov_ok:
                        correct_candidates.append((prov_frac, r))
                    else:
                        key = "gsm_correct_rejected_prov" if group_name == "gsm" else "wm_correct_rejected_prov"
                        stats[key] += 1

            # keep up to 2 distinct token sequences per prompt, prefer highest prompt-number fraction
            correct_candidates.sort(key=lambda x: -x[0])
            seen_seqs = set()
            added = 0
            for _, r in correct_candidates:
                sig = tuple(r["full_ids"])
                if sig in seen_seqs:
                    continue
                seen_seqs.add(sig)
                ex = make_sft_from_rollout(r, prompt, f"rft_{group_name}")
                kept.append(ex)
                added += 1
                if added >= 2:
                    break

            key_t = f"{group_name}_tested"
            key_c = f"{group_name}_clean_rft"
            stats[key_t] = stats.get(key_t, 0) + 1
            stats[key_c] = stats.get(key_c, 0) + added

            if (pi + 1) % 50 == 0:
                el = time.time() - t0
                done_frac = (stats["rollouts_run"]) / max(1, estimated_rollouts)
                eta = el / max(1e-6, done_frac) - el
                print(f"[RFT mine] {group_name} {pi+1}/{len(prompts_tasks)} prompts | kept {len(kept)} traces "
                      f"| stats {stats} | elapsed {el/60:.1f}m ETA {eta/60:.1f}m", flush=True)
                torch.save(kept, os.path.join(out_dir, "rft_traces_partial.pt"))

    # estimate for ETA
    estimated_rollouts = len(gsm_pool) * 10 + len(wm_pool) * 6 + len(arith_nat) * 4
    print(f"[RFT mine] starting {len(gsm_pool)} GSM-train (K=10), {len(wm_pool)} wordmath (K=6), {len(arith_nat)} natural arith (K=4) "
          f"= ~{estimated_rollouts:,} rollouts", flush=True)

    run_group("gsm", gsm_pool, K=10, max_new=280)
    run_group("wm", wm_pool, K=4, max_new=320)
    run_group("nat", arith_nat, K=4, max_new=200)

    with open(os.path.join(out_dir, "rft_mine_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    torch.save(kept, os.path.join(out_dir, "rft_traces.pt"))
    print(f"[RFT mine] DONE in {(time.time()-t0)/60:.1f}m: {len(kept)} clean grounding traces | {stats}", flush=True)
    return kept


# ==================================================================== Stage 2: single-lineage SFT

def build_multistep_sft(tok, n: int, seed: int) -> list[dict]:
    """BBH multistep_arithmetic_two style 8-term chains in standard expr SFT format."""
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        txt, code, val = _make_multistep4(rng)
        prompt = f"expr: {txt} =>" if rng.random() < 0.88 else f"expr: {txt}"
        b = _AlgoBuilder(tok).prompt(prompt)
        b.emit([A["<exec>"]] + code + [A["<print>"]]).obs(f"={val};").emit([A["<end>"]])
        ids, loss_mask = b.finish()
        out.append({"fam": "expr_ms4", "prompt": prompt, "target": [val], "faults": [],
                    "expect_text": None, "tools": None, "prompt_ids": tok.encode(prompt),
                    "ids": ids, "loss_mask": loss_mask})
    return out


def run_sft_from_sft4(args, rft_traces: list[dict]) -> None:
    t_data = time.time()
    out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)
    init_path = args.init
    s = args.scale

    ck = torch.load(init_path, map_location="cpu", weights_only=False)
    cfg = Config(**{k: v for k, v in ck["config"].items() if k in Config.__dataclass_fields__})
    model = Transformer(cfg)
    model.load_state_dict(ck["model"])
    tok = train_mod.BPETokenizer.load(os.path.join(args.tokenizer_dir, "tokenizer.json"))
    print(f"Loaded SFT4 parent {init_path} ({sum(p.numel() for p in model.parameters()):,} params)", flush=True)
    ml = cfg.max_seq_len - 16

    # RFT traces (split 90% train / 10% held-out RFT val)
    rng_split = random.Random(77)
    rft_copy = list(rft_traces)
    rng_split.shuffle(rft_copy)
    n_rft_val = min(160, max(0, int(len(rft_copy) * 0.1)))
    va_rft_raw = rft_copy[:n_rft_val]
    tr_rft_raw = rft_copy[n_rft_val:]
    if s < 1:
        tr_rft_raw = tr_rft_raw[:400]
        va_rft_raw = va_rft_raw[:40]

    # Single-lineage SFT replay pools
    tr_ms4_raw = build_multistep_sft(tok, int(4500 * s), seed=432)     # BBH chain repair
    tr_dyn_raw = [make_task(tok, random.Random(1000 + i), fam="dyn_tool", split="train") for i in range(int(4500 * s))]  # BFCL repair
    tr_core_raw = make_dataset(tok, int(5000 * s), seed=3, split="train")
    tr_expr_raw = [make_task(tok, random.Random(2000 + i), fam="expr", split="train") for i in range(int(2000 * s))]
    tr_ast_raw = ast_sft_mod.make_ast_sft_dataset(tok, int(3000 * s), seed=777, target_style="mixed",
                                                  spacing="mixed", digit_profile="standard")
    tr_ram_raw = [make_ram_task(tok, random.Random(3000 + i), split="train") for i in range(int(2500 * s))]
    tr_algo_raw = [make_algo_task(tok, random.Random(4000 + i), random.Random(4000 + i).choice(ALGO_FAMILIES), split="train")
                   for i in range(int(1500 * s))]

    compact_exec = bool(ck.get("compact_exec", True))
    all_groups = [tr_rft_raw, tr_ms4_raw, tr_dyn_raw, tr_core_raw, tr_expr_raw, tr_ast_raw,
                  tr_ram_raw, tr_algo_raw, va_rft_raw]
    if compact_exec:
        tr_nc = []
        rng_nc = random.Random(5)
        for grp in all_groups[:-1]:
            tr_nc.extend(ex for ex in grp if rng_nc.random() < 0.15)
        expanded = [train_mod.expand_compacted_examples(g) for g in all_groups]
        tr_rft, tr_ms4, tr_dyn, tr_core, tr_expr, tr_ast, tr_ram, tr_algo, va_rft = expanded
        tr_nc = train_mod.expand_compacted_examples(tr_nc)
    else:
        tr_rft, tr_ms4, tr_dyn, tr_core, tr_expr, tr_ast, tr_ram, tr_algo, va_rft = all_groups
        tr_nc = []

    prose_cache = os.path.join(out_dir, "prose_cache_rft.pt")
    tr_prose = train_mod.sample_base_prose(
        os.path.join(MAIN_ROOT, "weights_tinygsm_10m", "base_v3.pt"), tok, int(4000 * s),
        device="cpu", seed=42, seq_len=96, cache_path=prose_cache) if s >= 1 else []
    va_prose = train_mod.sample_base_prose(
        os.path.join(MAIN_ROOT, "weights_tinygsm_10m", "base_v3.pt"), tok, 256,
        device="cpu", seed=999, n_unique=256, seq_len=96, cache_path=prose_cache) if s >= 1 else []

    tr = tr_rft + tr_ms4 + tr_dyn + tr_core + tr_expr + tr_ast + tr_ram + tr_algo + tr_nc + tr_prose
    va_core = train_mod.expand_compacted_examples(make_dataset(tok, 256, seed=2, split="train"))
    va_all = va_core + va_rft
    shutil.copyfile(os.path.join(args.tokenizer_dir, "tokenizer.json"), os.path.join(out_dir, "tokenizer.json"))

    print(f"[RFT SFT] data: {len(tr):,} examples (RFT train={len(tr_rft):,}, ms4={len(tr_ms4):,}, dyn={len(tr_dyn):,}) "
          f"| assembly {time.time()-t_data:.1f}s", flush=True)

    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1},
                             {"params": no_decay, "weight_decay": 0.0}],
                            lr=args.lr, betas=(0.9, 0.95), eps=1e-8)
    sampler = train_mod.LengthBucketSampler(tr, args.batch, seed=args.seed, max_seq_len=cfg.max_seq_len)

    @torch.no_grad()
    def eval_loss(dataset, n_max=640):
        model.eval()
        ls = []
        n = min(len(dataset), n_max)
        order = sorted(range(n), key=lambda i: len(dataset[i]["ids"]))
        for i0 in range(0, n, args.batch):
            idx = order[i0:i0 + args.batch]
            x, y = train_mod.make_batch(dataset, idx, mask_obs=True,
                                        max_seq_len=cfg.max_seq_len, quantize_len=False)
            ls.append(train_mod.masked_cross_entropy(model(x).reshape(-1, cfg.vocab_size), y.reshape(-1)).item())
        model.train()
        return sum(ls) / max(1, len(ls))

    warmup = 80 if s >= 1 else 2
    steps = args.steps
    t0 = time.time()
    best = float("inf")
    seen_tokens = 0
    history = {"train": [], "val": [], "meta": {"init": init_path, "steps": steps, "lr": args.lr,
                                                 "batch": args.batch, "rft_traces": len(tr_rft)}}
    model.train()
    for step in range(steps):
        if step < warmup:
            lr = args.lr * (step + 1) / warmup
        else:
            prog = (step - warmup) / max(1, steps - warmup)
            lr = args.lr * 0.05 + 0.95 * args.lr * 0.5 * (1 + math.cos(math.pi * prog))
        for g_ in opt.param_groups:
            g_["lr"] = lr
        idx = sampler.next_batch()
        x, y = train_mod.make_batch(tr, idx, mask_obs=True, max_seq_len=cfg.max_seq_len, quantize_len=False)
        seen_tokens += int(x.numel())
        loss = train_mod.masked_cross_entropy(model(x).reshape(-1, cfg.vocab_size), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % 100 == 0 or step == steps - 1:
            el = time.time() - t0
            tps = seen_tokens / max(1e-9, el)
            eta = el / (step + 1) * (steps - step - 1)
            print(f"step {step:5d}  lr {lr:.2e}  loss {loss.item():.4f}  ({tps:,.0f} tok/s, elapsed {el/60:.1f}m, ETA {eta/60:.1f}m)", flush=True)
            history["train"].append({"step": step, "lr": round(lr, 7), "loss": round(float(loss.item()), 4)})
        if (step + 1) % 500 == 0 or step == steps - 1 or s < 1:
            vl = eval_loss(va_all)
            pl = eval_loss(va_prose, n_max=256) if va_prose else float("nan")
            print(f"   val combined policy_loss {vl:.4f}  prose_loss {pl:.4f}", flush=True)
            history["val"].append({"step": step + 1, "policy_loss": round(vl, 5), "prose_loss": round(pl, 4)})
            if vl < best:
                best = vl
                torch.save({"model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                            "config": cfg.__dict__, "step": step, "val_loss": vl,
                            "val_prose_loss": pl, "compact_exec": compact_exec,
                            "init": init_path, "loss_mask": "policy_only"},
                           os.path.join(out_dir, "fc_best_val.pt"))
            if (step + 1) % 500 == 0 and s >= 1:
                torch.save({"model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                            "config": cfg.__dict__, "step": step, "val_loss": vl, "compact_exec": compact_exec},
                           os.path.join(out_dir, f"fc_step{step+1}.pt"))

    # final step saved as fc.pt (plus best-val available separately) -> evaluate all on held-out benchmarks
    torch.save({"model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "config": cfg.__dict__, "step": steps - 1,
                "val_loss": history["val"][-1]["policy_loss"] if history["val"] else None,
                "compact_exec": compact_exec, "init": init_path},
               os.path.join(out_dir, "fc.pt"))
    with open(os.path.join(out_dir, "train_log.json"), "w") as f:
        json.dump(history, f, indent=2)
    print(f"DONE RFT-SFT in {(time.time()-t0)/60:.1f}m -> {out_dir}/fc.pt (and fc_best_val.pt)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["mine", "train", "all"], default="all")
    ap.add_argument("--init", default=os.path.join(WORK_ROOT, "weights_10m_sft4", "fc.pt"))
    ap.add_argument("--tokenizer-dir", default=os.path.join(MAIN_ROOT, "weights_tinygsm_10m"))
    ap.add_argument("--out-dir", default=os.path.join(WORK_ROOT, "weights_10m_rft"))
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=6e-5)
    ap.add_argument("--seed", type=int, default=2027)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    os.makedirs(args.out_dir, exist_ok=True)

    if args.scale < 1:
        args.steps = min(args.steps, 8)

    if args.stage in ("mine", "all"):
        # model engine with SFT4 tokenizer
        eng = make_engine(args.tokenizer_dir, args.init, "cpu")
        traces = generate_rft_traces(eng, args.out_dir, args.scale, args.seed)
        del eng
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
    else:
        traces = torch.load(os.path.join(args.out_dir, "rft_traces.pt"), weights_only=False)

    if args.stage in ("train", "all"):
        run_sft_from_sft4(args, traces)


if __name__ == "__main__":
    main()
