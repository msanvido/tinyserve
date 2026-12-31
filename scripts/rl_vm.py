#!/usr/bin/env python3
"""GRPO (group-relative policy gradient) RL trainer for tinyllmvm on CPU.

Usage
-----
1. Verify exact log-prob alignment between `engine.stream` rollouts (with live KV cache and `<end>`
   compaction) and batched segment re-scoring, without updating any weights:

       python scripts/rl_vm.py --weights weights_10m --verify-only

2. Run a tiny GRPO smoke test on a checkpoint (saves to an isolated output dir and reloads it):

       python scripts/rl_vm.py --weights weights --smoke --out-dir /tmp/rl_smoke_out

3. Full RL run (CPU; default saves to a NEW checkpoint dir, never overwrites `--weights`):

       python scripts/rl_vm.py --weights weights_10m --out-dir weights_rl --steps 200 \
           --prompts-per-step 4 --group-size 8 --temp 0.9 --max-new 360 --kl-beta 0.02

Design invariants
-----------------
- `logp_old` (rollout) and `logp_new` (training) are BOTH computed from raw (unmasked) model
  logits, so importance ratios equal 1.0 exactly before the first optimizer update on a batch
  (checked explicitly via `--check-first-ratio` / smoke tests). Grammar `valid_ids()` masks are
  applied only to the sampling distribution during rollouts.
- Post-`<end>` context in `engine.stream` is compacted (KV rewound to before `<exec>`, keeping
  only `<print>`/fault observations and dropping `<end>` itself). `build_segments` expands each
  rollout into exact inference-aligned training segments (same convention as
  `train.expand_compacted_examples`), with `src_idx` tracking each policy token's original
  position so every LLM-emitted token is scored exactly once under its true KV context.
- Advantage is group-relative: A_k = (r_k - mean(r_group)) / (std(r_group) + eps). Groups with
  identical rewards across all K rollouts have zero advantage and are skipped by default
  (`0 < passes < K` sweet spot naturally emerges).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import sys
import time

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from tinyllmvm import TinyEngine
from tinyllmvm.isa import ACTION_ID as A, BASE, ACTION_NAMES
from tinyllmvm.model import Config, Transformer
from tinyllmvm.tokenizer import BPETokenizer
from tinyllmvm.rl_tasks import NEW_FAMILIES, make_gsm8k_train_task, make_rl_task, score_rollout
from tinyllmvm.rl_tasks import _DEFAULT_EXISTING as _DEFAULT_EXISTING_LIST

EX_ID = A["<exec>"]
END_ID = A["<end>"]
IF_ID = A["<if>"]
OBS_ID = A["<observe>"]


# ==================================================================== rollout segment expansion

def build_segments(full_ids: list[int], loss_mask: list[int]):
    """Expand a flat chronological rollout (model tokens with mask=1, observation tokens with mask=0)
    into inference-aligned training segments.

    Returns (segments, slot_map):
      segments: list of dicts {'ids': [...], 'mask': [...], 'src_idx': [int|None, ...]} where
                src_idx is the index into `full_ids` for policy tokens in this segment (else None).
      slot_map: dict mapping original `full_ids` position j -> sequential policy-token slot (0..P-1).
    """
    n = len(full_ids)
    pol_positions = [i for i in range(n) if loss_mask[i] == 1]
    slot_map = {pos: k for k, pos in enumerate(pol_positions)}

    prefix_ids: list[int] = []
    cur_ids: list[int] = []
    cur_mask: list[int] = []
    cur_src: list[int | None] = []

    segments = []
    i = 0
    saw_block = False
    while i < n:
        if full_ids[i] == EX_ID:
            saw_block = True
            depth = 0
            j = i + 1
            obs_ids: list[int] = []
            last_op = EX_ID
            while j < n:
                tok_id = full_ids[j]
                if tok_id == IF_ID and loss_mask[j] == 1:
                    depth += 1
                    last_op = tok_id
                elif tok_id == END_ID and loss_mask[j] == 1:
                    if depth == 0:
                        break
                    depth -= 1
                    last_op = tok_id
                elif loss_mask[j] == 0:
                    if last_op != OBS_ID:
                        obs_ids.append(tok_id)
                elif tok_id >= BASE:
                    last_op = tok_id
                j += 1

            end_idx = min(j, n - 1)
            block_ids = full_ids[i:end_idx + 1]
            block_mask = loss_mask[i:end_idx + 1]
            block_src = list(range(i, end_idx + 1))

            seg_ids = prefix_ids + cur_ids + block_ids
            seg_mask = [0] * len(prefix_ids) + cur_mask + block_mask
            seg_src = [None] * len(prefix_ids) + list(cur_src) + block_src
            segments.append({"ids": seg_ids, "mask": seg_mask, "src_idx": seg_src})

            if obs_ids:
                new_prefix = prefix_ids + cur_ids + obs_ids
            else:
                new_prefix = prefix_ids + cur_ids + block_ids
            prefix_ids = new_prefix
            cur_ids, cur_mask, cur_src = [], [], []
            i = end_idx + 1
        else:
            cur_ids.append(full_ids[i])
            cur_mask.append(loss_mask[i])
            cur_src.append(i)
            i += 1

    if not saw_block:
        if any(cur_mask):
            return [{"ids": list(full_ids), "mask": list(loss_mask),
                     "src_idx": list(range(n))}], slot_map
        return [], slot_map
    if cur_ids and any(cur_mask):
        seg_ids = prefix_ids + cur_ids
        seg_mask = [0] * len(prefix_ids) + cur_mask
        seg_src = [None] * len(prefix_ids) + cur_src
        segments.append({"ids": seg_ids, "mask": seg_mask, "src_idx": seg_src})

    return segments, slot_map


# ==================================================================== controllers & rollout

class RecordingController:
    """Policy controller recording raw-logit log-probs of sampled tokens.

    Samples from `softmax(masked_logits / temp)` (with optional top_k truncation on sampling only).
    `logp` recorded is from raw unmasked `log_softmax(logits)` so it matches re-scored `logp_new`.
    """

    def __init__(self, temp: float = 0.9, top_k: int = 0, greedy: bool = False):
        self.temp = float(temp)
        self.top_k = int(top_k)
        self.greedy = bool(greedy)
        self.recs: list[tuple[int, float]] = []
        self.g: torch.Generator | None = None

    def bind(self, engine, seed: int = 0):
        self.recs = []
        self.g = torch.Generator().manual_seed(seed)

    def next_token(self, logits: torch.Tensor, new: list[int], mask=None) -> int:
        lg = logits.float()
        raw_logp = F.log_softmax(lg, dim=-1)
        if self.greedy or self.temp <= 1e-6:
            slg = lg.clone()
        else:
            slg = lg / self.temp
        if mask is not None:
            slg = slg.masked_fill(~mask.to(slg.device), float("-inf"))
        if self.top_k > 0:
            kth = torch.topk(slg, min(self.top_k, slg.numel())).values[-1]
            slg = slg.masked_fill(slg < kth, float("-inf"))

        if self.greedy or self.temp <= 1e-6:
            t = int(slg.argmax().item())
        else:
            probs = F.softmax(slg, dim=-1).cpu()
            t = int(torch.multinomial(probs, 1, generator=self.g).item())
        self.recs.append((t, float(raw_logp[t].item())))
        return t


def run_rollout(eng: TinyEngine, prompt: str, ctrl: RecordingController, max_new: int,
                seed: int, tools: dict | None = None) -> dict:
    # Seed full_ids with prompt context tokens (loss_mask=0) so policy positions >= 1 and
    # post-compaction segment prefixes include the prompt, exactly like engine.stream's active_ctx.
    p_ids = eng.tok.encode(prompt) if isinstance(prompt, str) else list(prompt)
    if not p_ids:
        p_ids = [eng.tok.special_id]
    if len(p_ids) >= eng.cfg.max_seq_len:
        p_ids = p_ids[:eng.cfg.max_seq_len]
    n_prompt = len(p_ids)
    full_ids: list[int] = list(p_ids)
    loss_mask: list[int] = [0] * n_prompt
    n_compact = 0
    result = None
    for ev in eng.stream(prompt, ctrl, max_new=max_new, seed=seed, constrained=True,
                         tools=tools, include_top5=False):
        if ev["type"] == "token":
            full_ids.append(int(ev["id"]))
            loss_mask.append(1)
        elif ev["type"] == "observation":
            full_ids.append(int(ev["id"]))
            loss_mask.append(0)
        elif ev["type"] == "compact":
            n_compact += 1
        elif ev["type"] == "done":
            result = ev["result"]
    assert result is not None
    assert full_ids[n_prompt:] == list(result.full_ids), "event-collected full_ids != GenResult.full_ids"
    expected_pol = [t for t, m in zip(full_ids, loss_mask) if m == 1]
    assert [r[0] for r in ctrl.recs] == expected_pol, "controller records mismatch policy tokens"
    return {
        "full_ids": full_ids,
        "loss_mask": loss_mask,
        "pol_logp_old": [r[1] for r in ctrl.recs],
        "result": result,
        "compactions": n_compact,
        "ram": list(eng.interp.ram) if eng.interp is not None else None,
        "tool_calls": int(eng.interp.calls) if eng.interp is not None else 0,
    }


# ==================================================================== batched segment logp scoring

def compute_policy_logps(model, plans: list[dict], max_seq_len: int, device: torch.device,
                         grad: bool = False, batch_size: int = 8) -> torch.Tensor:
    """Batched segment forward pass returning per-policy-token log-probs for each rollout.

    Each item in `plans` is {'segments': [...], 'slot_map': {full_pos: local_k}, 'n_pol': int}.
    Returns list of 1-D tensors (lengths `n_pol`), one per rollout, concatenated-compatible.
    """
    all_segs: list[list[int]] = []
    seg_targets: list[list[tuple[int, int]]] = []  # per seg: list of (pos_in_seg, out_global_idx)
    offsets: list[int] = []
    total = 0
    for p in plans:
        offsets.append(total)
        total += p["n_pol"]
    out_buf = torch.zeros(total, dtype=torch.float32, device=device)
    filled = [False] * total

    for plan, off in zip(plans, offsets):
        sm = plan["slot_map"]
        for seg in plan["segments"]:
            g_idx = len(all_segs)
            seg_ids = seg["ids"][:max_seq_len]
            all_segs.append(seg_ids)
            tgts = []
            for pos, src_pos in enumerate(seg["src_idx"]):
                if src_pos is None or not seg["mask"][pos]:
                    continue
                if pos >= max_seq_len or pos < 1:
                    continue
                local_k = sm[src_pos]
                out_idx = off + local_k
                tgts.append((pos, out_idx))
            seg_targets.append(tgts)

    seg_count = len(all_segs)
    ctx = torch.enable_grad() if grad else torch.no_grad()
    with ctx:
        for s0 in range(0, seg_count, batch_size):
            s1 = min(seg_count, s0 + batch_size)
            chunk_segs = all_segs[s0:s1]
            L = max(len(s) for s in chunk_segs)
            padded = [s + [0] * (L - len(s)) for s in chunk_segs]
            ids_t = torch.tensor(padded, dtype=torch.long, device=device)
            logits = model(ids_t)
            logp_all = F.log_softmax(logits.float(), dim=-1)  # (B, L, V)

            b_idx, pos_idx, tok_idx, out_idx = [], [], [], []
            for bi, si in enumerate(range(s0, s1)):
                for (pos, oi) in seg_targets[si]:
                    if not filled[oi]:
                        filled[oi] = True
                        b_idx.append(bi)
                        pos_idx.append(pos - 1)
                        tok_idx.append(all_segs[si][pos])
                        out_idx.append(oi)
            if b_idx:
                bi_t = torch.tensor(b_idx, dtype=torch.long, device=device)
                pos_t = torch.tensor(pos_idx, dtype=torch.long, device=device)
                tok_t = torch.tensor(tok_idx, dtype=torch.long, device=device)
                out_t = torch.tensor(out_idx, dtype=torch.long, device=device)
                gathered = logp_all[bi_t, pos_t, tok_t]
                out_buf = out_buf.index_copy(0, out_t, gathered)

    if not all(filled):
        missing = sum(1 for f in filled if not f)
        raise RuntimeError(f"{missing}/{total} policy tokens missing from segments "
                           f"(likely sequence length > max_seq_len={max_seq_len})")

    result = []
    for r, off in enumerate(offsets):
        n_pol = plans[r]["n_pol"]
        # slice view retains grad connection to out_buf
        result.append(out_buf[off:off + n_pol])
    return result


def plan_rollout(r: dict) -> dict:
    segs, sm = build_segments(r["full_ids"], r["loss_mask"])
    return {"segments": segs, "slot_map": sm, "n_pol": len(r["pol_logp_old"]),
            "pol_logp_old": list(r["pol_logp_old"])}


# ==================================================================== GRPO step

def grpo_step(eng: TinyEngine, ref_model, optimizer, task_factory, args, rng: random.Random,
              global_step: int) -> dict:
    """Collect up to `args.prompts_per_step` informative (non-zero reward-variance) groups per update,
    sampling at most `args.prompts_per_step * args.oversample` candidate groups."""
    model = eng.model
    model.eval()
    device = eng.device
    max_seq_len = eng.cfg.max_seq_len

    kept_rollouts: list[dict] = []
    kept_adv: list[float] = []
    all_sampled_rollouts: list[dict] = []
    n_active_groups = 0
    groups_tried = 0
    max_groups = max(args.prompts_per_step, args.prompts_per_step * max(1, args.oversample))

    while n_active_groups < args.prompts_per_step and groups_tried < max_groups:
        g_idx = groups_tried
        groups_tried += 1
        task = task_factory(g_idx, groups_tried)
        group_rs: list[dict] = []
        for k in range(args.group_size):
            seed = global_step * 1_000_003 + groups_tried * 997 + k * 13 + args.seed
            ctrl = RecordingController(temp=args.temp, top_k=args.top_k)
            r = run_rollout(eng, task.prompt, ctrl, max_new=args.max_new, seed=seed, tools=task.tools)
            sc = score_rollout(task, r["result"].output, ram=r["ram"], faults=r["result"].faults,
                               finished=r["result"].success, calls=r["tool_calls"])
            r["score"] = sc
            r["task"] = task
            group_rs.append(r)
        all_sampled_rollouts.extend(group_rs)
        rs = [r["score"]["reward"] for r in group_rs]
        mu = sum(rs) / len(rs)
        var = sum((x - mu) ** 2 for x in rs) / max(1, len(rs) - 1)
        sd = math.sqrt(var)
        if sd > 1e-6:
            n_active_groups += 1
            for r, rv in zip(group_rs, rs):
                r_adv = (rv - mu) / (sd + 1e-6)
                kept_rollouts.append(r)
                kept_adv.append(r_adv)

    all_rewards = [r["score"]["reward"] for r in all_sampled_rollouts]
    all_corrects = [int(r["score"]["correct"]) for r in all_sampled_rollouts]
    pass_rate = sum(all_corrects) / max(1, len(all_corrects))

    if not kept_rollouts:
        return {
            "mean_reward": sum(all_rewards) / max(1, len(all_rewards)),
            "pass_rate": pass_rate, "loss": 0.0, "pg_loss": 0.0, "kl": 0.0,
            "sft_loss": 0.0, "grad_norm": 0.0, "active_groups": 0, "groups_tried": groups_tried,
            "updated": False, "max_logp_dev": 0.0,
            "compactions": sum(r["compactions"] for r in all_sampled_rollouts),
            "mean_pol_tokens": sum(len(r["pol_logp_old"]) for r in all_sampled_rollouts) / max(1, len(all_sampled_rollouts)),
            "per_task": _summarize_by_fam(all_sampled_rollouts),
        }

    plans: list[dict] = []
    kept_adv_clean: list[float] = []
    kept_rs_clean: list[dict] = []
    for r, adv_i in zip(kept_rollouts, kept_adv):
        p = plan_rollout(r)
        if all(len(seg["ids"]) <= max_seq_len for seg in p["segments"]):
            p["pol_logp_old"] = list(r["pol_logp_old"])
            plans.append(p)
            kept_adv_clean.append(adv_i)
            kept_rs_clean.append(r)
    kept_rollouts = kept_rs_clean
    kept_adv = kept_adv_clean
    if not plans:
        all_rewards = [r["score"]["reward"] for r in all_sampled_rollouts]
        all_corrects = [int(r["score"]["correct"]) for r in all_sampled_rollouts]
        return {
            "mean_reward": sum(all_rewards) / max(1, len(all_rewards)),
            "pass_rate": sum(all_corrects) / max(1, len(all_corrects)),
            "loss": 0.0, "pg_loss": 0.0, "kl": 0.0, "sft_loss": 0.0, "grad_norm": 0.0,
            "active_groups": 0, "groups_tried": groups_tried, "updated": False, "max_logp_dev": 0.0,
            "compactions": sum(r["compactions"] for r in all_sampled_rollouts),
            "mean_pol_tokens": 0.0, "per_task": _summarize_by_fam(all_sampled_rollouts),
        }

    with torch.no_grad():
        ref_logps = compute_policy_logps(ref_model, plans, max_seq_len, device,
                                         grad=False, batch_size=args.scorer_batch)
    init_logps = compute_policy_logps(model, plans, max_seq_len, device,
                                      grad=False, batch_size=args.scorer_batch)
    max_ratio_dev = 0.0
    for i, p in enumerate(plans):
        old_t = torch.tensor(p["pol_logp_old"], dtype=torch.float32, device=device)
        if old_t.numel():
            dev = float((init_logps[i] - old_t).abs().max().item())
            max_ratio_dev = max(max_ratio_dev, dev)

    if args.check_first_ratio and max_ratio_dev > 2e-3:
        raise RuntimeError(f"pre-update logp mismatch {max_ratio_dev:.4f} — segment context bug!")

    last_stats = {}
    for epoch in range(max(1, args.epochs_per_batch)):
        logp_news = compute_policy_logps(model, plans, max_seq_len, device,
                                         grad=True, batch_size=args.scorer_batch)
        pg_losses, kl_losses = [], []
        for i, a_i in enumerate(kept_adv):
            ln = logp_news[i]
            lo = torch.tensor(plans[i]["pol_logp_old"], dtype=torch.float32, device=device)
            lr = ref_logps[i].to(device).detach()
            if ln.numel() == 0:
                continue
            ratio = torch.exp(ln - lo)
            eps = args.clip_eps
            pg_i = -torch.min(ratio * a_i, ratio.clamp(1.0 - eps, 1.0 + eps) * a_i).mean()
            diff = lr - ln
            kl_i = (torch.exp(diff) - diff - 1.0).mean()
            pg_losses.append(pg_i)
            kl_losses.append(kl_i)

        if not pg_losses:
            break
        pg_loss = torch.stack(pg_losses).mean()
        kl_loss = torch.stack(kl_losses).mean()
        loss = pg_loss + args.kl_beta * kl_loss

        sft_loss_val = 0.0
        if args.sft_replay > 0:
            from tinyllmvm.tasks import make_dataset
            sft_ex = make_dataset(eng.tok, args.sft_replay, seed=global_step * 31 + epoch + 7, split="train")
            ce_terms = []
            for ex in sft_ex:
                ids = ex["ids"][:max_seq_len]
                msk = ex["loss_mask"][:max_seq_len]
                if len(ids) < 3 or not any(msk[1:]):
                    continue
                logits = model(torch.tensor([ids], dtype=torch.long, device=device))[0]
                lsm = F.log_softmax(logits.float(), dim=-1)
                pos = [j for j in range(1, len(ids)) if msk[j] == 1]
                if pos:
                    tgt = torch.tensor([ids[j] for j in pos], dtype=torch.long, device=device)
                    p_t = torch.tensor(pos, dtype=torch.long, device=device) - 1
                    ce_terms.append(-lsm[p_t, tgt].mean())
            if ce_terms:
                sft_loss = torch.stack(ce_terms).mean()
                loss = loss + args.sft_replay_coef * sft_loss
                sft_loss_val = float(sft_loss.detach())

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm))
        optimizer.step()
        last_stats = {"loss": float(loss.detach()), "pg_loss": float(pg_loss.detach()),
                      "kl": float(kl_loss.detach()), "sft_loss": sft_loss_val, "grad_norm": grad_norm}

    out = {
        "mean_reward": sum(all_rewards) / max(1, len(all_rewards)),
        "pass_rate": pass_rate,
        "loss": last_stats.get("loss", 0.0), "pg_loss": last_stats.get("pg_loss", 0.0),
        "kl": last_stats.get("kl", 0.0), "sft_loss": last_stats.get("sft_loss", 0.0),
        "grad_norm": last_stats.get("grad_norm", 0.0),
        "active_groups": n_active_groups, "groups_tried": groups_tried, "updated": bool(last_stats),
        "max_logp_dev": max_ratio_dev,
        "compactions": sum(r["compactions"] for r in all_sampled_rollouts),
        "mean_pol_tokens": sum(len(r["pol_logp_old"]) for r in kept_rollouts) / max(1, len(kept_rollouts)),
        "per_task": _summarize_by_fam(all_sampled_rollouts),
    }
    return out


def _summarize_by_fam(rollouts: list[dict]) -> dict:
    by: dict[str, list[tuple[float, int]]] = {}
    for r in rollouts:
        by.setdefault(r["task"].fam, []).append((r["score"]["reward"], int(r["score"]["correct"])))
    out = {}
    for f, vals in sorted(by.items()):
        out[f] = {
            "n": len(vals),
            "mean_r": round(sum(v[0] for v in vals) / len(vals), 3),
            "pass": f"{sum(v[1] for v in vals)}/{len(vals)}",
        }
    return out


# ==================================================================== reference model & checkpointing

def make_engine(weights_dir: str, ckpt_file: str = '', device: str = 'cpu') -> TinyEngine:
    if not ckpt_file:
        return TinyEngine(weights_dir, device=device)
    ck = torch.load(ckpt_file, map_location=device, weights_only=False)
    cfg = Config(**{k: v for k, v in ck['config'].items() if k in Config.__dataclass_fields__})
    eng = TinyEngine.__new__(TinyEngine)
    eng.cfg = cfg
    eng.model = Transformer(cfg).to(device)
    eng.model.load_state_dict(ck['model'])
    eng.model.eval()
    for p in eng.model.parameters():
        p.requires_grad_(False)
    eng.tok = BPETokenizer.load(os.path.join(weights_dir, 'tokenizer.json'))
    eng.device = torch.device(device)
    eng.tools = None
    eng.compact_exec = bool(ck.get('compact_exec', False))
    eng.interp = None
    eng.H = cfg.n_heads
    eng.D = cfg.d_model // eng.H
    eng.cost = 0
    eng.calls = 0
    return eng


def load_ref_model(weights_dir: str, device: torch.device, ckpt_file: str = ''):
    src = ckpt_file or os.path.join(weights_dir, 'fc.pt')
    ck = torch.load(src, map_location="cpu", weights_only=False)
    cfg_obj = Config(**{k: v for k, v in ck["config"].items() if k in Config.__dataclass_fields__})
    ref = Transformer(cfg_obj).to(device)
    ref.load_state_dict(ck["model"])
    ref.eval()
    for p in ref.parameters():
        p.requires_grad_(False)
    return ref


def save_checkpoint_from_dir(eng: TinyEngine, src_weights: str, out_dir: str, step: int, kl_beta: float):
    os.makedirs(out_dir, exist_ok=True)
    torch.save({
        "model": {k: v.detach().cpu() for k, v in eng.model.state_dict().items()},
        "config": eng.cfg.__dict__,
        "step": step,
        "val_loss": None,
        "val_prose_loss": None,
        "action_names": ACTION_NAMES[:max(0, eng.cfg.vocab_size - BASE)],
        "base_vocab": BASE,
        "init": f"rl_grpo({src_weights})",
        "loss_mask": "policy_only",
        "compact_exec": eng.compact_exec,
        "n_prose": 0,
        "rl_kl_beta": kl_beta,
    }, os.path.join(out_dir, "fc.pt"))
    if os.path.abspath(src_weights) != os.path.abspath(out_dir):
        shutil.copyfile(os.path.join(src_weights, "tokenizer.json"),
                        os.path.join(out_dir, "tokenizer.json"))


# ==================================================================== verify-only and smoke tests

VERIFY_PROMPTS = [
    ("expr: (12 + 34) * (20 - 8) =>", None),
    ("gcd: 89 55 =>", None),
    ("ramset: 120 45 =>", None),
    ("search: 0..63 =>", None),
    ("Q: What is 7 times 8? A:", None),
    ("collatz: 12 =>", None),
    ("expr: (5 - 9) * (4 + 3) =>", None),
    ("sort3: 19 3 14 =>", None),
]


def run_multiblock_bruteforce_check(eng: TinyEngine, ref) -> tuple[int, int, float]:
    """Build multi-block reference traces (interleaved with engine-style obs injections), then compare
    batched segment logprobs against brute-force single-token forward on exact inference active_ctx."""
    import random
    from tinyllmvm.isa import Interpreter
    from tinyllmvm.rl_tasks import make_rl_task

    tok = eng.tok
    rng = random.Random(4242)
    tasks = [
        make_rl_task(tok, rng, fam="coinchange", level=0),
        make_rl_task(tok, rng, fam="kadane", level=1),
        make_rl_task(tok, rng, fam="editdist", level=0),
    ]
    total_pol = 0
    total_blocks = 0
    worst_dev = 0.0

    for task in tasks:
        prompt_ids = list(tok.encode(task.prompt))
        full_ids: list[int] = list(prompt_ids)
        loss_mask: list[int] = [0] * len(prompt_ids)
        # Per position j, record ground-truth context BEFORE token j is fed (for mask=1 tokens)
        ctx_before: dict[int, list[int]] = {}

        it = Interpreter(tok, tools=task.tools, start_in_exec=False)
        active_ctx: list[int] = list(prompt_ids)
        exec_start_pos = None
        block_obs: list[str] = []

        # feed prompt in interpreter (TEXT mode)
        for pid in prompt_ids:
            it.feed(pid)

        for block in task.ref_blocks:
            for t in block:
                was_exec = it.in_exec
                if (not was_exec) and t == EX_ID:
                    exec_start_pos = len(active_ctx)
                    block_obs = []
                # record context BEFORE appending t to active_ctx (all ref_block tokens are policy-emitted)
                ctx_before[len(full_ids)] = list(active_ctx)
                full_ids.append(t)
                loss_mask.append(1)
                it.feed(t)
                exited_exec = was_exec and (not it.in_exec) and (it.error is None)
                if exited_exec and exec_start_pos is not None and block_obs:
                    active_ctx = active_ctx[:exec_start_pos] + list(tok.encode("".join(block_obs)))
                    block_obs = []
                    exec_start_pos = None
                    continue  # <end> not appended to active_ctx (matches engine.stream compaction)
                active_ctx.append(t)
                for s, keep in it.pop_observations_meta():
                    if it.in_exec and keep:
                        block_obs.append(s)
                    for oid in tok.encode(s):
                        full_ids.append(oid)
                        loss_mask.append(0)
                        active_ctx.append(oid)
            it.pop_observations_meta()

        assert not it.error, f"interpreter error in multiblock check: {it.error}"
        total_blocks += len(task.ref_blocks)
        pol_positions = [j for j, m in enumerate(loss_mask) if m == 1]
        total_pol += len(pol_positions)

        # Brute-force exact inference-context logprobs via single forward per token (no KV cache)
        model = eng.model
        model.eval()
        with torch.no_grad():
            bf_logps = []
            for j in pol_positions:
                ctx_ids = ctx_before[j]
                lg = model(torch.tensor([ctx_ids], dtype=torch.long, device=eng.device))[0, -1].float()
                lp = F.log_softmax(lg, dim=-1)[full_ids[j]].item()
                bf_logps.append(lp)

        segs, sm = build_segments(full_ids, loss_mask)
        plan = {"segments": segs, "slot_map": sm, "n_pol": len(pol_positions)}
        seg_lps = compute_policy_logps(model, [plan], eng.cfg.max_seq_len, eng.device,
                                       grad=False, batch_size=4)[0].tolist()
        dev = max(abs(a - b) for a, b in zip(bf_logps, seg_lps))
        worst_dev = max(worst_dev, dev)
        print(f"  [multiblock {task.fam}] blocks={len(task.ref_blocks)} pol_tokens={len(pol_positions)} "
              f"brute-force vs segment max_dev={dev:.3e}", flush=True)
        assert dev < 2e-3, f"multiblock segment mismatch {dev} on {task.fam}"
    return total_pol, total_blocks, worst_dev


def run_verify_only(args) -> None:
    torch.set_num_threads(args.threads)
    t0 = time.time()
    eng = make_engine(args.weights, args.ckpt, "cpu")
    print(f"[verify] loaded {args.weights} ({sum(p.numel() for p in eng.model.parameters()):,} params), "
          f"compact_exec={eng.compact_exec}", flush=True)
    ref = load_ref_model(args.weights, eng.device, args.ckpt)

    total_tokens = 0
    total_compactions = 0
    max_dev = 0.0
    max_ref_dev = 0.0

    for idx, (prompt, tools) in enumerate(VERIFY_PROMPTS):
        ctrl = RecordingController(greedy=True)
        r = run_rollout(eng, prompt, ctrl, max_new=min(260, eng.cfg.max_seq_len // 2),
                        seed=100 + idx, tools=tools)
        plan = plan_rollout(r)
        lps = compute_policy_logps(eng.model, [plan], eng.cfg.max_seq_len, eng.device,
                                   grad=False, batch_size=4)[0]
        ref_lps = compute_policy_logps(ref, [plan], eng.cfg.max_seq_len, eng.device,
                                       grad=False, batch_size=4)[0]
        old = torch.tensor(r["pol_logp_old"], dtype=torch.float32)
        dev = float((lps - old).abs().max()) if lps.numel() else 0.0
        rdev = float((ref_lps - old).abs().max()) if ref_lps.numel() else 0.0
        total_tokens += lps.numel()
        total_compactions += r["compactions"]
        max_dev = max(max_dev, dev)
        max_ref_dev = max(max_ref_dev, rdev)
        print(f"  [{idx}] pol_tokens={lps.numel():3d} compactions={r['compactions']} "
              f"blocks={r['result'].blocks:2d} max_logp_dev={dev:.2e} max_ref_dev={rdev:.2e} "
              f"out={r['result'].output[:4]}", flush=True)

    # Also test compute_policy_logps WITH grad=True produces identical values + backward works
    eng.model.train()
    for p in eng.model.parameters():
        p.requires_grad_(True)
    g_lps = compute_policy_logps(eng.model, [plan_rollout(r)], eng.cfg.max_seq_len, eng.device,
                                 grad=True, batch_size=4)[0]
    loss = (-g_lps.mean())
    loss.backward()
    gn = float(torch.nn.utils.clip_grad_norm_(eng.model.parameters(), 1.0))
    assert math.isfinite(gn), f"non-finite grad norm {gn}"
    eng.model.eval()
    for p in eng.model.parameters():
        p.requires_grad_(False)

    assert max_dev < 2e-3, f"logp_new vs logp_old mismatch too large: {max_dev}"
    print("  running multi-block brute-force context verification...", flush=True)
    n_pol_mb, n_blk_mb, worst_mb = run_multiblock_bruteforce_check(eng, ref)
    assert worst_mb < 2e-3
    print(f"[verify] PASSED: {total_tokens} policy tokens scored across {total_compactions} KV compactions; "
          f"max logp deviation = {max_dev:.3e}; multiblock ({n_blk_mb} blocks, {n_pol_mb} toks) max_dev = {worst_mb:.3e}. "
          f"Elapsed {time.time() - t0:.1f}s.", flush=True)


def run_smoke(args) -> None:
    torch.set_num_threads(args.threads)
    args.prompts_per_step = 2
    args.group_size = 6
    args.steps = args.steps or 3
    args.fams = args.fams or "ram0,ram2,ram7"
    args.levels = "0"
    args.temp = 1.1
    args.max_new = 260
    args.oversample = 6
    args.check_first_ratio = True

    t0 = time.time()
    eng = make_engine(args.weights, args.ckpt, "cpu")
    ref = load_ref_model(args.weights, eng.device, args.ckpt)
    for p in eng.model.parameters():
        p.requires_grad_(True)
    opt = torch.optim.AdamW([p for p in eng.model.parameters() if p.requires_grad], lr=args.lr)
    init_params = {k: v.detach().clone() for k, v in eng.model.state_dict().items()}
    print(f"[smoke] GRPO smoke test on {args.weights}: {args.steps} steps, "
          f"{args.prompts_per_step}x{args.group_size} rollouts each", flush=True)
    history = run_training_loop(eng, ref, opt, args)
    assert all(math.isfinite(h["loss"]) for h in history), "non-finite loss in smoke test"
    assert all(h["max_logp_dev"] < 2e-3 for h in history), "pre-update logp ratio deviated from 1.0"
    assert any(h["updated"] for h in history), "no GRPO group produced an update in smoke test"

    param_delta = math.sqrt(sum(float(((eng.model.state_dict()[k].detach() - v) ** 2).sum())
                              for k, v in init_params.items()))
    assert param_delta > 1e-7, f"model weights did not change (delta={param_delta})"
    print(f"[smoke] parameter L2 delta after updates: {param_delta:.4f}", flush=True)
    out_dir = args.out_dir or "/tmp/rl_smoke_out"
    save_checkpoint_from_dir(eng, args.weights, out_dir, args.steps, args.kl_beta)
    # Verify reload in a fresh TinyEngine
    eng2 = TinyEngine(out_dir, device="cpu")
    res = eng2.generate("expr: (12 + 34) * 2 =>", max_new=80)
    print(f"[smoke] saved {out_dir}/fc.pt and reloaded cleanly; sample generate out={res.output} "
          f"ok={res.success} total_time={time.time() - t0:.1f}s", flush=True)


def run_training_loop(eng: TinyEngine, ref, opt, args) -> list:
    rng = random.Random(args.seed)
    log_path = os.path.join(args.out_dir or "/tmp", "rl_metrics.jsonl")
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    history = []
    t0 = time.time()
    for step in range(1, args.steps + 1):
        pool_json = None
        if args.pool_json:
            with open(args.pool_json) as _f:
                pool_json = json.load(_f)
            print(f"Loaded pre-mined RL pool: {len(pool_json)} prompts from {args.pool_json}", flush=True)
        from tinyllmvm.rl_tasks import RLTask as _RLTask

        gsm_path = os.path.join(args.gsm8k_train_path) if args.gsm8k_train_path else ""
        wm_allowed = "wordmath" in _DEFAULT_EXISTING_LIST
        def task_factory(g_idx, _tried):
            if pool_json is not None:
                # balanced random draw from mined borderline pool (fresh prompt each candidate group)
                e = pool_json[rng.randrange(len(pool_json))]
                return _RLTask(fam=e["fam"], prompt=e["prompt"], gold=e.get("gold"),
                               expected_prints=e.get("expected_prints"),
                               target_seq=e.get("target_seq") or [],
                               soft_max_prints=e.get("soft_max_prints", 4))
            fams = args.fams.split(",") if args.fams else None
            levels = [int(x) for x in args.levels.split(",")]
            u = rng.random()
            if u < args.gsm8k_train_frac:
                t = make_gsm8k_train_task(rng, gsm_path, tok=eng.tok)
                if len(eng.tok.encode(t.prompt)) < min(180, eng.cfg.max_seq_len // 2):
                    return t
            u2 = rng.random()
            if u2 < args.wordmath_frac and wm_allowed:
                t = make_rl_task(eng.tok, rng, fam="wordmath")
                if len(eng.tok.encode(t.prompt)) < min(180, eng.cfg.max_seq_len // 2):
                    return t
            while True:
                fam = fams[rng.randrange(len(fams))] if fams else None
                lv = levels[rng.randrange(len(levels))]
                t = make_rl_task(eng.tok, rng, fam=fam, level=lv, pool=args.pool)
                if len(eng.tok.encode(t.prompt)) < min(180, eng.cfg.max_seq_len // 2):
                    return t
        if step == 1:
            _p0 = {k: v.detach().clone() for k, v in eng.model.state_dict().items()}
        st = grpo_step(eng, ref, opt, task_factory, args, rng, step)
        if step == 1 and st["updated"]:
            _d = math.sqrt(sum(float(((eng.model.state_dict()[k].detach() - v) ** 2).sum()) for k, v in _p0.items()))
            assert _d > 1e-9, f"grpo_step reported updated=True but parameter delta was {_d}"
        history.append(st)
        fam_brief = st.get("per_task", {})
        fam_str = " ".join(f"{k}:{v['pass']}" for k, v in fam_brief.items())
        print(f"step {step:3d} | r={st['mean_reward']:.3f} pass={st['pass_rate']:.3f} "
              f"pg={st['pg_loss']:.2e} kl={st['kl']:.2e} loss={st['loss']:.2e} "
              f"gn={st['grad_norm']:.2f} act_grp={st['active_groups']}/{st.get('groups_tried', 0)} "
              f"toks={st['mean_pol_tokens']:.0f} cmp={st['compactions']} "
              f"dev={st['max_logp_dev']:.1e} | {fam_str}", flush=True)
        with open(log_path, "a") as f:
            f.write(json.dumps({"step": step, **{k: v for k, v in st.items() if k != "per_task"},
                                "per_task": st.get("per_task", {})}) + "\n")
        if args.save_every > 0 and step % args.save_every == 0 and args.out_dir:
            save_checkpoint_from_dir(eng, args.weights, args.out_dir, step, args.kl_beta)
            import shutil as _sh
            _sh.copyfile(os.path.join(args.out_dir, "fc.pt"),
                         os.path.join(args.out_dir, f"fc_step{step}.pt"))

    if args.out_dir:
        save_checkpoint_from_dir(eng, args.weights, args.out_dir, args.steps, args.kl_beta)
        print(f"Saved final RL checkpoint -> {args.out_dir}/fc.pt", flush=True)
    print(f"Training loop finished in {time.time() - t0:.1f}s", flush=True)
    return history


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", default="weights_10m", help="init checkpoint directory for tokenizer/defaults (never overwritten)")
    ap.add_argument("--ckpt", default="", help="optional explicit .pt checkpoint file inside --weights dir (e.g. fc_v3.pt)")
    ap.add_argument("--allow-toy", action="store_true", help="allow RL on the 1M toy model (off by default: RL is for 10M)")
    ap.add_argument("--out-dir", default="", help="output directory for RL checkpoints + metrics")
    ap.add_argument("--threads", type=int, default=4, help="torch CPU threads (keep low alongside SFT)")
    ap.add_argument("--verify-only", action="store_true", help="run logp consistency verification only")
    ap.add_argument("--smoke", action="store_true", help="run tiny 3-step GRPO smoke test + save/reload")
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--prompts-per-step", type=int, default=4)
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--temp", type=float, default=0.9)
    ap.add_argument("--top-k", type=int, default=0)
    ap.add_argument("--max-new", type=int, default=360)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--kl-beta", type=float, default=0.02)
    ap.add_argument("--clip-eps", type=float, default=0.2)
    ap.add_argument("--epochs-per-batch", type=int, default=1)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--scorer-batch", type=int, default=8)
    ap.add_argument("--pool", default="mixed", choices=["new", "existing", "mixed"])
    ap.add_argument("--fams", default="", help="comma-separated explicit families override")
    ap.add_argument("--levels", default="0,1", help="comma-separated difficulty levels")
    ap.add_argument("--pool-json", default="", help="pre-mined borderline prompt pool JSON from mine_rl_pool.py")
    ap.add_argument("--gsm8k-train-frac", type=float, default=0.0, help="fraction of prompts drawn from GSM8K train")
    ap.add_argument("--gsm8k-train-path", default=os.path.join(ROOT, "pretrain/data/public/gsm8k_train.jsonl"))
    ap.add_argument("--wordmath-frac", type=float, default=0.0, help="fraction of prompts drawn from wordmath")
    ap.add_argument("--sft-replay", type=int, default=0, help="num SFT replay examples per step")
    ap.add_argument("--sft-replay-coef", type=float, default=0.2)
    ap.add_argument("--save-every", type=int, default=20)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--check-first-ratio", action="store_true")
    ap.add_argument("--oversample", type=int, default=4, help="max candidate groups per wanted active group")
    args = ap.parse_args()

    if not args.allow_toy and not args.ckpt and os.path.basename(args.weights.rstrip("/")) == "weights":
        raise SystemExit("RL is configured for the 10M model only (1M is a toy demo). Pass --weights weights_10m or --allow-toy.")
    if args.verify_only:
        run_verify_only(args)
    elif args.smoke:
        run_smoke(args)
    else:
        if not args.steps or not args.out_dir:
            raise SystemExit("Full training requires --steps and --out-dir (or use --verify-only / --smoke).")
        torch.set_num_threads(args.threads)
        eng = make_engine(args.weights, args.ckpt, "cpu")
        ref = load_ref_model(args.weights, eng.device, args.ckpt)
        for p in eng.model.parameters():
            p.requires_grad_(True)
        opt = torch.optim.AdamW(eng.model.parameters(), lr=args.lr)
        args.steps = int(args.steps)
        run_training_loop(eng, ref, opt, args)


if __name__ == "__main__":
    main()
