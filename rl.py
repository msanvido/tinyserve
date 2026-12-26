"""Observation-masked GRPO post-training for tiny-serve (verifiable execution-reward RL).

    python rl.py                                   # GRPO on unseen fn(a+b) op c (NO teacher programs!)
    python rl.py --steps 80 --group 8 --out weights/fc_rl.pt
    python rl.py --save-to-fc                      # overwrite weights/fc.pt after verification

Implements the verifiable-reward RL recipe used in DeepSeek-R1, ToRL, Search-R1, and ReTool:
  1. Zero teacher programs: tasks supply ONLY (prompt, expected_output).
  2. Live rollouts: samples G=8 programs per prompt through TinyEngine (with constrained
     static ISA grammar and live KV-cache observation injection).
  3. Verifiable reward: R = 1.0 - len_pen * len(new_ids) if exact execution match, else 0.0.
  4. Observation-masked GRPO: computes group-relative advantages A_i = (R_i - mean) / (std + eps)
     and applies the clipped policy-gradient + ref-KL loss ONLY on model-emitted policy tokens
     (mask = 0 on prompts AND engine-injected '=v;' / '=ERR:...;' observations!).
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import time

import torch
import torch.nn.functional as F

from tinyserve import GreedyController, SamplingController, TinyEngine
from tinyserve.isa import ACTION_NAMES, BASE
from tinyserve.tasks import EOS_ID, _eval_bin, _eval_fn, make_dataset
from train import expand_compacted_examples, make_batch


def make_rl_prompt(rng: random.Random) -> tuple[str, list[int], str]:
    """Unseen depth-3 compositional expressions fn(a + b) op c with ZERO teacher bytecode!

    SFT (weights/fc.pt) never trained on fn(a + b) op c; greedy baseline is ~10-25% while
    exploration pass@16 is 15-80%, making this a clean verifiable-reward RL benchmark.
    """
    fn = rng.choice(["sq", "inc", "double", "mix"])
    op = "+" if rng.random() < 0.75 else "-"
    if fn == "sq":
        a, b = rng.randrange(1, 15), rng.randrange(1, 15)
    else:
        a, b = rng.randrange(1, 25), rng.randrange(1, 25)
    c = rng.randrange(1, 25)
    val = _eval_bin(op, _eval_fn(fn, a + b), c)
    return f"expr: {fn}({a} + {b}) {op} {c} =>", [val], f"{fn}(a+b){op}c"


def rollout_with_mask(eng: TinyEngine, prompt: str, ctrl, max_new: int = 64, seed: int = 0):
    """Run one live TinyEngine.stream() episode and build (seq_ids, policy_mask, GenResult).

    policy_mask[t] == 1 iff seq_ids[t] was emitted by the model (0 on prompt and observations).
    """
    p_ids = eng.tok.encode(prompt)
    seq = list(p_ids)
    pmask = [0] * len(p_ids)
    result = None
    for ev in eng.stream(prompt, ctrl, max_new=max_new, seed=seed, constrained=True, compact_exec=False):
        if ev["type"] == "token":
            seq.append(int(ev["id"]))
            pmask.append(1)
        elif ev["type"] == "observation":
            seq.append(int(ev["id"]))
            pmask.append(0)  # observation token -> masked out of RL gradient!
        elif ev["type"] == "done":
            result = ev["result"]
    return seq, pmask, result


def seq_logprobs(model, seqs: list[list[int]], pmasks: list[list[int]], device):
    """Compute per-token log-probs of taken actions over padded rollout sequences."""
    max_len = max(len(s) for s in seqs)
    B = len(seqs)
    x = torch.full((B, max_len - 1), EOS_ID, dtype=torch.long, device=device)
    y = torch.full((B, max_len - 1), 0, dtype=torch.long, device=device)
    m = torch.zeros((B, max_len - 1), dtype=torch.float32, device=device)
    for b, (s, pm) in enumerate(zip(seqs, pmasks)):
        L = len(s) - 1
        x[b, :L] = torch.tensor(s[:-1], dtype=torch.long, device=device)
        y[b, :L] = torch.tensor(s[1:], dtype=torch.long, device=device)
        m[b, :L] = torch.tensor(pm[1:], dtype=torch.float32, device=device)
    logits = model(x)
    logp = F.log_softmax(logits, dim=-1).gather(-1, y.unsqueeze(-1)).squeeze(-1)
    return logp, m


@torch.no_grad()
def evaluate_rl(eng: TinyEngine, eval_set: list[tuple[str, list[int], str]]):
    eng.model.eval()
    ok = 0
    tot_len = 0
    per: dict[str, list[int]] = {}
    for prompt, target, tag in eval_set:
        r = eng.generate(prompt, GreedyController(), max_new=64, constrained=True)
        hit = int(r.success and r.output == target)
        ok += hit
        tot_len += len(r.new_ids)
        fn = tag.split("(")[0]
        s = per.setdefault(fn, [0, 0])
        s[0] += hit; s[1] += 1
    return ok, len(eval_set), tot_len / len(eval_set), per


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="weights", help="directory with fc.pt & tokenizer.json")
    ap.add_argument("--out", default="weights/fc_rl.pt", help="output checkpoint path")
    ap.add_argument("--log", default="weights/rl_log.json", help="JSON RL metrics log path")
    ap.add_argument("--save-to-fc", action="store_true", help="also save to weights/fc.pt")
    ap.add_argument("--steps", type=int, default=50, help="GRPO outer steps")
    ap.add_argument("--prompts-per-step", type=int, default=4)
    ap.add_argument("--group", type=int, default=8, help="rollouts G per prompt")
    ap.add_argument("--inner-epochs", type=int, default=2, help="GRPO updates per rollout batch")
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--temp", type=float, default=1.15)
    ap.add_argument("--beta-kl", type=float, default=0.08, help="KL penalty to frozen SFT reference")
    ap.add_argument("--sft-anchor", type=float, default=0.6, help="PPO-ptx SFT anchor weight to prevent forgetting")
    ap.add_argument("--clip-eps", type=float, default=0.2)
    ap.add_argument("--len-pen", type=float, default=0.002, help="small conciseness bonus on correct rollouts")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    eval_rng = random.Random(7777)
    eval_set = [make_rl_prompt(eval_rng) for _ in range(80)]

    eng = TinyEngine(a.weights, device=a.device)
    for p in eng.model.parameters():
        p.requires_grad_(True)
    ref_model = copy.deepcopy(eng.model).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    anchor_ds = make_dataset(eng.tok, 2000, seed=314, split="train") if a.sft_anchor > 0 else []
    if anchor_ds and eng.compact_exec:
        anchor_ds = expand_compacted_examples(anchor_ds)
    opt = torch.optim.AdamW(eng.model.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.01)

    ok0, n_eval, len0, per0 = evaluate_rl(eng, eval_set)
    print(f"GRPO start | SFT baseline on 80 unseen fn(a+b) op c tasks: {ok0}/{n_eval} ({100*ok0/n_eval:.1f}%) "
          f"mean_toks={len0:.1f}  " + " ".join(f"{k}={v[0]}/{v[1]}" for k, v in sorted(per0.items())))
    rl_hist = {
        "meta": {"steps": a.steps, "group": a.group, "beta_kl": a.beta_kl, "sft_anchor": a.sft_anchor},
        "eval": [{"step": 0, "acc": round(100 * ok0 / n_eval, 2), "ok": ok0, "total": n_eval,
                  "kl": 0.0, "per": {k: v[0] / v[1] for k, v in sorted(per0.items())}}],
    }

    t0 = time.time()
    best_ok = ok0
    rollout_seed = a.seed * 1000

    for step in range(a.steps):
        eng.model.eval()
        batch_seqs: list[list[int]] = []
        batch_masks: list[list[int]] = []
        batch_advs: list[float] = []
        step_hits = 0
        step_total = 0

        for _ in range(a.prompts_per_step):
            prompt, target, _ = make_rl_prompt(rng)
            g_seqs, g_masks, g_rews = [], [], []
            for _ in range(a.group):
                rollout_seed += 1
                ctrl = SamplingController(temp=a.temp, top_k=60)
                seq, pm, res = rollout_with_mask(eng, prompt, ctrl, max_new=64, seed=rollout_seed)
                correct = bool(res.success and res.output == target)
                rew = max(0.1, 1.0 - a.len_pen * len(res.new_ids)) if correct else 0.0
                g_seqs.append(seq); g_masks.append(pm); g_rews.append(rew)
                step_hits += int(correct); step_total += 1

            r_t = torch.tensor(g_rews, dtype=torch.float32)
            std = float(r_t.std(unbiased=False))
            if std < 1e-6:
                continue  # zero-variance group contributes no GRPO signal
            advs = ((r_t - r_t.mean()) / (std + 1e-8)).tolist()
            batch_seqs.extend(g_seqs)
            batch_masks.extend(g_masks)
            batch_advs.extend(advs)

        if not batch_seqs:
            if (step + 1) % 10 == 0:
                print(f"step {step:3d}  rollout_acc={step_hits}/{step_total} (all groups zero-variance, skipped)", flush=True)
            continue

        # Cache old policy & frozen reference log-probs (strictly masked to policy tokens!)
        with torch.no_grad():
            old_lp, tok_mask = seq_logprobs(eng.model, batch_seqs, batch_masks, eng.device)
            ref_lp, _ = seq_logprobs(ref_model, batch_seqs, batch_masks, eng.device)
        adv_t = torch.tensor(batch_advs, dtype=torch.float32, device=eng.device).unsqueeze(1)

        eng.model.train()
        last_loss, last_kl = 0.0, 0.0
        for _ in range(a.inner_epochs):
            cur_lp, _ = seq_logprobs(eng.model, batch_seqs, batch_masks, eng.device)
            ratio = torch.exp(cur_lp - old_lp)
            surr1 = ratio * adv_t
            surr2 = torch.clamp(ratio, 1.0 - a.clip_eps, 1.0 + a.clip_eps) * adv_t
            # DeepSeekMath / Schulman unbiased non-negative KL(pi_theta || pi_ref)
            log_r_ref = ref_lp - cur_lp
            kl = torch.exp(log_r_ref) - log_r_ref - 1.0
            denom = tok_mask.sum().clamp_min(1.0)
            loss = -((torch.minimum(surr1, surr2) - a.beta_kl * kl) * tok_mask).sum() / denom
            if anchor_ds:
                a_idx = [rng.randrange(len(anchor_ds)) for _ in range(12)]
                ax, ay = make_batch(anchor_ds, a_idx, mask_obs=True, max_seq_len=eng.cfg.max_seq_len)
                loss_anchor = F.cross_entropy(
                    eng.model(ax.to(eng.device)).reshape(-1, eng.cfg.vocab_size),
                    ay.to(eng.device).reshape(-1),
                    ignore_index=-100,
                )
                loss = loss + a.sft_anchor * loss_anchor
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(eng.model.parameters(), 1.0)
            opt.step()
            last_loss = float(loss.item())
            last_kl = float((kl * tok_mask).sum().item() / denom.item())

        if (step + 1) % 10 == 0 or step == a.steps - 1:
            ok, n_e, mlen, per = evaluate_rl(eng, eval_set)
            rl_hist["eval"].append({"step": step + 1, "acc": round(100 * ok / n_e, 2), "ok": ok, "total": n_e,
                                    "kl": round(last_kl, 4), "per": {k: v[0] / v[1] for k, v in sorted(per.items())}})
            print(f"step {step+1:3d}/{a.steps}  rollout={step_hits:2d}/{step_total}  loss={last_loss:+.4f}  kl={last_kl:.4f}  "
                  f"eval={ok}/{n_e} ({100*ok/n_e:5.1f}%)  toks={mlen:.1f}  "
                  + " ".join(f"{k}={v[0]}/{v[1]}" for k, v in sorted(per.items())), flush=True)
            if ok >= best_ok:
                best_ok = ok
                payload = {
                    "model": eng.model.state_dict(),
                    "config": eng.cfg.__dict__,
                    "step": step,
                    "rl_eval_acc": ok / n_e,
                    "action_names": ACTION_NAMES,
                    "base_vocab": BASE,
                    "compact_exec": eng.compact_exec,
                    "method": "observation_masked_grpo",
                }
                torch.save(payload, a.out)
                if a.save_to_fc:
                    torch.save(payload, f"{a.weights}/fc.pt")

    if a.log:
        with open(a.log, "w") as f:
            json.dump(rl_hist, f, indent=2)
        print(f"saved RL metrics log to {a.log}")
    print(f"done in {time.time() - t0:.1f}s | SFT {ok0}/{n_eval} ({100*ok0/n_eval:.1f}%) -> "
          f"GRPO best {best_ok}/{n_eval} ({100*best_ok/n_eval:.1f}%) | saved {a.out}")


if __name__ == "__main__":
    main()
