"""Self-contained SFT utilities (post-compaction segments, batches, policy CE, bucket sampler, model build)."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from tinyllmvm.model import Config, MODEL_PRESETS, Transformer
from tinyllmvm.isa import ACTION_ID as A

BASE = 1024
EXEC_ID = A["<exec>"]
IF_ID = A["<if>"]
END_ID = A["<end>"]
OBS_ID = A["<observe>"]
EOS_ID = 1023


def expand_compacted_examples(examples: list[dict]) -> list[dict]:
    """Exact post-<end>-compaction training segments (matches train.py convention)."""
    out = []
    for ex in examples:
        ids = ex["ids"]
        mask = ex["loss_mask"]
        if EXEC_ID not in ids:
            out.append(ex)
            continue
        prefix_ids, cur_ids, cur_mask = [], [], []
        i = 0
        n = len(ids)
        saw_block = False
        while i < n:
            if ids[i] == EXEC_ID:
                saw_block = True
                depth = 0
                j = i + 1
                obs_ids = []
                last_op = EXEC_ID
                while j < n:
                    tok_id = ids[j]
                    if tok_id == IF_ID and mask[j] == 1:
                        depth += 1
                        last_op = tok_id
                    elif tok_id == END_ID and mask[j] == 1:
                        if depth == 0:
                            break
                        depth -= 1
                        last_op = tok_id
                    elif mask[j] == 0:
                        if last_op != OBS_ID:
                            obs_ids.append(tok_id)
                    elif tok_id >= BASE:
                        last_op = tok_id
                    j += 1
                end_idx = min(j, n - 1)
                block_ids = ids[i:end_idx + 1]
                block_mask = mask[i:end_idx + 1]
                seg_ids = prefix_ids + cur_ids + block_ids
                seg_mask = [0] * len(prefix_ids) + cur_mask + block_mask
                if len(seg_ids) >= 2 and any(seg_mask[1:]):
                    out.append({"fam": ex.get("fam", "sft"), "ids": seg_ids, "loss_mask": seg_mask})
                if obs_ids:
                    prefix_ids = prefix_ids + cur_ids + obs_ids
                else:
                    prefix_ids = prefix_ids + cur_ids + block_ids
                cur_ids, cur_mask = [], []
                i = end_idx + 1
            else:
                cur_ids.append(ids[i])
                cur_mask.append(mask[i])
                i += 1
        if not saw_block:
            out.append(ex)
        elif cur_ids and any(cur_mask):
            seg_ids = prefix_ids + cur_ids
            seg_mask = [0] * len(prefix_ids) + cur_mask
            if len(seg_ids) >= 2 and any(seg_mask[1:]):
                out.append({"fam": ex.get("fam", "sft"), "ids": seg_ids, "loss_mask": seg_mask})
    return out


def make_batch(examples, idx, mask_obs=True, max_seq_len=1024):
    batch_ids, batch_tgt = [], []
    for i in idx:
        ids = examples[i]["ids"][:max_seq_len]
        msk = examples[i]["loss_mask"][:max_seq_len]
        x = ids[:-1]
        y = [t if m else -100 for t, m in zip(ids[1:], msk[1:])]
        if not mask_obs:
            y = ids[1:]
        batch_ids.append(x)
        batch_tgt.append(y)
    L = max(len(x) for x in batch_ids)
    B = len(batch_ids)
    x_t = torch.zeros((B, L), dtype=torch.long)
    y_t = torch.full((B, L), -100, dtype=torch.long)
    for r in range(B):
        x_t[r, :len(batch_ids[r])] = torch.tensor(batch_ids[r], dtype=torch.long)
        y_t[r, :len(batch_tgt[r])] = torch.tensor(batch_tgt[r], dtype=torch.long)
    return x_t, y_t


def masked_cross_entropy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    valid = targets.ne(-100)
    safe_t = targets.clamp_min(0)
    logp = F.log_softmax(logits.float(), dim=-1)
    nll = -logp.gather(-1, safe_t.unsqueeze(-1)).squeeze(-1)
    return (nll * valid).sum() / valid.sum().clamp_min(1)


class LengthBucketSampler:
    def __init__(self, examples, batch_size, seed=0, max_seq_len=1024, buckets=(64, 96, 128, 192, 256, 384, 512, 768, 1024)):
        import random
        self.batch_size = batch_size
        self.rng = random.Random(seed)
        self.max_seq_len = max_seq_len
        self.buckets = buckets
        self.groups = {b: [] for b in buckets}
        for i, ex in enumerate(examples):
            L = min(len(ex["ids"]), max_seq_len)
            b = next((b for b in buckets if L <= b), max_seq_len)
            self.groups[b].append(i)
        self.batches = []
        self._refill()

    def _refill(self):
        self.batches = []
        for b, idxs in self.groups.items():
            if not idxs:
                continue
            self.rng.shuffle(idxs)
            for s in range(0, len(idxs) - self.batch_size + 1, self.batch_size):
                self.batches.append(idxs[s:s + self.batch_size])
        self.rng.shuffle(self.batches)
        if not self.batches:
            raise RuntimeError("no batches in sampler")
        self.pos = 0

    def next_batch(self):
        if self.pos >= len(self.batches):
            self._refill()
        b = self.batches[self.pos]
        self.pos += 1
        return b


def build_model_from_base(base_path: str, device: torch.device, vocab_size: int = 1055, preset: str = "fifty"):
    ck = torch.load(base_path, map_location="cpu", weights_only=False)
    old_cfg = Config(**{k: v for k, v in ck["config"].items() if k in Config.__dataclass_fields__})
    arch = dict(MODEL_PRESETS[preset]) if preset else {}
    cfg = Config(**{**old_cfg.__dict__, "vocab_size": vocab_size, **arch})
    model = Transformer(cfg).to(device)
    sd = model.state_dict()
    for k, v in ck["model"].items():
        if k in ("model.embed_tokens.weight", "lm_head.weight"):
            r = min(sd[k].shape[0], v.shape[0])
            c = min(sd[k].shape[1], v.shape[1])
            sd[k][:r, :c] = v[:r, :c].to(device)
        elif k in sd and sd[k].shape == v.shape:
            sd[k] = v.to(device)
    model.load_state_dict(sd)
    return model, cfg
