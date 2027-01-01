"""Memory-compact packed SFT trace helpers (array('H') token ids + bytes loss_mask).

Stores 2 bytes per token id and 1 byte per mask entry (~20x less RAM than Python int lists),
allowing multi-million-trace SFT pools to sit in a couple GB of RAM.
"""
from __future__ import annotations

from array import array
import torch

from tinyllmvm.isa import ACTION_ID as A

EXEC_ID = A["<exec>"]
IF_ID = A["<if>"]
END_ID = A["<end>"]
OBS_ID = A["<observe>"]


def pack_ids_mask(ids, mask):
    return array("H", ids), bytes(1 if m else 0 for m in mask)


def expand_packed_trace(packed_ex):
    """Exact equivalent of sft_utils.expand_compacted_examples for one packed trace."""
    ids_arr, msk = packed_ex
    if EXEC_ID not in ids_arr:
        return [(ids_arr, msk)]
    n = len(ids_arr)
    out = []
    prefix_ids = array("H")
    cur_ids = array("H")
    cur_mask = bytearray()
    i = 0
    saw_block = False
    while i < n:
        if ids_arr[i] == EXEC_ID:
            saw_block = True
            depth = 0
            j = i + 1
            obs_ids = array("H")
            last_op = EXEC_ID
            while j < n:
                tok_id = ids_arr[j]
                m = msk[j]
                if tok_id == IF_ID and m == 1:
                    depth += 1
                    last_op = tok_id
                elif tok_id == END_ID and m == 1:
                    if depth == 0:
                        break
                    depth -= 1
                    last_op = tok_id
                elif m == 0:
                    if last_op != OBS_ID:
                        obs_ids.append(tok_id)
                elif tok_id >= 1024:
                    last_op = tok_id
                j += 1
            end_idx = min(j, n - 1)
            block_ids = ids_arr[i:end_idx + 1]
            block_mask = msk[i:end_idx + 1]
            seg_ids = prefix_ids + cur_ids + block_ids
            seg_mask = bytes(len(prefix_ids) + len(cur_ids)) + block_mask if False else (bytes(len(prefix_ids)) + bytes(cur_mask) + block_mask)
            if len(seg_ids) >= 2 and any(seg_mask[1:]):
                out.append((seg_ids, seg_mask))
            if obs_ids:
                prefix_ids = prefix_ids + cur_ids + obs_ids
            else:
                prefix_ids = prefix_ids + cur_ids + block_ids
            cur_ids = array("H")
            cur_mask = bytearray()
            i = end_idx + 1
        else:
            cur_ids.append(ids_arr[i])
            cur_mask.append(msk[i])
            i += 1
    if cur_ids and any(cur_mask):
        seg_ids = prefix_ids + cur_ids
        seg_mask = bytes(len(prefix_ids)) + bytes(cur_mask)
        if len(seg_ids) >= 2 and any(seg_mask[1:]):
            out.append((seg_ids, seg_mask))
    return out


def expand_packed_groups(groups: list[list]) -> list[list]:
    """Expand each group's packed traces into a flat list of packed segments."""
    all_out = []
    for g in groups:
        g_out = []
        for ex in g:
            g_out.extend(expand_packed_trace(ex))
        all_out.append(g_out)
    return all_out


def make_batch_packed(packed_exs: list, idx: list[int], max_seq_len: int = 1024):
    batch_x, batch_y = [], []
    for i in idx:
        ids_arr, msk = packed_exs[i]
        ids = ids_arr[:max_seq_len]
        m = msk[:max_seq_len]
        x = ids[:-1].tolist()
        y = [t if mm else -100 for t, mm in zip(ids[1:].tolist(), m[1:])]
        batch_x.append(x)
        batch_y.append(y)
    L = max(len(x) for x in batch_x)
    B = len(batch_x)
    x_t = torch.zeros((B, L), dtype=torch.long)
    y_t = torch.full((B, L), -100, dtype=torch.long)
    for r in range(B):
        x_t[r, :len(batch_x[r])] = torch.tensor(batch_x[r], dtype=torch.long)
        y_t[r, :len(batch_y[r])] = torch.tensor(batch_y[r], dtype=torch.long)
    return x_t, y_t


class PackedLengthSampler:
    def __init__(self, packed_exs: list, batch_size: int, seed: int = 0, max_seq_len: int = 1024):
        import random
        self.batch_size = batch_size
        self.rng = random.Random(seed)
        buckets = (64, 96, 128, 192, 256, 384, 512, 768, 1024)
        groups = {b: [] for b in buckets}
        for i, (arr, _) in enumerate(packed_exs):
            L = min(len(arr), max_seq_len)
            b = next((b for b in buckets if L <= b), max_seq_len)
            groups[b].append(i)
        self.batches = []
        for b, idxs in groups.items():
            if not idxs:
                continue
            self.rng.shuffle(idxs)
            for s in range(0, len(idxs) - self.batch_size + 1, self.batch_size):
                self.batches.append(idxs[s:s + self.batch_size])
        self.rng.shuffle(self.batches)
        self.pos = 0

    def next_batch(self):
        if self.pos >= len(self.batches):
            self.rng.shuffle(self.batches)
            self.pos = 0
        b = self.batches[self.pos]
        self.pos += 1
        return b
