#!/usr/bin/env python3
"""Export token & instruction embeddings from a tinyllmvm checkpoint for offline analysis.

    python scripts/export_embeddings.py                               # 1M model -> out/embeddings/
    python scripts/export_embeddings.py --weights weights_10m --out-dir out/embeddings_10m

Writes standard formats:
  - <out-dir>/vectors.tsv     : Embedding Projector vectors (tab-separated floats)
  - <out-dir>/metadata.tsv    : Embedding Projector metadata (label, id, kind, norm)
                                Drag both into https://projector.tensorflow.org/
  - <out-dir>/embeddings.csv  : Spreadsheet/pandas CSV
  - <out-dir>/embeddings.npz  : NumPy arrays (vectors, ids, labels, kinds)

Note: the browser viewer (docs/embeddings.html) reads embed_tokens directly from docs/model*.bin.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import unicodedata

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

from tinyllmvm.isa import ID_ACTION
from tinyllmvm.tokenizer import BPETokenizer


def token_kind(tok, tid: int) -> str:
    if tid >= tok.vocab_size:
        return "instruction"
    if tid == tok.special_id:
        return "special"
    if tid < 256:
        return "byte"
    return "merge"


def token_label(tok, tid: int) -> str:
    if tid >= tok.vocab_size:
        return ID_ACTION[tid]
    if tid == tok.special_id:
        return "<|endoftext|>"
    raw = tok._bytes[tid]
    try:
        s = raw.decode("utf-8")
    except UnicodeDecodeError:
        return "0x" + raw.hex().upper()
    out = []
    for ch in s:
        if ch == " ":
            out.append("␣")
        elif ch == "\\":
            out.append("\\\\")
        elif ord(ch) >= 32 and not unicodedata.category(ch).startswith(("C", "Z")):
            out.append(ch)
        else:
            out.append(f"\\u{ord(ch):04x}" if ord(ch) > 255 else f"\\x{ord(ch):02x}")
    return "".join(out) or "<empty>"


def export(weights_dir: str = "weights", out_dir: str = "out/embeddings"):
    tok = BPETokenizer.load(f"{weights_dir}/tokenizer.json")
    ck = torch.load(f"{weights_dir}/fc.pt", map_location="cpu", weights_only=False)
    E = ck["model"]["model.embed_tokens.weight"].detach().float().numpy()
    V, D = E.shape

    labels, seen = [], set()
    kinds = [token_kind(tok, i) for i in range(V)]
    for i in range(V):
        lab = token_label(tok, i)
        if lab in seen:
            lab = f"{lab}#{i}"
        seen.add(lab)
        labels.append(lab)
    norms = np.linalg.norm(E, axis=1)

    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "vectors.tsv"), "w", encoding="utf-8") as fv, \
         open(os.path.join(out_dir, "metadata.tsv"), "w", encoding="utf-8") as fm:
        for i in range(V):
            fv.write("\t".join(f"{x:.6f}" for x in E[i]) + "\n")
            fm.write(f"{labels[i]}\t{i}\t{kinds[i]}\t{norms[i]:.4f}\n")

    with open(os.path.join(out_dir, "embeddings.csv"), "w", newline="", encoding="utf-8") as fc:
        w = csv.writer(fc)
        w.writerow(["id", "label", "kind", "norm"] + [f"dim_{j}" for j in range(D)])
        for i in range(V):
            w.writerow([i, labels[i], kinds[i], f"{norms[i]:.6f}"] + [f"{x:.6f}" for x in E[i]])

    np.savez(os.path.join(out_dir, "embeddings.npz"),
             vectors=E, ids=np.arange(V), labels=np.array(labels), kinds=np.array(kinds))
    print(f"exported {V} tokens x {D} dims -> {out_dir}/{{vectors.tsv,metadata.tsv,embeddings.csv,embeddings.npz}}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="weights", help="checkpoint directory (default: weights)")
    ap.add_argument("--out-dir", default="out/embeddings", help="output dir for TSV / CSV / NPZ files")
    a = ap.parse_args()
    export(a.weights, a.out_dir)


if __name__ == "__main__":
    main()
