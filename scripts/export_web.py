"""Export weights/fc.pt + weights/tokenizer.json to a compact static web bundle in docs/.

    python scripts/export_web.py
    python scripts/export_web.py --weights weights_10m --suffix _10m

Outputs:
  - docs/model.bin      : raw IEEE-754 float16 weights (~1.88 MB, tied embeddings stored once)
  - docs/model.json     : model config + ordered tensor manifest (name, shape, byte offset, count)
  - docs/tokenizer.json : copy of weights/tokenizer.json (8.7 KB)

Zero external dependencies beyond torch. The browser engine (docs/tinyllmvm.js) decodes
model.bin directly into Float32Arrays in ~15 ms and runs real 4-layer Llama inference in JS.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from tinyllmvm.isa import ACTION_NAMES, BASE
from tinyllmvm.model import Config, Transformer


def export(weights_dir: str = "weights", out_dir: str = "docs", suffix: str = ""):
    os.makedirs(out_dir, exist_ok=True)
    ck = torch.load(f"{weights_dir}/fc.pt", map_location="cpu", weights_only=False)
    cfg = Config(**{k: v for k, v in ck["config"].items() if k in Config.__dataclass_fields__})
    model = Transformer(cfg)
    model.load_state_dict(ck["model"])
    model.eval()

    # Collect unique tensors (skip lm_head.weight when tied to embed_tokens.weight)
    sd = model.state_dict()
    manifest = []
    chunks = []
    byte_offset = 0
    for name, tensor in sd.items():
        if cfg.tie_embeddings and name == "lm_head.weight":
            continue
        t16 = tensor.detach().cpu().contiguous().to(torch.float16)
        raw = bytes(t16.untyped_storage())
        manifest.append({
            "name": name,
            "shape": list(t16.shape),
            "numel": int(t16.numel()),
            "byte_offset": byte_offset,
            "byte_length": len(raw),
        })
        chunks.append(raw)
        byte_offset += len(raw)

    bin_path = os.path.join(out_dir, f"model{suffix}.bin")
    with open(bin_path, "wb") as f:
        for c in chunks:
            f.write(c)

    meta = {
        "format": "tinyserve-fp16-v1",
        "config": cfg.__dict__,
        "num_params": sum(p.numel() for p in model.parameters()),
        "base_vocab": BASE,
        "action_names": ACTION_NAMES[:max(0, cfg.vocab_size - BASE)],
        "compact_exec": bool(ck.get("compact_exec", False)),
        "total_bytes": byte_offset,
        "tensors": manifest,
    }
    meta_path = os.path.join(out_dir, f"model{suffix}.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    tok_src = os.path.abspath(f"{weights_dir}/tokenizer.json")
    tok_dst = os.path.abspath(os.path.join(out_dir, "tokenizer.json"))
    if tok_src != tok_dst:
        shutil.copyfile(tok_src, tok_dst)
    print(f"Exported {len(manifest)} tensors ({byte_offset / (1024*1024):.2f} MB fp16) -> {bin_path}, {meta_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="weights", help="directory containing fc.pt and tokenizer.json")
    ap.add_argument("--out-dir", default="docs")
    ap.add_argument("--suffix", default="", help="filename suffix, e.g. _10m -> model_10m.bin/.json")
    args = ap.parse_args()
    export(args.weights, args.out_dir, args.suffix)
