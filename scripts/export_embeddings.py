#!/usr/bin/env python3
"""Export token & instruction embeddings from a tinyllmvm checkpoint.

    python scripts/export_embeddings.py                                  # 1M model (default)
    python scripts/export_embeddings.py --weights weights_10m --out-dir out/embeddings_10m --html out/embeddings_10m.html

Writes (standard, zero-extra-dependency formats):
  - <out-dir>/vectors.tsv     : Embedding Projector vectors (tab-separated floats, 1 row per token id 0..1048)
  - <out-dir>/metadata.tsv    : Embedding Projector metadata (headerless; 1st column = label, then id, kind, norm)
                                Drag vectors.tsv + metadata.tsv into https://projector.tensorflow.org/
  - <out-dir>/embeddings.csv  : Spreadsheet/pandas-friendly CSV (id, label, kind, norm, dim_0 ... dim_{d-1})
  - <out-dir>/embeddings.npz  : NumPy arrays `vectors` [V, d] float32, `ids`, `labels`
  - <html>                    : Self-contained interactive PCA scatter viewer with per-token 128-d values
                                and live cosine-similarity neighbors (works from file:// or GitHub Pages).
"""
from __future__ import annotations

import argparse
import csv
import json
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
    esc = "".join(out)
    return esc if esc else "<empty>"


HTML_TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Token &amp; Instruction Embeddings — tinyllmvm</title>
<style>
  :root { --bg:#f5f6f8; --card:#ffffff; --ink:#0f172a; --muted:#64748b; --line:#e2e8f0; --accent:#e11d48; }
  * { box-sizing:border-box; }
  body { margin:0; background:var(--bg); color:var(--ink); font:14px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif; }
  .wrap { max-width:1360px; margin:0 auto; padding:18px 20px 40px; }
  header { display:flex; flex-wrap:wrap; align-items:baseline; justify-content:space-between; gap:10px; margin-bottom:12px; }
  h1 { font-size:20px; margin:0; }
  .links a { color:#2563eb; text-decoration:none; margin-left:12px; font-size:13px; }
  .sub { color:var(--muted); font-size:13px; margin:0 0 14px; }
  .grid { display:grid; grid-template-columns:minmax(0,1fr) 390px; gap:16px; align-items:start; }
  @media (max-width:980px) { .grid { grid-template-columns:1fr; } }
  .card { background:var(--card); border:1.5px solid #d7dbe2; border-radius:12px; padding:14px; }
  .controls { display:flex; flex-wrap:wrap; align-items:center; gap:8px; margin-bottom:10px; }
  input[type="search"] { flex:1; min-width:200px; padding:7px 10px; border:1.5px solid #cbd5e1; border-radius:8px; font:inherit; }
  .chip { border:1.5px solid #cbd5e1; background:#fff; border-radius:999px; padding:4px 10px; font-size:12px; cursor:pointer; display:inline-flex; align-items:center; gap:5px; }
  .chip.off { opacity:0.4; }
  .btn { border:1.5px solid #cbd5e1; background:#f8fafc; border-radius:8px; padding:5px 10px; font:inherit; font-size:12.5px; cursor:pointer; }
  .btn:hover { background:#eef2f7; }
  .dot { width:9px; height:9px; border-radius:50%; display:inline-block; }
  .legend { display:flex; gap:12px; flex-wrap:wrap; font-size:12px; color:var(--muted); margin:4px 0 8px; }
  .plot-box { position:relative; }
  svg#plot { width:100%; height:auto; display:block; background:#fbfdff; border:1px solid var(--line); border-radius:8px; cursor:grab; }
  svg#plot:active { cursor:grabbing; }
  #tip { position:absolute; pointer-events:none; background:rgba(15,23,42,0.92); color:#fff; padding:5px 8px; border-radius:6px; font:12px/1.3 ui-monospace,Menlo,monospace; display:none; z-index:5; }
  #results { margin-top:10px; max-height:240px; overflow:auto; border-top:1px solid var(--line); }
  .res-row { display:flex; align-items:center; gap:8px; padding:5px 6px; border-bottom:1px solid #f1f5f9; cursor:pointer; font-size:12.5px; }
  .res-row:hover { background:#f8fafc; }
  .res-row.sel { background:#fff1f2; }
  .mono { font-family:ui-monospace,"SF Mono",Menlo,monospace; }
  .muted { color:var(--muted); }
  .sel-label { font-size:24px; font-weight:700; word-break:break-all; margin:2px 0 6px; }
  .kv { font-size:12.5px; color:#334155; margin:2px 0; }
  .heat { display:grid; grid-template-columns:repeat(32,1fr); gap:1px; margin:10px 0; }
  .heat div { height:11px; border-radius:2px; }
  .nb { display:flex; justify-content:space-between; align-items:center; width:100%; text-align:left; padding:5px 8px; margin:3px 0; border:1px solid #e2e8f0; background:#fff; border-radius:6px; cursor:pointer; font-size:12.5px; }
  .nb:hover { background:#f8fafc; }
  details { margin-top:10px; }
  summary { cursor:pointer; font-size:13px; color:#2563eb; }
  .vgrid { display:grid; grid-template-columns:repeat(4,1fr); gap:4px 8px; font-size:11px; margin-top:8px; max-height:320px; overflow:auto; }
  .vgrid span { background:#f8fafc; border-radius:4px; padding:2px 5px; }
  h3 { font-size:13.5px; margin:14px 0 4px; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>Token &amp; Instruction Embeddings</h1>
    <div class="links">
      <a href="./index.html">Inspector</a><a href="./chat.html">Chat</a><a href="https://projector.tensorflow.org/" target="_blank" rel="noopener">Embedding Projector</a>
    </div>
  </header>
  <p class="sub" id="subtitle"></p>
  <div class="grid">
    <section class="card">
      <div class="controls">
        <input id="q" type="search" placeholder="Search tokens (e.g. ␣the, add, 1048, 0x0A)…" autocomplete="off">
        <button class="btn" id="focus-ops" title="Zoom and show only the ISA instruction tokens">Focus instructions</button>
        <button class="btn" id="reset">Show all</button>
      </div>
      <div class="controls" id="filters"></div>
      <div class="legend">
        <span class="mono">Click point or result row · wheel to zoom · drag to pan · Esc to reset zoom</span>
      </div>
      <div class="plot-box">
        <svg id="plot" viewBox="0 0 1000 700"></svg>
        <div id="tip"></div>
      </div>
      <div id="results"></div>
    </section>
    <aside class="card" id="detail"></aside>
  </div>
</div>
<script>
const DATA = __DATA_JSON__;
const KINDS = ["instruction", "merge", "byte", "special"];
const COLORS = { instruction: "#e11d48", merge: "#2563eb", byte: "#94a3b8", special: "#7c3aed" };
const N_INSTR = DATA.kinds.filter(x => x === "instruction").length;
const NAMES = { instruction: `instructions (${N_INSTR} opcodes)`, merge: "BPE merges", byte: "single-byte tokens", special: "special" };
const N = DATA.labels.length, D = DATA.d;
const activeKinds = new Set(KINDS);
let query = "", selected = -1, onlyMatches = false;
let vb = [0, 0, 1000, 700];
const plot = document.getElementById("plot");
const tip = document.getElementById("tip");
const NS = "http://www.w3.org/2000/svg";

document.getElementById("subtitle").textContent =
  `${DATA.weights_name} · ${DATA.cfg_desc} · tied embed_tokens [${N}, ${D}] · PCA explains ${DATA.ev[0]}% + ${DATA.ev[1]}% of variance · red = ISA action tokens (ids 1024–${N - 1})`;

// Filter chips
const filtBox = document.getElementById("filters");
for (const k of KINDS) {
  const b = document.createElement("button");
  b.className = "chip";
  b.innerHTML = `<span class="dot" style="background:${COLORS[k]}"></span>${NAMES[k]} (${DATA.kinds.filter(x => x === k).length})`;
  b.onclick = () => {
    if (activeKinds.has(k)) activeKinds.delete(k); else activeKinds.add(k);
    b.classList.toggle("off", !activeKinds.has(k));
    refresh();
  };
  filtBox.appendChild(b);
}

// Build circles once
const circles = [];
const g = document.createElementNS(NS, "g");
plot.appendChild(g);
for (let i = 0; i < N; i++) {
  const c = document.createElementNS(NS, "circle");
  const k = DATA.kinds[i];
  c.setAttribute("cx", DATA.coords[i][0]);
  c.setAttribute("cy", DATA.coords[i][1]);
  c.setAttribute("r", k === "instruction" ? 5.5 : (k === "special" ? 5 : (k === "byte" ? 3 : 3.2)));
  c.setAttribute("fill", COLORS[k]);
  c.setAttribute("fill-opacity", k === "byte" ? 0.65 : 0.85);
  c.style.cursor = "pointer";
  c.addEventListener("mouseenter", (e) => {
    tip.style.display = "block";
    tip.textContent = `${DATA.labels[i]}  (id ${i}, ${k})`;
    moveTip(e);
  });
  c.addEventListener("mousemove", moveTip);
  c.addEventListener("mouseleave", () => { tip.style.display = "none"; });
  c.addEventListener("click", (e) => { e.stopPropagation(); select(i); });
  g.appendChild(c);
  circles.push(c);
}
function moveTip(e) {
  const box = plot.parentElement.getBoundingClientRect();
  tip.style.left = (e.clientX - box.left + 12) + "px";
  tip.style.top = (e.clientY - box.top + 12) + "px";
}

function matches(i) {
  if (!activeKinds.has(DATA.kinds[i])) return false;
  if (!query) return true;
  const q = query.toLowerCase();
  if (q.startsWith("id:")) return String(i) === q.slice(3);
  return DATA.labels[i].toLowerCase().includes(q) || String(i) === q;
}

function applyViewBox() {
  plot.setAttribute("viewBox", vb.map(v => v.toFixed(2)).join(" "));
}

function zoomToIndices(idxs) {
  if (!idxs.length) { vb = [0, 0, 1000, 700]; applyViewBox(); return; }
  let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
  for (const i of idxs) {
    const x = DATA.coords[i][0], y = DATA.coords[i][1];
    if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y;
  }
  const w = Math.max(x1 - x0, 30), h = Math.max(y1 - y0, 30);
  const pad = 0.12;
  const cx = (x0 + x1) / 2, cy = (y0 + y1) / 2;
  let vw = w * (1 + 2 * pad), vh = h * (1 + 2 * pad);
  // keep 1000:700 aspect
  if (vw / vh < 1000 / 700) vw = vh * (1000 / 700); else vh = vw * (700 / 1000);
  vb = [cx - vw / 2, cy - vh / 2, vw, vh];
  applyViewBox();
}

function refresh() {
  const m = [];
  for (let i = 0; i < N; i++) {
    const ok = matches(i);
    if (ok) m.push(i);
    const dim = onlyMatches && !ok;
    circles[i].setAttribute("opacity", dim ? 0.12 : 1);
    circles[i].setAttribute("stroke", i === selected ? "#0f172a" : "none");
    circles[i].setAttribute("stroke-width", i === selected ? 2.4 : 0);
  }
  renderResults();
}

function renderResults() {
  const box = document.getElementById("results");
  const list = [];
  for (let i = 0; i < N; i++) if (matches(i)) list.push(i);
  box.innerHTML = "";
  const cap = Math.min(list.length, 60);
  const head = document.createElement("div");
  head.className = "muted";
  head.style.padding = "6px";
  head.textContent = `${list.length} matching token(s) — showing up to 60:`;
  box.appendChild(head);
  for (let j = 0; j < cap; j++) {
    const i = list[j];
    const r = document.createElement("div");
    r.className = "res-row" + (i === selected ? " sel" : "");
    r.innerHTML = `<span class="dot" style="background:${COLORS[DATA.kinds[i]]}"></span>` +
      `<span class="mono" style="font-weight:600">${esc(DATA.labels[i])}</span>` +
      `<span class="muted mono">id ${i} · ${DATA.kinds[i]} · ‖v‖=${DATA.norms[i].toFixed(3)}</span>`;
    r.onclick = () => select(i);
    box.appendChild(r);
  }
}

function esc(s) { return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;"); }

function norm(v) {
  let s = 0; for (let i = 0; i < v.length; i++) s += v[i] * v[i];
  return Math.sqrt(s) || 1;
}
const VNORM = DATA.vectors.map(norm);

function neighbors(i, k = 12) {
  const a = DATA.vectors[i], na = VNORM[i];
  const scores = [];
  for (let j = 0; j < N; j++) {
    if (j === i) continue;
    const b = DATA.vectors[j];
    let dot = 0; for (let t = 0; t < D; t++) dot += a[t] * b[t];
    scores.push([dot / (na * VNORM[j]), j]);
  }
  scores.sort((x, y) => y[0] - x[0]);
  return scores.slice(0, k);
}

function select(i) {
  selected = i;
  renderDetail();
  refresh();
}

function renderDetail() {
  const box = document.getElementById("detail");
  if (selected < 0) {
    box.innerHTML = `<h3 style="margin-top:0">Select any token</h3><p class="muted">Click a point in the scatter, search above, or click <b>Focus instructions</b> to inspect the ISA opcode vectors.</p>` +
      `<p class="kv">Layout is a 2D PCA projection for overview only; the exact ${D}-d vector and cosine neighbors are computed from raw float weights.</p>`;
    return;
  }
  const v = DATA.vectors[selected], k = DATA.kinds[selected];
  const maxAbs = Math.max(...v.map(x => Math.abs(x)), 1e-6);
  let html = `<div class="kv"><span class="dot" style="background:${COLORS[k]}"></span> <b>${k}</b> · token id <b class="mono">${selected}</b></div>` +
    `<div class="sel-label mono">${esc(DATA.labels[selected])}</div>` +
    `<div class="kv">L2 norm: <b>${DATA.norms[selected].toFixed(4)}</b> · dim = ${D}</div>` +
    `<div class="kv">PCA position: (${DATA.coords[selected][0].toFixed(1)}, ${DATA.coords[selected][1].toFixed(1)})</div>` +
    `<div class="heat">`;
  for (const x of v) {
    const t = Math.max(-1, Math.min(1, x / maxAbs));
    // diverging blue (negative) -> white (0) -> red (positive)
    const r = Math.round(t >= 0 ? 255 : 255 - (-t) * 190);
    const b = Math.round(t <= 0 ? 255 : 255 - t * 190);
    const g = Math.round(255 - Math.abs(t) * 170);
    html += `<div title="${x.toFixed(4)}" style="background:rgb(${r},${g},${b})"></div>`;
  }
  html += `</div><h3>Top 12 nearest tokens (cosine similarity, ${D}-d)</h3>`;
  box.innerHTML = html;
  for (const [sc, j] of neighbors(selected)) {
    const b = document.createElement("button");
    b.className = "nb";
    b.innerHTML = `<span><span class="dot" style="background:${COLORS[DATA.kinds[j]]}"></span> <span class="mono">${esc(DATA.labels[j])}</span></span>` +
      `<span class="mono muted">${sc.toFixed(3)}</span>`;
    b.onclick = () => select(j);
    box.appendChild(b);
  }
  const det = document.createElement("details");
  det.innerHTML = `<summary>Show all ${D} embedding values</summary><div class="vgrid">` +
    v.map((x, idx) => `<span title="dim ${idx}" class="mono">${idx}:${x.toFixed(3)}</span>`).join("") + `</div>`;
  box.appendChild(det);
}

document.getElementById("q").addEventListener("input", (e) => {
  query = e.target.value.trim(); onlyMatches = false; refresh();
});
document.getElementById("q").addEventListener("keydown", (e) => {
  if (e.key === "Enter") {
    for (let i = 0; i < N; i++) if (matches(i)) { select(i); break; }
  }
});
document.getElementById("focus-ops").onclick = () => {
  query = ""; document.getElementById("q").value = "";
  activeKinds.clear(); activeKinds.add("instruction");
  document.querySelectorAll("#filters .chip").forEach((b, i) => b.classList.toggle("off", KINDS[i] !== "instruction"));
  onlyMatches = true;
  const ids = []; for (let i = 0; i < N; i++) if (DATA.kinds[i] === "instruction") ids.push(i);
  zoomToIndices(ids); refresh();
};
document.getElementById("reset").onclick = () => {
  query = ""; document.getElementById("q").value = "";
  activeKinds.clear(); for (const k of KINDS) activeKinds.add(k);
  document.querySelectorAll("#filters .chip").forEach(b => b.classList.remove("off"));
  onlyMatches = false; vb = [0, 0, 1000, 700]; applyViewBox(); refresh();
};

// Wheel zoom & drag pan on viewBox
plot.addEventListener("wheel", (e) => {
  e.preventDefault();
  const rect = plot.getBoundingClientRect();
  const mx = vb[0] + (e.clientX - rect.left) / rect.width * vb[2];
  const my = vb[1] + (e.clientY - rect.top) / rect.height * vb[3];
  const factor = e.deltaY > 0 ? 1.15 : 0.87;
  const nw = Math.min(2500, Math.max(15, vb[2] * factor));
  const nh = nw * (700 / 1000);
  vb = [mx - (mx - vb[0]) * (nw / vb[2]), my - (my - vb[1]) * (nh / vb[3]), nw, nh];
  applyViewBox();
}, { passive: false });
let drag = null;
plot.addEventListener("pointerdown", (e) => { drag = { x: e.clientX, y: e.clientY, vb: [...vb] }; });
window.addEventListener("pointermove", (e) => {
  if (!drag) return;
  const rect = plot.getBoundingClientRect();
  const dx = (e.clientX - drag.x) / rect.width * drag.vb[2];
  const dy = (e.clientY - drag.y) / rect.height * drag.vb[3];
  vb = [drag.vb[0] - dx, drag.vb[1] - dy, drag.vb[2], drag.vb[3]];
  applyViewBox();
});
window.addEventListener("pointerup", () => { drag = null; });
window.addEventListener("keydown", (e) => { if (e.key === "Escape") { vb = [0, 0, 1000, 700]; applyViewBox(); } });

// Initial view: fit coords + slight padding
const xs = DATA.coords.map(c => c[0]), ys = DATA.coords.map(c => c[1]);
const cx = (Math.min(...xs) + Math.max(...xs)) / 2, cy = (Math.min(...ys) + Math.max(...ys)) / 2;
vb = [cx - 500, cy - 350, 1000, 700];
applyViewBox();
refresh();
renderDetail();
</script>
</body>
</html>
"""


def pca_2d(vectors: np.ndarray):
    centered = vectors - vectors.mean(axis=0, keepdims=True)
    u, s, vt = np.linalg.svd(centered, full_matrices=False)
    proj = u[:, :2] * s[:2]
    var = (s ** 2) / (s ** 2).sum()
    # Isotropically scale into [-440, 440] x [-300, 300] around (500, 350)
    mx = np.abs(proj[:, 0]).max() or 1.0
    my = np.abs(proj[:, 1]).max() or 1.0
    scale = min(440.0 / mx, 300.0 / my)
    coords = np.stack([500.0 + proj[:, 0] * scale, 350.0 + proj[:, 1] * scale], axis=1)
    return coords, (round(float(var[0] * 100), 1), round(float(var[1] * 100), 1))


def export(weights_dir: str = "weights", out_dir: str = "out/embeddings",
           html_path: str | None = "docs/embeddings.html"):
    tok = BPETokenizer.load(f"{weights_dir}/tokenizer.json")
    ck = torch.load(f"{weights_dir}/fc.pt", map_location="cpu", weights_only=False)
    cfg = ck["config"]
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
    coords, ev = pca_2d(E)

    os.makedirs(out_dir, exist_ok=True)
    # 1. Embedding Projector TSVs (headerless metadata, first column = label)
    with open(os.path.join(out_dir, "vectors.tsv"), "w", encoding="utf-8") as fv, \
         open(os.path.join(out_dir, "metadata.tsv"), "w", encoding="utf-8") as fm:
        for i in range(V):
            fv.write("\t".join(f"{x:.6f}" for x in E[i]) + "\n")
            fm.write(f"{labels[i]}\t{i}\t{kinds[i]}\t{norms[i]:.4f}\n")

    # 2. CSV (spreadsheet / pandas)
    with open(os.path.join(out_dir, "embeddings.csv"), "w", newline="", encoding="utf-8") as fc:
        w = csv.writer(fc)
        w.writerow(["id", "label", "kind", "norm"] + [f"dim_{j}" for j in range(D)])
        for i in range(V):
            w.writerow([i, labels[i], kinds[i], f"{norms[i]:.6f}"] + [f"{x:.6f}" for x in E[i]])

    # 3. NumPy npz
    np.savez(os.path.join(out_dir, "embeddings.npz"),
             vectors=E, ids=np.arange(V), labels=np.array(labels), kinds=np.array(kinds))

    # 4. Self-contained interactive HTML viewer
    if html_path:
        payload = {
            "weights_name": f"{weights_dir}/fc.pt",
            "cfg_desc": f"{V:,} tokens ({int(cfg.get('d_model'))}d, ctx {cfg.get('max_seq_len')})",
            "d": D,
            "labels": labels,
            "kinds": kinds,
            "norms": [round(float(x), 4) for x in norms],
            "coords": [[round(float(x), 2), round(float(y), 2)] for x, y in coords],
            "vectors": [[round(float(x), 4) for x in row] for row in E],
            "ev": list(ev),
        }
        js = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
        os.makedirs(os.path.dirname(html_path) or ".", exist_ok=True)
        with open(html_path, "w", encoding="utf-8") as fh:
            fh.write(HTML_TEMPLATE.replace("__DATA_JSON__", js))
        print(f"wrote HTML viewer -> {html_path} ({os.path.getsize(html_path) / 1024:.0f} KB)")

    print(f"exported {V} tokens x {D} dims -> {out_dir}/{{vectors.tsv,metadata.tsv,embeddings.csv,embeddings.npz}}")
    print("drag vectors.tsv + metadata.tsv into https://projector.tensorflow.org/ (or open the HTML viewer)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="weights", help="checkpoint directory (default: weights = 1M model)")
    ap.add_argument("--out-dir", default="out/embeddings", help="output dir for TSV / CSV / NPZ files")
    ap.add_argument("--html", default="docs/embeddings.html", help="HTML viewer output path ('' to skip)")
    a = ap.parse_args()
    export(a.weights, a.out_dir, a.html or None)


if __name__ == "__main__":
    main()
