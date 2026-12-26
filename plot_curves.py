"""Zero-dependency SVG training & RL curve generator for tiny-serve.

    python plot_curves.py

Reads weights/train_log.json and weights/rl_log.json and writes crisp, GitHub-friendly SVGs
(light card background so they render cleanly in both light and dark themes) to assets/:
  - assets/architecture.svg (clean vector architecture diagram of the mode-switched decode loop)
  - assets/sft_loss.svg     (v4 SFT: log-scale val policy loss + train/prose loss over 4,000 steps)
  - assets/ablation.svg     (3-way controlled 600-step ablation: base+mask vs scratch vs unmasked)
  - assets/grpo_rl.svg      (50-step observation-masked GRPO accuracy + zero-shot transfer/retention)
"""
from __future__ import annotations

import json
import math
import os


FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"
MONO = "ui-monospace, 'SF Mono', Menlo, monospace"


def _svg_wrap(w: int, h: int, body: str) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
        f'style="font-family:{FONT};background:#ffffff;border-radius:10px">\n'
        f'<rect width="{w}" height="{h}" rx="10" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.5"/>\n'
        f'{body}\n</svg>\n'
    )


def _line_path(pts: list[tuple[float, float]]) -> str:
    return " ".join(("M" if i == 0 else "L") + f"{x:.1f},{y:.1f}" for i, (x, y) in enumerate(pts))


def plot_sft(train_log: dict, out_path: str):
    W, H = 900, 350
    val = train_log["val"]
    tr = train_log["train"]
    max_step = max(p["step"] for p in val)
    parts: list[str] = []

    parts.append(f'<text x="24" y="28" font-size="15.5" font-weight="700" fill="#0f172a">'
                 f'tiny-serve v4 SFT Training Curves (988K params · 75k core + 20k algos + 20k prose)</text>')

    # ---------------- Panel 1: Val policy loss (log10 scale) ----------------
    x0, y0, pw, ph = 64, 58, 360, 232
    ymin_l, ymax_l = math.log10(0.0004), math.log10(0.1)
    sx = lambda s: x0 + (s / max_step) * pw
    sy = lambda v: y0 + ph - ((math.log10(max(v, 1e-5)) - ymin_l) / (ymax_l - ymin_l)) * ph

    parts.append(f'<text x="{x0}" y="{y0 - 10}" font-size="12.5" font-weight="650" fill="#1e293b">'
                 f'Validation Policy Loss (log scale, masked observations)</text>')
    parts.append(f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="#f8fafc" stroke="#cbd5e1"/>')

    for tick in (0.1, 0.03, 0.01, 0.003, 0.001):
        ty = sy(tick)
        parts.append(f'<line x1="{x0}" y1="{ty:.1f}" x2="{x0+pw}" y2="{ty:.1f}" stroke="#e2e8f0" stroke-dasharray="3,3"/>')
        parts.append(f'<text x="{x0-8}" y="{ty+4:.1f}" text-anchor="end" font-size="10.5" fill="#64748b" font-family="{MONO}">{tick:g}</text>')
    for st in (0, 1000, 2000, 3000, 4000, max_step):
        if st == 4000 and max_step == 4000:
            continue
        tx = sx(st)
        parts.append(f'<line x1="{tx:.1f}" y1="{y0}" x2="{tx:.1f}" y2="{y0+ph}" stroke="#e2e8f0" stroke-dasharray="3,3"/>')
        parts.append(f'<text x="{tx:.1f}" y="{y0+ph+16}" text-anchor="middle" font-size="10.5" fill="#64748b" font-family="{MONO}">{st}</text>')
    parts.append(f'<text x="{x0+pw/2:.1f}" y="{y0+ph+36}" text-anchor="middle" font-size="11" fill="#475569">training step</text>')

    vpts = [(sx(p["step"]), sy(p["policy_loss"])) for p in val]
    parts.append(f'<path d="{_line_path(vpts)}" fill="none" stroke="#2563eb" stroke-width="2.6"/>')
    for p, (px, py) in zip(val, vpts):
        parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3.8" fill="#2563eb" stroke="#ffffff" stroke-width="1.2"/>')
    # Annotate start & end
    p0x, p0y = vpts[0]
    p1x, p1y = vpts[-1]
    parts.append(f'<text x="{p0x+8:.1f}" y="{p0y-6:.1f}" font-size="10.5" font-weight="650" fill="#1d4ed8" font-family="{MONO}">{val[0]["policy_loss"]:.4f}</text>')
    parts.append(f'<text x="{p1x-6:.1f}" y="{p1y-10:.1f}" text-anchor="end" font-size="11" font-weight="700" fill="#1d4ed8" font-family="{MONO}">{val[-1]["policy_loss"]:.4f}</text>')

    # ---------------- Panel 2: Mixed train loss & val prose loss (linear) ----------------
    x1, y1 = 500, 58
    ymax2 = 2.2
    sx2 = lambda s: x1 + (s / max_step) * pw
    sy2 = lambda v: y1 + ph - (min(v, ymax2) / ymax2) * ph

    parts.append(f'<text x="{x1}" y="{y1 - 10}" font-size="12.5" font-weight="650" fill="#1e293b">'
                 f'Mixed Train Loss &amp; Held-Out Prose Loss (linear)</text>')
    parts.append(f'<rect x="{x1}" y="{y1}" width="{pw}" height="{ph}" fill="#f8fafc" stroke="#cbd5e1"/>')
    for tick in (0.0, 0.5, 1.0, 1.5, 2.0):
        ty = sy2(tick)
        parts.append(f'<line x1="{x1}" y1="{ty:.1f}" x2="{x1+pw}" y2="{ty:.1f}" stroke="#e2e8f0" stroke-dasharray="3,3"/>')
        parts.append(f'<text x="{x1-8}" y="{ty+4:.1f}" text-anchor="end" font-size="10.5" fill="#64748b" font-family="{MONO}">{tick:.1f}</text>')
    for st in (0, 1000, 2000, 3000, 4000, max_step):
        if st == 4000 and max_step == 4000:
            continue
        tx = sx2(st)
        parts.append(f'<line x1="{tx:.1f}" y1="{y1}" x2="{tx:.1f}" y2="{y1+ph}" stroke="#e2e8f0" stroke-dasharray="3,3"/>')
        parts.append(f'<text x="{tx:.1f}" y="{y1+ph+16}" text-anchor="middle" font-size="10.5" fill="#64748b" font-family="{MONO}">{st}</text>')
    parts.append(f'<text x="{x1+pw/2:.1f}" y="{y1+ph+36}" text-anchor="middle" font-size="11" fill="#475569">training step (step 0 train loss {tr[0]["train_loss"]:.2f} clipped above 2.2)</text>')

    tr_clip = [(sx2(p["step"]), sy2(p["train_loss"])) for p in tr if p["step"] >= 250]
    pr_pts = [(sx2(p["step"]), sy2(p["prose_loss"])) for p in val if p.get("prose_loss") is not None]
    parts.append(f'<path d="{_line_path(tr_clip)}" fill="none" stroke="#10b981" stroke-width="2.2"/>')
    for px, py in tr_clip:
        parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="2.8" fill="#10b981"/>')
    parts.append(f'<path d="{_line_path(pr_pts)}" fill="none" stroke="#f59e0b" stroke-width="2.5"/>')
    for px, py in pr_pts:
        parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3.6" fill="#f59e0b" stroke="#ffffff" stroke-width="1.1"/>')

    # Legend
    lx, ly = x1 + 14, y1 + 18
    parts.append(f'<rect x="{lx-6}" y="{ly-12}" width="218" height="36" rx="6" fill="#ffffff" fill-opacity="0.92" stroke="#e2e8f0"/>')
    parts.append(f'<line x1="{lx}" y1="{ly}" x2="{lx+18}" y2="{ly}" stroke="#f59e0b" stroke-width="2.5"/>')
    parts.append(f'<text x="{lx+24}" y="{ly+4}" font-size="10.5" fill="#334155">val prose loss ({val[0]["prose_loss"]:.2f} → {val[-1]["prose_loss"]:.2f})</text>')
    parts.append(f'<line x1="{lx}" y1="{ly+15}" x2="{lx+18}" y2="{ly+15}" stroke="#10b981" stroke-width="2.2"/>')
    parts.append(f'<text x="{lx+24}" y="{ly+19}" font-size="10.5" fill="#334155">mixed batch train loss ({tr[1]["train_loss"]:.2f} → {tr[-1]["train_loss"]:.2f})</text>')

    with open(out_path, "w") as f:
        f.write(_svg_wrap(W, H, "\n".join(parts)))


def plot_ablation(out_path: str):
    W, H = 900, 320
    parts: list[str] = []
    parts.append(f'<text x="24" y="28" font-size="15.5" font-weight="700" fill="#0f172a">'
                 f'Controlled 3-Way Ablation (600 steps, ~65s CPU each) — Why Policy Loss Masking &amp; Pretraining Matter</text>')

    metrics = ["In-Distribution (80)", "OOD Compositional (30)", "OOD Binary Search (16)"]
    series = [
        ("base.pt + policy mask (v3/v4)", "#2563eb", [97.5, 90.0, 81.2]),
        ("scratch + policy mask",         "#64748b", [93.8, 80.0, 31.2]),
        ("base.pt + unmasked (v2 style)", "#ef4444", [97.5, 90.0,  6.2]),
    ]
    x0, y0, pw, ph = 64, 68, 560, 200
    parts.append(f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="#f8fafc" stroke="#cbd5e1"/>')
    for tick in (0, 25, 50, 75, 100):
        ty = y0 + ph - (tick / 100) * ph
        parts.append(f'<line x1="{x0}" y1="{ty:.1f}" x2="{x0+pw}" y2="{ty:.1f}" stroke="#e2e8f0" stroke-dasharray="3,3"/>')
        parts.append(f'<text x="{x0-8}" y="{ty+4:.1f}" text-anchor="end" font-size="10.5" fill="#64748b" font-family="{MONO}">{tick}%</text>')

    gw = pw / len(metrics)
    bw = 38
    gap = 8
    for mi, mlabel in enumerate(metrics):
        gx = x0 + mi * gw + gw / 2
        parts.append(f'<text x="{gx:.1f}" y="{y0+ph+20}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#1e293b">{mlabel}</text>')
        start_x = gx - (3 * bw + 2 * gap) / 2
        for si, (_, col, vals) in enumerate(series):
            v = vals[mi]
            bh = (v / 100) * ph
            bx = start_x + si * (bw + gap)
            by = y0 + ph - bh
            parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw}" height="{bh:.1f}" rx="4" fill="{col}"/>')
            parts.append(f'<text x="{bx+bw/2:.1f}" y="{by-5:.1f}" text-anchor="middle" font-size="10" font-weight="700" fill="{col}" font-family="{MONO}">{v:.1f}%</text>')

    # Right-side legend + key takeaway box
    rx, ry = 648, 72
    parts.append(f'<rect x="{rx}" y="{ry}" width="232" height="192" rx="8" fill="#f8fafc" stroke="#e2e8f0"/>')
    parts.append(f'<text x="{rx+14}" y="{ry+24}" font-size="12" font-weight="700" fill="#0f172a">Legend &amp; Val Policy Loss</text>')
    vloss = ["0.0022", "0.0148 (6.7×)", "0.0031"]
    for i, (label, col, _) in enumerate(series):
        yy = ry + 48 + i * 32
        parts.append(f'<rect x="{rx+14}" y="{yy-10}" width="12" height="12" rx="3" fill="{col}"/>')
        parts.append(f'<text x="{rx+32}" y="{yy}" font-size="11" font-weight="600" fill="#1e293b">{label}</text>')
        parts.append(f'<text x="{rx+32}" y="{yy+13}" font-size="10" fill="#64748b" font-family="{MONO}">val policy loss: {vloss[i]}</text>')
    parts.append(f'<text x="{rx+14}" y="{ry+154}" font-size="10.5" fill="#334155">Unmasked training memorizes</text>')
    parts.append(f'<text x="{rx+14}" y="{ry+169}" font-size="10.5" fill="#334155">which secrets return =1; (6.2%).</text>')
    parts.append(f'<text x="{rx+14}" y="{ry+184}" font-size="10.5" font-weight="650" fill="#1d4ed8">Loss masking → 81.2% (+75 pts).</text>')

    with open(out_path, "w") as f:
        f.write(_svg_wrap(W, H, "\n".join(parts)))


def plot_grpo(rl_log: dict, out_path: str):
    W, H = 900, 340
    ev = rl_log["eval"]
    max_step = max(p["step"] for p in ev)
    parts: list[str] = []

    parts.append(f'<text x="24" y="28" font-size="15.5" font-weight="700" fill="#0f172a">'
                 f'Observation-Masked GRPO Post-Training (50 steps · 37.5s CPU · Zero Teacher Programs)</text>')

    # ---------------- Panel 1: Eval accuracy over GRPO steps ----------------
    x0, y0, pw, ph = 64, 58, 410, 224
    sx = lambda s: x0 + (s / max_step) * pw
    sy = lambda v: y0 + ph - (v / 100.0) * ph

    parts.append(f'<text x="{x0}" y="{y0 - 10}" font-size="12.5" font-weight="650" fill="#1e293b">'
                 f'Greedy Accuracy on 80 Unseen fn(a + b) op c Tasks</text>')
    parts.append(f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="#f8fafc" stroke="#cbd5e1"/>')
    for tick in (0, 25, 50, 75, 100):
        ty = sy(tick)
        parts.append(f'<line x1="{x0}" y1="{ty:.1f}" x2="{x0+pw}" y2="{ty:.1f}" stroke="#e2e8f0" stroke-dasharray="3,3"/>')
        parts.append(f'<text x="{x0-8}" y="{ty+4:.1f}" text-anchor="end" font-size="10.5" fill="#64748b" font-family="{MONO}">{tick}%</text>')
    for st in (0, 10, 20, 30, 40, 50):
        tx = sx(st)
        parts.append(f'<line x1="{tx:.1f}" y1="{y0}" x2="{tx:.1f}" y2="{y0+ph}" stroke="#e2e8f0" stroke-dasharray="3,3"/>')
        parts.append(f'<text x="{tx:.1f}" y="{y0+ph+16}" text-anchor="middle" font-size="10.5" fill="#64748b" font-family="{MONO}">{st}</text>')
    parts.append(f'<text x="{x0+pw/2:.1f}" y="{y0+ph+36}" text-anchor="middle" font-size="11" fill="#475569">GRPO step (group G=8, beta_kl=0.08, sft_anchor=0.6)</text>')

    # Per-function faint lines
    fn_cols = {"sq": "#8b5cf6", "inc": "#10b981", "double": "#f59e0b", "mix": "#ec4899"}
    for fn, col in fn_cols.items():
        fpts = [(sx(p["step"]), sy(100 * p["per"][fn])) for p in ev]
        parts.append(f'<path d="{_line_path(fpts)}" fill="none" stroke="{col}" stroke-width="1.6" stroke-opacity="0.65" stroke-dasharray="4,2"/>')

    # Overall bold line
    opts = [(sx(p["step"]), sy(p["acc"])) for p in ev]
    parts.append(f'<path d="{_line_path(opts)}" fill="none" stroke="#2563eb" stroke-width="3.0"/>')
    for p, (px, py) in zip(ev, opts):
        parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4.2" fill="#2563eb" stroke="#ffffff" stroke-width="1.3"/>')
    parts.append(f'<text x="{opts[0][0]+8:.1f}" y="{opts[0][1]-8:.1f}" font-size="11" font-weight="700" fill="#1d4ed8" font-family="{MONO}">8.8% (SFT)</text>')
    parts.append(f'<text x="{opts[-1][0]-6:.1f}" y="{opts[-1][1]+18:.1f}" text-anchor="end" font-size="11.5" font-weight="700" fill="#1d4ed8" font-family="{MONO}">100.0% (80/80)</text>')

    # Legend inside panel 1
    lx, ly = x0 + 210, y0 + 130
    parts.append(f'<rect x="{lx-8}" y="{ly-14}" width="194" height="82" rx="6" fill="#ffffff" fill-opacity="0.93" stroke="#e2e8f0"/>')
    parts.append(f'<line x1="{lx}" y1="{ly-2}" x2="{lx+18}" y2="{ly-2}" stroke="#2563eb" stroke-width="3"/>')
    parts.append(f'<text x="{lx+24}" y="{ly+2}" font-size="10.5" font-weight="700" fill="#0f172a">Overall (80 tasks)</text>')
    for i, (fn, col) in enumerate(fn_cols.items()):
        yy = ly + 16 + i * 14
        parts.append(f'<line x1="{lx}" y1="{yy-3}" x2="{lx+18}" y2="{yy-3}" stroke="{col}" stroke-width="1.8" stroke-dasharray="4,2"/>')
        parts.append(f'<text x="{lx+24}" y="{yy+1}" font-size="10" fill="#475569">{fn}(a+b) op c</text>')

    # ---------------- Panel 2: Zero-shot transfer & retention horizontal bars ----------------
    x2, y2, w2 = 520, 58, 354
    parts.append(f'<text x="{x2}" y="{y2 - 10}" font-size="12.5" font-weight="650" fill="#1e293b">'
                 f'Zero-Shot Transfer &amp; SFT Retention After GRPO</text>')
    parts.append(f'<rect x="{x2}" y="{y2}" width="{w2}" height="{ph}" rx="6" fill="#f8fafc" stroke="#cbd5e1"/>')

    rows = [
        ("Transfer sq(a+b)*c (before RL)", 0.0, "#cbd5e1"),
        ("Transfer sq(a+b)*c (after RL!)", 100.0, "#16a34a"),
        ("SFT In-Dist (240 tasks)",        99.2, "#2563eb"),
        ("OOD Expr (60 tasks)",           100.0, "#2563eb"),
        ("Binary Search (16 held-out)",   100.0, "#2563eb"),
        ("Dynamic <call> (5 unseen)",     100.0, "#2563eb"),
        ("Prose Retention (10 prompts)",  100.0, "#2563eb"),
    ]
    bar_x = x2 + 178
    bar_max = 128
    for i, (lab, val, col) in enumerate(rows):
        ry = y2 + 24 + i * 29
        lab_esc = lab.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        parts.append(f'<text x="{bar_x-8}" y="{ry+4}" text-anchor="end" font-size="10.5" fill="#1e293b">{lab_esc}</text>')
        parts.append(f'<rect x="{bar_x}" y="{ry-8}" width="{bar_max}" height="15" rx="3" fill="#e2e8f0"/>')
        bw = max(2.0 if val > 0 else 0.0, (val / 100.0) * bar_max)
        parts.append(f'<rect x="{bar_x}" y="{ry-8}" width="{bw:.1f}" height="15" rx="3" fill="{col}"/>')
        parts.append(f'<text x="{bar_x+bar_max+6}" y="{ry+4}" font-size="10.5" font-weight="700" fill="{col if val > 0 else "#64748b"}" font-family="{MONO}">{val:.1f}%</text>')

    with open(out_path, "w") as f:
        f.write(_svg_wrap(W, H, "\n".join(parts)))


def plot_architecture(out_path: str):
    W, H = 900, 444
    parts: list[str] = []
    parts.append(
        '<defs>'
        '<marker id="arr" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">'
        '<path d="M 0 1 L 10 5 L 0 9 z" fill="#475569"/>'
        '</marker>'
        '<marker id="arrAmber" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">'
        '<path d="M 0 1 L 10 5 L 0 9 z" fill="#d97706"/>'
        '</marker>'
        '</defs>'
    )

    parts.append(f'<text x="24" y="30" font-size="16" font-weight="700" fill="#0f172a">'
                 f'tiny-serve Architecture — Mode-Switched Inline Action-Token Execution</text>')

    # Prompt bar at top
    parts.append('<rect x="24" y="46" width="852" height="36" rx="8" fill="#f1f5f9" stroke="#cbd5e1" stroke-width="1.2"/>')
    parts.append('<text x="38" y="69" font-size="11.5" font-weight="700" fill="#475569">PROMPT</text>')
    parts.append(f'<text x="104" y="69" font-size="12" fill="#0f172a" font-family="{MONO}">'
                 f'"Q: Maya buys 12 and 34 apples at 5 each. Total cost? A:"</text>')

    # Arrow down from prompt to Transformer
    parts.append('<line x1="150" y1="82" x2="150" y2="112" stroke="#475569" stroke-width="2" marker-end="url(#arr)"/>')

    # Box 1: Transformer LM
    parts.append('<rect x="24" y="114" width="252" height="104" rx="10" fill="#eff6ff" stroke="#3b82f6" stroke-width="1.6"/>')
    parts.append('<text x="40" y="138" font-size="13" font-weight="700" fill="#1d4ed8">1. Tiny Transformer (988K)</text>')
    parts.append('<text x="40" y="158" font-size="11.5" fill="#1e293b">4-layer Llama · d=128 · RoPE</text>')
    parts.append(f'<text x="40" y="176" font-size="11" fill="#475569" font-family="{MONO}">vocab = 1024 BPE + 28 actions</text>')
    parts.append('<text x="40" y="196" font-size="11" fill="#1d4ed8" font-weight="600">→ outputs next-token logits</text>')

    # Arrow 1 -> 2
    parts.append('<line x1="276" y1="166" x2="318" y2="166" stroke="#475569" stroke-width="2" marker-end="url(#arr)"/>')

    # Box 2: Static ISA Grammar Mask + Controller
    parts.append('<rect x="320" y="114" width="252" height="104" rx="10" fill="#f5f3ff" stroke="#7c3aed" stroke-width="1.6"/>')
    parts.append('<text x="336" y="138" font-size="13" font-weight="700" fill="#5b21b6">2. Static Mask + Controller</text>')
    parts.append('<text x="336" y="158" font-size="11.5" fill="#1e293b">• TEXT mode: free prose + &lt;exec&gt;</text>')
    parts.append('<text x="336" y="175" font-size="11.5" fill="#1e293b">• EXEC mode: valid stack ops</text>')
    parts.append('<text x="336" y="192" font-size="11" fill="#6d28d9" font-weight="600">0 speculative tool calls</text>')
    parts.append('<text x="336" y="207" font-size="10.5" fill="#64748b">picks next valid token t</text>')

    # Arrow 2 -> 3
    parts.append('<line x1="572" y1="166" x2="614" y2="166" stroke="#475569" stroke-width="2" marker-end="url(#arr)"/>')

    # Box 3: Inline Stack Interpreter
    parts.append('<rect x="616" y="114" width="260" height="148" rx="10" fill="#ecfdf5" stroke="#10b981" stroke-width="1.6"/>')
    parts.append('<text x="632" y="138" font-size="13" font-weight="700" fill="#047857">3. Inline Stack Interpreter</text>')
    parts.append('<text x="632" y="158" font-size="11.5" fill="#1e293b">Executes every token immediately:</text>')
    parts.append(f'<text x="632" y="177" font-size="11" fill="#065f46" font-family="{MONO}">• &lt;exec&gt; / &lt;end&gt;  mode switch</text>')
    parts.append(f'<text x="632" y="194" font-size="11" fill="#065f46" font-family="{MONO}">• i32 ALU + stack + 8 locals</text>')
    parts.append(f'<text x="632" y="211" font-size="11" fill="#065f46" font-family="{MONO}">• &lt;call&gt;name  external tools</text>')
    parts.append(f'<text x="632" y="228" font-size="11" fill="#92400e" font-family="{MONO}">• &lt;print&gt;  → "=230;" obs</text>')
    parts.append(f'<text x="632" y="245" font-size="10.5" fill="#64748b" font-family="{MONO}">• faults   → "=ERR:...;"</text>')

    # Feedback loop arrow from Box 3 back to Box 1 (Observation Injection)
    parts.append('<path d="M 616 240 L 150 240 L 150 220" fill="none" stroke="#d97706" stroke-width="2.2" marker-end="url(#arrAmber)"/>')
    parts.append('<rect x="242" y="227" width="316" height="24" rx="12" fill="#fef3c7" stroke="#f59e0b" stroke-width="1.2"/>')
    parts.append('<text x="400" y="243" text-anchor="middle" font-size="11" font-weight="650" fill="#92400e">'
                 'append emitted token + injected observation (=230;)</text>')

    # Live token stream + stack evolution card at bottom
    parts.append('<rect x="24" y="278" width="852" height="148" rx="10" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.2"/>')
    parts.append('<text x="40" y="300" font-size="12" font-weight="700" fill="#0f172a">Example Live Execution (mode switch + stack computation + observation feedback):</text>')

    # Grouped chips with stack states underneath!
    steps = [
        ("Compute ",         "#e2e8f0", "#0f172a", ""),
        ("<exec>",           "#dbeafe", "#1d4ed8", "[]"),
        ("<i32.const>12",    "#ede9fe", "#5b21b6", "[12]"),
        ("<i32.const>34",    "#ede9fe", "#5b21b6", "[12, 34]"),
        ("<i32.add>",        "#ede9fe", "#5b21b6", "[46]"),
        ("<i32.const>5",     "#ede9fe", "#5b21b6", "[46, 5]"),
        ("<i32.mul>",        "#ede9fe", "#5b21b6", "[230]"),
        ("<print>",          "#ede9fe", "#5b21b6", "[]"),
        ("=230;",            "#fef3c7", "#92400e", "obs"),
        ("<end>",            "#dbeafe", "#1d4ed8", "TEXT"),
        ("Total cost is 230.", "#dcfce7", "#166534", ""),
    ]
    cx = 38.0
    cy = 314
    for txt, bg, fg, st in steps:
        cw = max(34.0, len(txt) * 6.2 + 9.5)
        esc = txt.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        parts.append(f'<rect x="{cx:.1f}" y="{cy}" width="{cw:.1f}" height="24" rx="6" fill="{bg}"/>')
        parts.append(f'<text x="{cx + cw/2:.1f}" y="{cy + 16}" text-anchor="middle" font-size="10.0" font-weight="650" fill="{fg}" font-family="{MONO}">{esc}</text>')
        if st:
            st_col = "#92400e" if st == "obs" else ("#1d4ed8" if st == "TEXT" else "#475569")
            parts.append(f'<text x="{cx + cw/2:.1f}" y="{cy + 40}" text-anchor="middle" font-size="9.4" fill="{st_col}" font-family="{MONO}">{st}</text>')
        cx += cw + 3.5

    # Label for stack trace row
    parts.append(f'<text x="40" y="{cy + 40}" font-size="9.5" font-weight="700" fill="#64748b">stack:</text>')

    # 2-row aligned legend inside card
    leg = [
        ("#e2e8f0", "#0f172a", "TEXT mode (unconstrained)", 40, 386),
        ("#dbeafe", "#1d4ed8", "mode switch (<exec> / <end>)", 270, 386),
        ("#ede9fe", "#5b21b6", "action opcodes (executed inline on stack)", 520, 386),
        ("#fef3c7", "#92400e", "engine-injected observation (loss masked)", 40, 408),
        ("#dcfce7", "#166534", "prose answer conditioned on =230;", 360, 408),
    ]
    for bg, fg, label, lx, ly in leg:
        esc = label.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        parts.append(f'<rect x="{lx}" y="{ly-10}" width="11" height="11" rx="3" fill="{bg}" stroke="{fg}" stroke-width="0.8"/>')
        parts.append(f'<text x="{lx+16}" y="{ly}" font-size="10.5" fill="#475569">{esc}</text>')

    with open(out_path, "w") as f:
        f.write(_svg_wrap(W, H, "\n".join(parts)))


def main():
    os.makedirs("assets", exist_ok=True)
    with open("weights/train_log.json") as f:
        train_log = json.load(f)
    with open("weights/rl_log.json") as f:
        rl_log = json.load(f)
    plot_architecture("assets/architecture.svg")
    plot_sft(train_log, "assets/sft_loss.svg")
    plot_ablation("assets/ablation.svg")
    plot_grpo(rl_log, "assets/grpo_rl.svg")
    print("Generated assets/{architecture,sft_loss,ablation,grpo_rl}.svg")


if __name__ == "__main__":
    main()
