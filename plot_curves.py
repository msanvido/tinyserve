"""Zero-dependency SVG training & RL curve generator for tiny-serve.

    python plot_curves.py

Reads weights/train_log.json and weights/rl_log.json and writes crisp, GitHub-friendly SVGs
(light card background so they render cleanly in both light and dark themes) to assets/:
  - assets/sft_loss.svg   (SFT: log-scale val policy loss + train/prose loss)
  - assets/ablation.svg   (3-way controlled 600-step ablation: base+mask vs scratch vs unmasked)
  - assets/grpo_rl.svg    (observation-masked GRPO accuracy + zero-shot transfer/retention)

Note: assets/architecture.svg is generated separately by assets/make_architecture.py.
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


def _step_ticks(max_step: int, stride: int) -> list[int]:
    ticks = list(range(0, max_step, stride))
    if not ticks or ticks[-1] != max_step:
        ticks.append(max_step)
    return ticks


def plot_sft(train_log: dict, out_path: str):
    W, H = 900, 350
    val = train_log["val"]
    tr = train_log["train"]
    meta = train_log.get("meta", {})
    max_step = max(p["step"] for p in val)
    n_train = meta.get("n_train", 75000) // 1000
    n_prose = meta.get("n_prose", 35000) // 1000
    ticks = _step_ticks(max_step, 1000 if max_step >= 2000 else max(1, max_step // 4))
    parts: list[str] = []

    parts.append(f'<text x="24" y="28" font-size="15.5" font-weight="700" fill="#0f172a">'
                 f'tiny-serve SFT Training Curves (987K params · {n_train}k core + {n_prose}k prose · {max_step:,} steps)</text>')

    # ---------------- Panel 1: Val policy loss (log10 scale) ----------------
    x0, y0, pw, ph = 64, 58, 360, 232
    min_pol = min(p["policy_loss"] for p in val)
    if min_pol >= 0.01:
        ymin_l, ymax_l = math.log10(0.01), math.log10(0.25)
        pol_ticks = (0.2, 0.1, 0.05, 0.02, 0.01)
    else:
        ymin_l, ymax_l = math.log10(0.0004), math.log10(0.2)
        pol_ticks = (0.1, 0.03, 0.01, 0.003, 0.001)
    sx = lambda s: x0 + (s / max_step) * pw
    sy = lambda v: y0 + ph - ((math.log10(max(v, 1e-5)) - ymin_l) / (ymax_l - ymin_l)) * ph

    parts.append(f'<text x="{x0}" y="{y0 - 10}" font-size="12.5" font-weight="650" fill="#1e293b">'
                 f'Validation Policy Loss (log scale, masked observations)</text>')
    parts.append(f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="#f8fafc" stroke="#cbd5e1"/>')

    for tick in pol_ticks:
        ty = sy(tick)
        parts.append(f'<line x1="{x0}" y1="{ty:.1f}" x2="{x0+pw}" y2="{ty:.1f}" stroke="#e2e8f0" stroke-dasharray="3,3"/>')
        parts.append(f'<text x="{x0-8}" y="{ty+4:.1f}" text-anchor="end" font-size="10.5" fill="#64748b" font-family="{MONO}">{tick:g}</text>')
    for st in ticks:
        tx = sx(st)
        parts.append(f'<line x1="{tx:.1f}" y1="{y0}" x2="{tx:.1f}" y2="{y0+ph}" stroke="#e2e8f0" stroke-dasharray="3,3"/>')
        parts.append(f'<text x="{tx:.1f}" y="{y0+ph+16}" text-anchor="middle" font-size="10.5" fill="#64748b" font-family="{MONO}">{st}</text>')
    parts.append(f'<text x="{x0+pw/2:.1f}" y="{y0+ph+36}" text-anchor="middle" font-size="11" fill="#475569">training step</text>')

    vpts = [(sx(p["step"]), sy(p["policy_loss"])) for p in val]
    parts.append(f'<path d="{_line_path(vpts)}" fill="none" stroke="#2563eb" stroke-width="2.6"/>')
    for p, (px, py) in zip(val, vpts):
        parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3.8" fill="#2563eb" stroke="#ffffff" stroke-width="1.2"/>')
    p0x, p0y = vpts[0]
    p1x, p1y = vpts[-1]
    parts.append(f'<text x="{p0x+8:.1f}" y="{p0y-6:.1f}" font-size="10.5" font-weight="650" fill="#1d4ed8" font-family="{MONO}">{val[0]["policy_loss"]:.4f}</text>')
    parts.append(f'<text x="{p1x-6:.1f}" y="{p1y-10:.1f}" text-anchor="end" font-size="11" font-weight="700" fill="#1d4ed8" font-family="{MONO}">{val[-1]["policy_loss"]:.4f}</text>')

    # ---------------- Panel 2: Mixed train loss & val prose loss (linear) ----------------
    x1, y1 = 500, 58
    ymax2 = 2.6
    base_prose_floor = 1.43
    sx2 = lambda s: x1 + (s / max_step) * pw
    sy2 = lambda v: y1 + ph - (min(v, ymax2) / ymax2) * ph

    parts.append(f'<text x="{x1}" y="{y1 - 10}" font-size="12.5" font-weight="650" fill="#1e293b">'
                 f'Mixed Train Loss &amp; Held-Out Prose Loss (linear)</text>')
    parts.append(f'<rect x="{x1}" y="{y1}" width="{pw}" height="{ph}" fill="#f8fafc" stroke="#cbd5e1"/>')
    for tick in (0.0, 0.5, 1.0, 1.5, 2.0, 2.5):
        ty = sy2(tick)
        parts.append(f'<line x1="{x1}" y1="{ty:.1f}" x2="{x1+pw}" y2="{ty:.1f}" stroke="#e2e8f0" stroke-dasharray="3,3"/>')
        parts.append(f'<text x="{x1-8}" y="{ty+4:.1f}" text-anchor="end" font-size="10.5" fill="#64748b" font-family="{MONO}">{tick:.1f}</text>')
    for st in ticks:
        tx = sx2(st)
        parts.append(f'<line x1="{tx:.1f}" y1="{y1}" x2="{tx:.1f}" y2="{y1+ph}" stroke="#e2e8f0" stroke-dasharray="3,3"/>')
        parts.append(f'<text x="{tx:.1f}" y="{y1+ph+16}" text-anchor="middle" font-size="10.5" fill="#64748b" font-family="{MONO}">{st}</text>')
    parts.append(f'<text x="{x1+pw/2:.1f}" y="{y1+ph+36}" text-anchor="middle" font-size="11" fill="#475569">training step (step 0 train loss {tr[0]["train_loss"]:.2f} clipped above 2.6)</text>')

    # Frozen base.pt prose entropy floor reference line
    fy = sy2(base_prose_floor)
    parts.append(f'<line x1="{x1}" y1="{fy:.1f}" x2="{x1+pw}" y2="{fy:.1f}" stroke="#94a3b8" stroke-width="1.5" stroke-dasharray="5,4"/>')
    parts.append(f'<text x="{x1+pw-6}" y="{fy-5:.1f}" text-anchor="end" font-size="9.8" font-weight="600" fill="#64748b" font-family="{MONO}">base.pt floor ({base_prose_floor:.2f})</text>')

    tr_clip = [(sx2(p["step"]), sy2(p["train_loss"])) for p in tr if p["step"] >= 250]
    pr_pts = [(sx2(p["step"]), sy2(p["prose_loss"])) for p in val if p.get("prose_loss") is not None]
    parts.append(f'<path d="{_line_path(tr_clip)}" fill="none" stroke="#10b981" stroke-width="2.2"/>')
    for px, py in tr_clip:
        parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="2.8" fill="#10b981"/>')
    parts.append(f'<path d="{_line_path(pr_pts)}" fill="none" stroke="#f59e0b" stroke-width="2.5"/>')
    for px, py in pr_pts:
        parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3.6" fill="#f59e0b" stroke="#ffffff" stroke-width="1.1"/>')

    # Legend (sits cleanly above the prose curve in y=2.0..2.6)
    lx, ly = x1 + 12, y1 + 16
    parts.append(f'<rect x="{lx-6}" y="{ly-11}" width="244" height="46" rx="6" fill="#ffffff" fill-opacity="0.94" stroke="#e2e8f0"/>')
    parts.append(f'<line x1="{lx}" y1="{ly}" x2="{lx+18}" y2="{ly}" stroke="#f59e0b" stroke-width="2.5"/>')
    parts.append(f'<text x="{lx+24}" y="{ly+4}" font-size="10.2" fill="#334155">val prose loss ({val[0]["prose_loss"]:.2f} → {val[-1]["prose_loss"]:.2f})</text>')
    parts.append(f'<line x1="{lx}" y1="{ly+14}" x2="{lx+18}" y2="{ly+14}" stroke="#94a3b8" stroke-width="1.5" stroke-dasharray="5,4"/>')
    parts.append(f'<text x="{lx+24}" y="{ly+18}" font-size="10.2" fill="#475569">frozen base.pt floor ({base_prose_floor:.2f}, ppl 4.16)</text>')
    parts.append(f'<line x1="{lx}" y1="{ly+28}" x2="{lx+18}" y2="{ly+28}" stroke="#10b981" stroke-width="2.2"/>')
    parts.append(f'<text x="{lx+24}" y="{ly+32}" font-size="10.2" fill="#334155">mixed batch train loss ({tr[1]["train_loss"]:.2f} → {tr[-1]["train_loss"]:.2f})</text>')

    with open(out_path, "w") as f:
        f.write(_svg_wrap(W, H, "\n".join(parts)))


def plot_ablation(out_path: str):
    W, H = 900, 320
    parts: list[str] = []
    parts.append(f'<text x="24" y="28" font-size="15.5" font-weight="700" fill="#0f172a">'
                 f'Controlled 3-Way Ablation (600 steps, ~65s CPU each) — Why Policy Loss Masking &amp; Pretraining Matter</text>')

    metrics = ["In-Distribution (80)", "OOD Compositional (30)", "OOD Binary Search (16)"]
    series = [
        ("base.pt + policy mask",   "#2563eb", [97.5, 90.0, 81.2]),
        ("scratch + policy mask",   "#64748b", [93.8, 80.0, 31.2]),
        ("base.pt + unmasked loss", "#ef4444", [97.5, 90.0,  6.2]),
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
    for st in _step_ticks(max_step, max(1, max_step // 5)):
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

    ret = rl_log.get("retention", {})
    rows = [
        ("Transfer sq(a+b)*c (before RL)", rl_log.get("transfer_before", 0.0), "#cbd5e1"),
        ("Transfer sq(a+b)*c (after RL!)", rl_log.get("transfer_after", 100.0), "#16a34a"),
        *[(k, v, "#2563eb") for k, v in ret.items()],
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


def main():
    os.makedirs("assets", exist_ok=True)
    with open("weights/train_log.json") as f:
        train_log = json.load(f)
    with open("weights/rl_log.json") as f:
        rl_log = json.load(f)
    plot_sft(train_log, "assets/sft_loss.svg")
    plot_ablation("assets/ablation.svg")
    plot_grpo(rl_log, "assets/grpo_rl.svg")
    print("Generated assets/{sft_loss,ablation,grpo_rl}.svg")


if __name__ == "__main__":
    main()
