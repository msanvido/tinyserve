#!/usr/bin/env python3
"""Generate the VM architecture diagram assets/vm_architecture.svg (+ optional PNG via Chrome).

    python assets/make_vm_architecture.py

Shows the standard Llama-style transformer decoder (RMSNorm, RoPE masked self-attention, residuals,
SwiGLU MLP, final RMSNorm, tied LM head), static valid_ids() grammar masking, context/KV cache and
<end> compaction, persistent VM state (stack, locals, RAM), and BOTH TEXT-mode and EXEC-mode paths
with exact observation injection loops. Pure stdlib (zero Python package dependencies).
"""
from __future__ import annotations

import html
import os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "vm_architecture.svg")

W, H = 1720, 1268
SANS = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"
MONO = "ui-monospace, 'SF Mono', Menlo, monospace"

s: list[str] = []


def add(x: str):
    s.append(x)


def esc(t) -> str:
    return html.escape(str(t), quote=True)


def rect(x, y, w, h, fill, stroke=None, rx=10, sw=1.5, dash=None, shadow=False):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    st = f' stroke="{stroke}" stroke-width="{sw}"' if stroke else ""
    fl = ' filter="url(#soft)"' if shadow else ""
    add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}"{st}{d}{fl}/>')


def text(x, y, t, size=12, fill="#0f172a", weight="400", anchor="start", mono=False):
    ff = f' font-family="{MONO}"' if mono else ""
    add(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{fill}" text-anchor="{anchor}"{ff}>{esc(t)}</text>')


def lines(x, y, rows, size=11.5, fill="#334155", lh=16.5, mono=False, weight="400"):
    for i, r in enumerate(rows):
        text(x, y + i * lh, r, size=size, fill=fill, mono=mono, weight=weight)


def arrow(x1, y1, x2, y2, color="#475569", mark="arr", sw=2.2, dash=None):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    add(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{sw}"{d} marker-end="url(#{mark})"/>')


def path(d_str: str, color="#475569", mark="arr", sw=2.2, dash=None, fill="none"):
    da = f' stroke-dasharray="{dash}"' if dash else ""
    me = f' marker-end="url(#{mark})"' if mark else ""
    add(f'<path d="{d_str}" fill="{fill}" stroke="{color}" stroke-width="{sw}"{da} stroke-linejoin="round"{me}/>')


def chip(x, y, label, fill, tc, h=25, size=11, stroke=None):
    wdt = max(24, len(label) * 6.5 + 14)
    rect(x, y, wdt, h, fill, stroke, rx=6, sw=1.2)
    text(x + wdt / 2, y + h / 2 + 4, label, size=size, fill=tc, weight="650", anchor="middle", mono=True)
    return wdt


def chip_row(x, y, labels, kind="bpe", h=25, size=11, gap=5):
    styles = {
        "bpe": ("#e0f2fe", "#075985", "#7dd3fc"),
        "exec": ("#ede9fe", "#5b21b6", "#c4b5fd"),
        "isa": ("#fef3c7", "#92400e", "#fcd34d"),
        "obs": ("#dcfce7", "#166534", "#86efac"),
        "err": ("#fee2e2", "#991b1b", "#fca5a5"),
        "out": ("#dcfce7", "#166534", "#86efac"),
    }
    f, tc, st = styles[kind]
    cx = x
    for lab in labels:
        wdt = chip(cx, y, lab, f, tc, h=h, size=size, stroke=st)
        cx += wdt + gap
    return cx - x


def panel_header(x, y, w, title, sub, fill, stroke, title_color="#0f172a"):
    rect(x, y, w, 42, fill, None, rx=9)
    rect(x, y + 28, w, 14, fill, None, rx=0)
    text(x + 14, y + 20, title, size=14, weight="700", fill=title_color)
    if sub:
        text(x + 14, y + 35, sub, size=10.5, fill="#475569")


# ------------------------------------------------------------------ SVG document + defs
add(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" style="font-family:{SANS};background:#ffffff">')
add(f'<rect width="{W}" height="{H}" fill="#f8fafc"/>')
add('''<defs>
  <filter id="soft" x="-5%" y="-5%" width="110%" height="115%">
    <feDropShadow dx="0" dy="1.5" stdDeviation="2.5" flood-color="#0f172a" flood-opacity="0.07"/>
  </filter>
  <marker id="arr" viewBox="0 0 10 10" refX="8.8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#475569"/></marker>
  <marker id="arrBlue" viewBox="0 0 10 10" refX="8.8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#2563eb"/></marker>
  <marker id="arrOrange" viewBox="0 0 10 10" refX="8.8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#d97706"/></marker>
  <marker id="arrGreen" viewBox="0 0 10 10" refX="8.8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#16a34a"/></marker>
  <marker id="arrPurple" viewBox="0 0 10 10" refX="8.8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#7c3aed"/></marker>
  <marker id="arrRed" viewBox="0 0 10 10" refX="8.8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#dc2626"/></marker>
</defs>''')
rect(10, 10, W - 20, H - 20, "#ffffff", "#e2e8f0", rx=14, sw=1.5)

# ------------------------------------------------------------------ title & legend
text(32, 44, "tiny-serve — Decoder LLM + Deterministic Inline VM", size=26, weight="800", fill="#0f172a")
text(32, 70, "Unified vocabulary: core 1049 = 1024 BPE text + 25 action tokens  ·  VM extension 1055 (+<load>, <store>, 4 bitwise ops)  ·  KV compaction + persistent RAM/locals", size=13, fill="#475569")

legend = [
    ("BPE text token", "#e0f2fe", "#075985"),
    ("<exec> / <end>", "#ede9fe", "#5b21b6"),
    ("ISA opcode", "#fef3c7", "#92400e"),
    ("injected =v; obs", "#dcfce7", "#166534"),
]
lx = 1232
for lab, f, tc in legend:
    wdt = max(30, len(lab) * 6.5 + 16)
    rect(lx, 26, wdt, 23, f, None, rx=11)
    text(lx + wdt / 2, 42, lab, size=10.5, fill=tc, weight="650", anchor="middle")
    lx += wdt + 7

# ------------------------------------------------------------------ ① Context & KV cache (top full width)
rect(30, 92, 1660, 168, "#f8fafc", "#94a3b8", rx=12, sw=1.5, shadow=True)
text(46, 118, "①  CONTEXT & KV CACHE  —  tokens the LLM attends to (past BPE text + ISA tokens + engine-injected observations)", size=14, weight="700", fill="#0f172a")

rect(46, 130, 1120, 118, "#ffffff", "#cbd5e1", rx=9)
text(60, 150, "During <exec> (uncompacted active KV):", size=11.5, weight="650", fill="#475569")
x_after = 60 + chip_row(60, 158, ["Q:", "What", "is", "7", "times", "8", "?"], kind="bpe", size=10.5) + 6
x_after += chip_row(x_after, 158, ["<exec>"], kind="exec", size=10.5) + 6
chip_row(x_after, 158, ["<i32.const>", "7", "<i32.const>", "8", "<i32.mul>"], kind="isa", size=10.5)
# annotate BPE vs ISA brackets under row 1
text(62, 200, "text tokens (ids 0..1023)", size=10, fill="#0369a1")
text(345, 200, "transient ISA opcodes (ids 1024..1054) — evicted from KV on <end>", size=10.5, fill="#b45309", weight="650")

# row 2: print, obs, end, post prose
cx2 = 60 + chip_row(60, 214, ["<print>"], kind="isa", size=10.5) + 8
w_obs = chip(cx2, 214, "=56;", "#dcfce7", "#166534", h=25, size=11, stroke="#16a34a")
cx3 = cx2 + w_obs + 8
cx3 += chip_row(cx3, 214, ["<end>"], kind="exec", size=10.5) + 10
chip_row(cx3, 214, ["The", "answer", "is", "56", "."], kind="bpe", size=10.5)
text(cx2, 250, "injected =v; (keep=True)", size=9.8, fill="#15803d")

# compaction arrow + after box
arrow(1180, 188, 1204, 188, color="#16a34a", mark="arrGreen", sw=2.5)
rect(1210, 130, 464, 118, "#f0fdf4", "#86efac", rx=9, sw=1.5)
text(1224, 150, "After top-level <end> compaction (KV rewind):", size=11.5, weight="700", fill="#15803d")
chip_row(1224, 160, ["Q:", "What", "is", "7", "times", "8", "?"], kind="bpe", size=10.5)
# show compacted short sequence = prompt + =56;
rect(1224, 194, 178, 26, "#e0f2fe", "#7dd3fc", rx=6)
text(1313, 211, "prompt … 8 ?", size=11, fill="#075985", anchor="middle", weight="650", mono=True)
chip(1412, 194, "=56;", "#dcfce7", "#166534", h=26, size=11, stroke="#16a34a")
text(1476, 211, "kept obs only", size=11, fill="#15803d", weight="650")
text(1224, 238, "ISA dropped from KV · =v; kept · RAM/locals untouched", size=10.5, fill="#166534")

# Arrow from Context down into LLM embedding
arrow(290, 260, 290, 294, color="#475569", mark="arr", sw=2.6)
text(302, 283, "token ids + RoPE positions (KV-cached prefill / 1-step decode)", size=11, fill="#475569", weight="600")



# ------------------------------------------------------------------ Row 2 (y=294..690): three columns
# --- Card A: Standard Transformer Decoder (x=30..660)
rect(30, 294, 630, 412, "#ffffff", "#a5b4fc", rx=12, sw=1.6, shadow=True)
panel_header(30, 294, 630, "②  Standard Transformer Decoder (Llama-style LLM)", "Predicts next-token distribution over the unified vocabulary", "#eef2ff", "#a5b4fc")

# Embedding bar
rect(175, 348, 340, 28, "#e0f2fe", "#7dd3fc", rx=6)
text(345, 367, "Token Embedding  E  (tied input/output)", size=12, fill="#075985", weight="650", anchor="middle")

# N× block container
rect(135, 388, 420, 222, "#f5f3ff", "#c4b5fd", rx=10, sw=1.5)
text(541, 406, "× N layers", size=11, fill="#6d28d9", weight="700", anchor="end")
text(147, 406, "1M: N=4, d=128 · 10.5M: N=12, d=256", size=10.5, fill="#6d28d9", weight="600")

# Clean non-crossing residual bypasses in two separate left lanes (x=160 outer, x=184 inner)
path("M 345 442 L 160 442 L 160 486 L 334 486", color="#7c3aed", mark="", sw=1.8)
path("M 345 526 L 184 526 L 184 566 L 334 566", color="#7c3aed", mark="", sw=1.8)
# remove arrowheads on bypass lines by overdrawing small circles at merges (plus symbol sits on top)

rect(215, 412, 260, 24, "#ffffff", "#a78bfa", rx=5)
text(345, 429, "RMSNorm", size=11.5, weight="650", anchor="middle", fill="#5b21b6")
arrow(345, 436, 345, 446, color="#6d28d9", sw=1.6)

rect(200, 448, 290, 28, "#ede9fe", "#8b5cf6", rx=5)
text(345, 466, "Masked Self-Attention (RoPE + KV cache)", size=11.5, weight="650", anchor="middle", fill="#5b21b6")
add('<line x1="345" y1="476" x2="345" y2="478" stroke="#6d28d9" stroke-width="1.6"/>')

add('<circle cx="345" cy="486" r="10" fill="#ffffff" stroke="#7c3aed" stroke-width="1.8"/>')
text(345, 491, "+", size=14, weight="800", fill="#7c3aed", anchor="middle")

rect(215, 499, 260, 22, "#ffffff", "#a78bfa", rx=5)
text(345, 515, "RMSNorm", size=11.5, weight="650", anchor="middle", fill="#5b21b6")
arrow(345, 521, 345, 528, color="#6d28d9", sw=1.6)

rect(200, 530, 290, 28, "#ede9fe", "#8b5cf6", rx=5)
text(345, 548, "SwiGLU FFN (gate / up / down projections)", size=11.5, weight="650", anchor="middle", fill="#5b21b6")

add('<circle cx="345" cy="566" r="10" fill="#ffffff" stroke="#7c3aed" stroke-width="1.8"/>')
text(345, 571, "+", size=14, weight="800", fill="#7c3aed", anchor="middle")
text(345, 599, "RoPE · RMSNorm · SwiGLU · residuals · tied E", size=10.5, fill="#6d28d9", anchor="middle")

arrow(345, 610, 345, 618, sw=2)

# Final norm + LM head row
rect(140, 620, 200, 26, "#eef2ff", "#a5b4fc", rx=6)
text(240, 638, "Final RMSNorm", size=11.5, weight="650", anchor="middle", fill="#3730a3")
arrow(340, 633, 362, 633, sw=2)
rect(365, 620, 165, 26, "#eef2ff", "#a5b4fc", rx=6)
text(447, 638, "LM Head (Eᵀ)", size=11.5, weight="650", anchor="middle", fill="#3730a3")
arrow(345, 646, 345, 656, sw=2)

rect(140, 658, 390, 32, "#1e293b", None, rx=7)
text(335, 679, "Logits over unified vocab  (1049 core / 1055 VM-ext)", size=11.5, fill="#f8fafc", weight="650", anchor="middle", mono=True)

# Clean orthogonal logits wire through gutter x=677 into Softmax bar in Card B (single arrowhead)
path("M 530 674 L 677 674 L 677 362 L 708 362", color="#334155", mark="arr", sw=2.6)

# --- Card B: Grammar Mask & Sampler (x=694..1036, w=342)
rect(694, 294, 342, 412, "#ffffff", "#64748b", rx=12, sw=1.5, shadow=True)
panel_header(694, 294, 342, "③  Grammar Mask & Sampler", "Every candidate token is validated BEFORE sampling", "#f1f5f9", "#64748b")

rect(710, 345, 310, 34, "#1e293b", None, rx=7)
text(865, 367, "Logits → Softmax probabilities", size=12, fill="#f8fafc", weight="650", anchor="middle")

arrow(865, 379, 865, 394, sw=2)

rect(710, 398, 310, 156, "#fffbeb", "#f59e0b", rx=8, sw=1.4)
text(724, 420, "Static Mask  valid_ids()", size=13, weight="750", fill="#92400e")
lines(724, 440, [
    "• TEXT: BPE ids 0..1023 + <exec> (+ <ref>)",
    "• EXEC: stack arity & depth checks",
    "• Immediate grammar (idx 0..7, const≤99999)",
    "• <if> depth ≤ 3, local 0..7",
    "• VM-ext (vocab 1055): <load> needs stack≥1,",
    "  <store> needs stack≥2, bitwise masks",
    "• 0 speculative <call> tool side effects!",
], size=10.5, fill="#78350f", lh=16)

arrow(865, 554, 865, 568, sw=2)
rect(710, 572, 310, 50, "#eef2ff", "#6366f1", rx=8, sw=1.4)
text(865, 592, "Controller (policy head)", size=12.5, weight="700", fill="#3730a3", anchor="middle")
text(865, 610, "Greedy  ·  Temperature + Top-k/Top-p", size=11, fill="#4338ca", anchor="middle")

arrow(865, 622, 865, 636, sw=2.4)
rect(710, 640, 310, 40, "#f0fdf4", "#22c55e", rx=20, sw=1.8)
text(865, 666, "Chosen next token  t", size=13, weight="700", fill="#15803d", anchor="middle", mono=True)

# --- Card C: Observation Injector + Persistent VM State (x=1066..1690, w=624)
rect(1066, 294, 624, 412, "#ffffff", "#16a34a", rx=12, sw=1.6, shadow=True)
panel_header(1066, 294, 624, "④  Observations & Persistent VM State (outside KV)", "VM state persists across <end> blocks; only chosen observations enter context", "#f0fdf4", "#86efac", "#14532d")

rect(1082, 342, 592, 112, "#f0fdf4", "#86efac", rx=8, sw=1.3, dash="5,3")
text(1096, 362, "Observation Injector → appended into Context / KV (LLM reads next step)", size=11.6, weight="700", fill="#15803d")
chip(1096, 370, "=56;", "#dcfce7", "#166534", size=10.5, stroke="#86efac")
text(1096, 410, "<print> kept (in out)", size=9.8, fill="#166534")
chip(1268, 370, "=7;", "#ecfccb", "#3f6212", size=10.5, stroke="#bef264")
text(1268, 410, "<observe> ephemeral", size=9.8, fill="#3f6212")
chip(1446, 370, "=ERR:div0;", "#fee2e2", "#991b1b", size=10.5, stroke="#fca5a5")
text(1446, 410, "fault (kept in context)", size=9.8, fill="#991b1b")
lines(1096, 434, [
    "• <ref> k also injects =locals[k]; (keep=True, no stack push, not in out)",
], size=10.2, fill="#14532d", lh=14)

# 4 state tiles (2x2) below injector
tiles = [
    ("Operand Stack", "≤ 256 i32 · LIFO", ["<dup> <drop> <swap>", "cleared on <exec> entry"], "#fff7ed", "#fb923c"),
    ("8 Persistent Locals", "8 × i32 registers", ["<local.get> / <local.set>", "<ref> peeks without push"], "#fff7ed", "#fb923c"),
    ("256-word RAM (VM-ext)", "ram[0..255] : i32", ["<load> pop addr → push val", "<store> pop val,addr → write"], "#fef3c7", "#f59e0b"),
    ("Control & Budgets", "structured <if>/<else>", ["depth ≤ 3 frames", "MAX_STEPS=2048 · calls≤32"], "#f8fafc", "#94a3b8"),
]
positions = [(1082, 464), (1386, 464), (1082, 574), (1386, 574)]
for (title, sub, rows, f, st), (px, py) in zip(tiles, positions):
    rect(px, py, 288, 100, f, st, rx=8, sw=1.3)
    text(px + 12, py + 21, title, size=12.2, weight="700", fill="#9a3412" if f != "#f8fafc" else "#334155")
    text(px + 12, py + 38, sub, size=10.5, fill="#475569", mono=True)
    lines(px + 12, py + 58, rows, size=10.2, fill="#334155", lh=16)

# ONE clean outer-right green feedback wire from Obs Injector right side -> gutter x=1700 -> Context top-right
path("M 1674 396 L 1700 396 L 1700 148 L 1676 148", color="#16a34a", mark="arrGreen", sw=2.6)

# ------------------------------------------------------------------ Mode Router bar (y=708..766)
path("M 865 680 L 865 724", color="#16a34a", mark="arrGreen", sw=2.6)
rect(30, 728, 1660, 52, "#1e293b", None, rx=10, shadow=True)
text(50, 750, "⑤  TOKEN ROUTER — interpreter mode (in_exec) decides what happens to committed token t", size=13.5, weight="700", fill="#f8fafc")
text(50, 769, "Committed tokens are fed into Interpreter.feed(t) AND decoded into KV (transient ISA bytecode later evicted from KV by <end> compaction).", size=11, fill="#cbd5e1")
text(1655, 760, "t  →  route by in_exec", size=12.5, fill="#86efac", weight="700", anchor="end", mono=True)

path("M 420 780 L 420 798", color="#2563eb", mark="arrBlue", sw=3)
path("M 1300 780 L 1300 798", color="#d97706", mark="arrOrange", sw=3)

# Mode cross-switch arrows in the gap (x=830..890)
arrow(831, 864, 889, 864, color="#7c3aed", mark="arrPurple", sw=2.4)
arrow(889, 916, 831, 916, color="#2563eb", mark="arrBlue", sw=2.4)
text(860, 852, "<exec>", size=10, fill="#6d28d9", weight="700", anchor="middle", mono=True)
text(860, 876, "enter", size=9.5, fill="#6d28d9", anchor="middle")
text(860, 904, "<end>", size=10, fill="#1d4ed8", weight="700", anchor="middle", mono=True)
text(860, 928, "exit", size=9.5, fill="#1d4ed8", anchor="middle")

# ------------------------------------------------------------------ ⑥A TEXT MODE panel (left, blue)
rect(30, 802, 800, 400, "#eff6ff", "#60a5fa", rx=12, sw=1.8, shadow=True)
panel_header(30, 802, 800, "⑥A  TEXT MODE   (in_exec = False)", "Free natural language generation — no ISA execution except <exec>, <ref>", "#dbeafe", "#60a5fa", "#1e3a8a")

rect(48, 858, 246, 132, "#ffffff", "#93c5fd", rx=8, sw=1.3)
text(62, 880, "1. Ordinary BPE token (0..1023)", size=11.8, weight="700", fill="#1d4ed8")
lines(62, 902, [
    "Token appended directly to",
    "context and KV cache.",
    "Model keeps writing English",
    "conditioning on prior text.",
], size=11, fill="#334155", lh=19)

rect(310, 858, 246, 132, "#ffffff", "#c4b5fd", rx=8, sw=1.3)
text(324, 880, "2. <exec> token (id 1038)", size=11.8, weight="700", fill="#6d28d9")
lines(324, 902, [
    "Switches in_exec → True.",
    "Enters deterministic ISA mode.",
    "Bytecode <exec> itself enters",
    "context (later evicted on <end>).",
], size=11, fill="#334155", lh=19)

rect(572, 858, 240, 132, "#ffffff", "#86efac", rx=8, sw=1.3)
text(586, 880, "3. <ref> <0..7> (id 1048)", size=11.8, weight="700", fill="#15803d")
lines(586, 902, [
    "Valid in TEXT mode too!",
    "Reads locals[idx] directly →",
    "injects =v; into context.",
    "No stack push, not in out.",
], size=11, fill="#334155", lh=19)

arrow(294, 924, 308, 924, color="#64748b", sw=1.8)
arrow(556, 924, 570, 924, color="#64748b", sw=1.8)

rect(48, 1006, 764, 122, "#ffffff", "#bfdbfe", rx=9, sw=1.2)
text(62, 1028, "Example A — prose → inline compute handoff:", size=12, weight="700", fill="#1e40af")
cx = 62 + chip_row(62, 1038, ["Q: What", "is 7×8?", "A:"], kind="bpe", size=10.5) + 6
cx += chip_row(cx, 1038, [" Compute"], kind="bpe", size=10.5) + 10
text(cx, 1055, "→", size=13, fill="#2563eb", weight="700")
cx += 20
cx += chip_row(cx, 1038, ["<exec>"], kind="exec", size=10.5)
text(62, 1082, "Mode switch: router sets in_exec = True after committing <exec>. Next token decoded under EXEC grammar.", size=11, fill="#1e3a8a")
text(62, 1104, "Plain prose loop:  token id < 1024  →  KV cache += token  →  back to ① Context & ② LLM for next token", size=11, fill="#2563eb", weight="600")

# Left outer blue dashed loop back to Context (clean x=20 gutter)
text(62, 1168, "Context window: max_seq_len = 256 (1M models) · free BPE tokens stay in KV until <exec> block exits", size=10.8, fill="#1e40af", weight="600")

path("M 30 1090 L 20 1090 L 20 180 L 44 180", color="#2563eb", mark="arrBlue", sw=2.3, dash="5,4")

# ------------------------------------------------------------------ ⑥B EXEC MODE panel (right, amber)
rect(890, 802, 800, 400, "#fff7ed", "#fb923c", rx=12, sw=1.8, shadow=True)
panel_header(890, 802, 800, "⑥B  EXEC MODE — Deterministic VM   (in_exec = True)", "Every committed opcode executes on the VM immediately (interpreter.feed(t))", "#ffedd5", "#fb923c", "#7c2d12")

rect(908, 858, 366, 134, "#ffffff", "#fdba74", rx=8, sw=1.3)
text(922, 879, "Execute on VM (state in ④)", size=11.8, weight="700", fill="#c2410c")
lines(922, 898, [
    "• ALU: <i32.add/sub/mul/div/rem/sqrt/pow>",
    "• VM-ext bitwise: <i32.and/or/xor/popcnt>",
    "• Stack: <i32.const> <dup> <drop> <swap>",
    "• Locals: <local.get/set> (persist)",
    "• RAM (VM-ext): <load> / <store> (persist)",
    "• Control: <if>/<else> · <call>name (tools)",
], size=10.3, fill="#7c2d12", lh=14.8, mono=False)

rect(1288, 858, 384, 134, "#ffffff", "#86efac", rx=8, sw=1.3)
text(1302, 879, "Observations returned to context (→ ④)", size=11.5, weight="700", fill="#15803d")
lines(1302, 898, [
    "• <print>  pop x → out.append(x) + inject =x; (keep)",
    "• <observe> pop x → inject =x; (ephemeral, keep=False)",
    "• <ref> k  no pop/push → inject =locals[k]; (keep)",
    "• fault (div0/ovf/neg) → inject =ERR:…; (kept, traps",
    "  cleanly into observation instead of silent error!)",
], size=10.2, fill="#14532d", lh=18)

rect(908, 1006, 764, 122, "#ffffff", "#fed7aa", rx=9, sw=1.2)
text(922, 1027, "Example B — EXEC execution → observation → compaction → back to TEXT:", size=11.8, weight="700", fill="#9a3412")

# Explicit non-overlapping chip sequence with group gaps
cx = 922
def put(cx, labels, kind, after=8):
    w = chip_row(cx, 1038, labels, kind=kind, size=10)
    return cx + w + after

cx = put(cx, ["<i32.const> 7"], "isa", 6)
cx = put(cx, ["<i32.const> 8", "<i32.mul>"], "isa", 6)
cx = put(cx, ["<print>"], "isa", 10)
text(cx, 1055, "⇒", size=14, fill="#d97706", weight="700")
cx += 20
cx = put(cx, ["=56;"], "obs", 8)
cx = put(cx, ["<end>"], "exec", 10)
text(cx, 1055, "→", size=13, fill="#2563eb", weight="700")
cx += 18
put(cx, ["The", "answer", "is", "56"], "bpe", 0)

lines(922, 1084, [
    "VM stack [56] at <print> → user output=[56] + inject =56; into KV · <end> compacts bytecode to =56; and sets in_exec=False",
    "LLM conditions on … =56; and writes English in TEXT mode (' The answer is 56.').",
], size=10.4, fill="#7c2d12", lh=18)
rect(1452, 1100, 206, 20, "#dcfce7", None, rx=10)
text(1555, 1114, "↺ back to ① Context & ② LLM", size=10, fill="#15803d", weight="700", anchor="middle")
text(922, 1168, "VM state persists in ④: stack (per <exec>) · locals (8 regs) · RAM 256 words · injected obs enter KV", size=10.8, fill="#9a3412", weight="600")

# ------------------------------------------------------------------ footer summary strip
rect(30, 1214, 1660, 30, "#f8fafc", "#e2e8f0", rx=8)
text(860, 1234, "Key invariants:  unified tied softmax head  ·  static grammar mask before decode (vocab_size-aware)  ·  exact deterministic VM (RAM + ALU + locals)  ·  observations condition next token  ·  compaction frees KV, RAM persists",
     size=10.8, fill="#334155", weight="600", anchor="middle")

add("</svg>")
with open(OUT, "w", encoding="utf-8") as f:
    f.write("\n".join(s))
print(f"wrote {OUT} ({os.path.getsize(OUT)} bytes)")
