#!/usr/bin/env python3
"""Generate the README hero diagram assets/architecture.svg for tiny-serve v4.

    python assets/make_architecture.py     # rewrites assets/architecture.svg (no dependencies)
"""
import os, html

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "architecture.svg")
W, H = 1200, 886
SANS = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"
MONO = "ui-monospace, 'SF Mono', Menlo, monospace"
s = []
def add(x): s.append(x)
def esc(t): return html.escape(str(t), quote=True)

def rect(x, y, w, h, fill, stroke=None, rx=10, sw=1.5, dash=None):
    d = f' stroke-dasharray="{dash}"' if dash else ''
    st = f' stroke="{stroke}" stroke-width="{sw}"' if stroke else ''
    add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}"{st}{d}/>')

def text(x, y, t, size=12, fill="#0f172a", weight="400", anchor="start", mono=False, ls=None):
    ff = f' font-family="{MONO}"' if mono else ''
    lsp = f' letter-spacing="{ls}"' if ls else ''
    add(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{fill}" text-anchor="{anchor}"{ff}{lsp}>{esc(t)}</text>')

def lines(x, y, rows, size=11, fill="#1e293b", lh=16.5, mono=False):
    for i, r in enumerate(rows):
        if isinstance(r, tuple):
            t, f, m = r
            text(x, y + i * lh, t, size=size, fill=f, mono=m)
        else:
            text(x, y + i * lh, r, size=size, fill=fill, mono=mono)

def arrow(x1, y1, x2, y2, color="#475569", mark="arr", sw=2.2):
    add(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{sw}" marker-end="url(#{mark})"/>')

def chip(x, y, label, fill, tc, h=26, size=11.5):
    wdt = max(26, len(label) * 6.9 + 16)
    rect(x, y, wdt, h, fill, None, rx=6)
    text(x + wdt / 2, y + h / 2 + 4.2, label, size=size, fill=tc, weight="650", anchor="middle", mono=True)
    return wdt

# ---------------- header
add(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" style="font-family:{SANS};background:#ffffff">')
add('<rect width="1200" height="886" rx="12" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.5"/>')
add('<defs>'
    '<marker id="arr" viewBox="0 0 10 10" refX="8.8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#475569"/></marker>'
    '<marker id="arrAmber" viewBox="0 0 10 10" refX="8.8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#d97706"/></marker>'
    '<marker id="arrTeal" viewBox="0 0 10 10" refX="8.8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#0d9488"/></marker>'
    '</defs>')

text(28, 36, "tiny-serve — an LLM that executes its own tokens", size=21, weight="700", fill="#0f172a")
text(28, 57, "987,776-param Llama-style transformer · vocab 1052 = 1024 BPE + 28 action tokens · context 256 · PyTorch engine + in-browser JS engine (1.88 MB fp16)", size=12, fill="#475569")
rect(916, 16, 256, 26, "#0f172a", None, rx=13)
text(1044, 33, "▶ msanvido.github.io/tinyserve", size=11.5, fill="#ffffff", weight="650", anchor="middle")

# ---------------- band 1: the loop
text(30, 92, "①  THE ENGINE LOOP — one token at a time", size=13.5, weight="700", fill="#334155")
# box 1 context
rect(30, 102, 208, 196, "#f8fafc", "#94a3b8", rx=10, sw=1.5)
text(44, 126, "CONTEXT (active tokens)", size=12.5, weight="700", fill="#0f172a")
lines(44, 148, [
    "prompt tokens",
    "+ emitted tokens",
    "+ injected observations",
    "   =v;   =ERR:div0;  =ERR:neg;",
    "+ prose & <exec> blocks",
    "|",
    "|  after <end>: ISA opcodes",
    "|  rewound, only =v; kept",
], size=11, fill="#334155", lh=17)
# box 2 model
rect(258, 102, 232, 196, "#eff6ff", "#3b82f6", rx=10, sw=1.6)
text(272, 126, "TRANSFORMER", size=12.5, weight="700", fill="#1d4ed8")
text(272, 141, "987,776 params", size=11.5, weight="650", fill="#1d4ed8", mono=True)
lines(272, 163, [
    "4 layers · d128 · 4 heads · RoPE",
    "RMSNorm · SwiGLU · tied emb",
    "ctx 256 · fp32 3.9 MB (1.88 fp16)",
    "vocab = 1024 BPE + 28 action tokens",
], size=11, fill="#1e293b", lh=17)
text(272, 245, "→ next-token logits", size=11.5, weight="700", fill="#1d4ed8", mono=True)
text(272, 263, "controller: greedy · sampling · guards", size=10.5, fill="#475569")
text(272, 279, "0 speculative tool calls", size=10.5, fill="#475569")
# box 3 mask + mode
rect(510, 102, 256, 196, "#f5f3ff", "#7c3aed", rx=10, sw=1.6)
text(524, 126, "MODE + STATIC MASK", size=12.5, weight="700", fill="#5b21b6")
lines(524, 148, [
    "TEXT mode : prose free, <exec> opens ISA",
    "EXEC mode : valid_ids() static ISA grammar",
    "   stack arity · digit/local ranges · budgets",
    "   <call> name trie over registered tools",
    "   faults NOT masked  →  =ERR:div0;  =ERR:ovf;",
    "   =ERR:neg;   (the model reads faults honestly)",
    "0 speculative tool calls · depth ≤ 3 · stack ≤ 16",
], size=10.6, fill="#1e293b", lh=17)
# box 4 interpreter
rect(786, 102, 384, 196, "#ecfdf5", "#10b981", rx=10, sw=1.6)
text(800, 126, "INLINE STACK INTERPRETER", size=12.5, weight="700", fill="#047857")
text(800, 143, "runs every action token the moment it is generated", size=10.8, fill="#065f46")
lines(800, 162, [
    "<exec> … <end>   enter / exit EXEC mode",
    "signed i32 ALU  + − × ÷ rem sqrt pow abs neg",
    "stack  <dup> <swap> <drop> · 8 i32 locals",
    "<if> <else> <end> · <i32.eqz> <i32.lt>",
    "tools  <call:double|inc|sq|mix|probe>",
    "       + dynamic  <call> name  (prompt-declared)",
    "<print> → =v;    faults → =ERR:div0; =ERR:ovf; =ERR:neg;",
], size=10.6, fill="#065f46", lh=17, mono=False)

arrow(238, 200, 258, 200)
arrow(490, 200, 510, 200)
arrow(766, 200, 786, 200)

# feedback arrow: interpreter -> context (amber), label on it
add('<path d="M 978 298 L 978 322 L 134 322 L 134 300" fill="none" stroke="#d97706" stroke-width="2.4" marker-end="url(#arrAmber)"/>')
rect(300, 308, 516, 26, "#fef3c7", "#f59e0b", rx=13, sw=1.2)
text(558, 325, "append emitted token + injected observation  (=v; or =ERR:…;)  →  next tokens condition on it", size=11, weight="650", fill="#92400e", anchor="middle")

# compaction teal bar
rect(30, 346, 1140, 40, "#f0fdfa", "#5eead4", rx=8, sw=1.3)
text(558, 371, "✂  on top-level <end>: CONTEXT COMPACTION — rewind context to before <exec>, keep only =v; observations   ·   collatz: 13 => 220 → 43 active positions (177 ISA tokens evicted)", size=11.2, fill="#115e59", weight="600", anchor="middle")

# ---------------- band 2: trace + capability cards
text(30, 418, "②  ONE TOKEN-BY-TOKEN TRACE  — grey prompt · blue mode switches · purple action opcodes · amber injected observation · green prose", size=13.5, weight="700", fill="#334155")
rect(30, 428, 1140, 200, "#fbfcfe", "#cbd5e1", rx=10, sw=1.3)
text(46, 452, "prompt:", size=11.5, fill="#64748b", weight="650")
text(98, 452, '"compute the root of 4"', size=12.5, fill="#0f172a", weight="700", mono=True)

chips = [
    ("Compute ", "text", "TEXT"),
    ("<exec>", "mode", "EXEC · []"),
    ("<i32.const>4", "act", "stack [4]"),
    ("<i32.sqrt>", "act", "stack [2]"),
    ("<print>", "act", "[] · emits =2;"),
    ("=2;", "obs", "injected obs"),
    ("<end>", "mode", "TEXT (compacted)"),
    ("The answer is 2.", "prose", "prose, reads =2;"),
]
CF = {"text": ("#e2e8f0", "#0f172a"), "mode": ("#dbeafe", "#1d4ed8"), "act": ("#ede9fe", "#5b21b6"),
      "obs": ("#fef3c7", "#92400e"), "prose": ("#dcfce7", "#166534")}
x = 46
for label, kind, sub in chips:
    f, tc = CF[kind]
    wdt = max(30, len(label) * 6.9 + 16, len(sub) * 5.9 + 14)
    chip(x, 466, label, f, tc, )
    text(x + wdt / 2, 510, sub, size=9.6, fill="#475569", anchor="middle", mono=True)
    x += wdt + 6

# three mini cards inside band 2? we'll put them below (separate band)
text(46, 548, "stack →", size=10.5, fill="#64748b", weight="650")
text(46, 566, "the interpreter owns the state (stack, 8 locals) and the observations", size=10.8, fill="#64748b")
text(46, 584, "the model only emits tokens; it never computes — it reads =2; and answers in prose", size=10.8, fill="#64748b")
# side note: modes legend
text(610, 548, "colors:", size=10.5, fill="#64748b", weight="650")
lx = 656
for k, name in [("text", "prompt"), ("mode", "mode switch"), ("act", "action opcode"), ("obs", "observation"), ("prose", "prose answer")]:
    f, tc = CF[k]
    rect(lx, 538, 12, 12, f, tc, rx=3, sw=0.8)
    text(lx + 16, 548, name, size=10.5, fill="#475569")
    lx += 24 + len(name) * 5.5
# capability mini cards
cards = [
    ("fault recovery  (observable runtime faults)", "quad: 1 0 4 =>", "… <i32.sqrt> → =ERR:neg; <end>", "\"No real roots.\" — the fault is an observation, not a guess", "#fef2f2", "#fca5a5", "#991b1b"),
    ("dynamic tool  (name never seen in training)", "<call>test</call>  (python --tool test=10)", "<exec><call>test<i32.const>4<i32.add><print>=14;<end>", "\"The answer is 14.\"   (test, gizmo, zork, magic: 5/5)", "#faf5ff", "#c4b5fd", "#5b21b6"),
    ("causal observation loop  (binary search)", "search: 0..63 =>   --secret 41", "probe 31→0 · 47→2 · 39→0 · 43→2 · 41→1 → print 41", "each probe result =v; is read back from the context (16/16)", "#f0fdfa", "#5eead4", "#115e59"),
]
cx = 30
for title, p, t1, t2, f, st, tc in cards:
    rect(cx, 632, 372, 80, f, st, rx=8, sw=1.2)
    text(cx + 12, 650, title, size=11.2, weight="700", fill=tc)
    text(cx + 12, 666, p, size=10.3, fill="#1e293b", mono=True, weight="650")
    text(cx + 12, 684, t1, size=9.6, fill="#475569", mono=True)
    text(cx + 12, 700, t2, size=9.6, fill="#475569")
    cx += 384

# ---------------- band 3 training & deployment
text(30, 742, "③  TRAINING & DEPLOYMENT", size=13.5, weight="700", fill="#334155")
tb = [
    ("BASE → EXTEND VOCAB", "#eff6ff", "#3b82f6", "#1d4ed8", [
        "TinyStories base: 984,192 params",
        "vocab 1024 · val 1.448 (ppl 4.25)",
        "copy rows, add 28 action rows (tied)",
        "→ 987,776 params · vocab 1052"]),
    ("SFT · loss-masked, example-aligned", "#eef2ff", "#6366f1", "#3730a3", [
        "12 core families + 4 stack algorithms",
        "(gcd · quad · sort3 · collatz)",
        "+ ~21% prose replay from base.pt",
        "ignore_index=−100 on prompt + =obs;"]),
    ("GRPO RL · interpreter reward", "#fff1f2", "#e11d48", "#9f1239", [
        "verifiable reward, observation-masked,",
        "SFT anchor · ~38 s CPU",
        "unseen fn(a+b) op c: 7/80 → 80/80",
        "+ 20/20 zero-shot sq(a+b)*c"]),
    ("DEPLOY", "#ecfdf5", "#10b981", "#047857", [
        "export_web.py → 1.88 MB fp16",
        "→ JS engine in docs/ (15/15 parity)",
        "→ GitHub Pages live demo",
        "PyTorch: tinyserve/ (tests + CI)"]),
]
tx = 30
for i, (title, f, st, tc, rows) in enumerate(tb):
    rect(tx, 754, 272, 86, f, st, rx=9, sw=1.4)
    text(tx + 12, 772, title, size=11.2, weight="700", fill=tc)
    lines(tx + 12, 789, rows, size=9.9, fill="#1e293b", lh=13.5)
    if i < len(tb) - 1:
        arrow(tx + 272, 797, tx + 288, 797, sw=2)
    tx += 288

# ---------------- results strip
text(30, 866, "held-out:", size=10.5, fill="#64748b", weight="650")
pills = ["240/240 core tasks", "80/80 stack algos", "12/12 length generalization", "60/60 compositional OOD",
         "16/16 binary search", "144/150 Iris", "10/10 prose retention", "80/80 GRPO RL"]
px = 96
for p in pills:
    wdt = len(p) * 6.2 + 16
    rect(px, 852, wdt, 21, "#ffffff", "#cbd5e1", rx=10.5, sw=1.1)
    text(px + wdt / 2, 866.5, p, size=10.2, fill="#334155", weight="600", anchor="middle")
    px += wdt + 6

add('</svg>')
svg = "\n".join(s)
os.makedirs(os.path.dirname(OUT), exist_ok=True)
open(OUT, "w").write(svg)
print("wrote", OUT, len(svg), "bytes")
