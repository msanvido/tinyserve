/**
 * Shared UI utilities, theme toggle, safe custom-tool parser, and flagship examples
 * for tinyllmvm's GitHub Pages apps (chat.html & index.html).
 */
import { BASE, makeProbeOracle } from "./tinyllmvm.js";

export const DEFAULT_TOOLS_TEXT = [
  "test = 10",
  "magic = 23",
  "gizmo(x) = 3 * x + 2",
  "zork(x) = x * x - 1",
].join("\n");

export const EXAMPLES = [
  {
    label: "Word Problem",
    prompt: "Q: Maya buys 12 and 34 apples at 5 each. Total cost? A:",
    note: "Compiles English into inline stack arithmetic and speaks the computed result.",
  },
  {
    label: "Zero-Shot <call:test>",
    prompt: "<call:test>this function is called when a test value is requested</call> add 4 to the test value",
    note: "Tool name 'test' was never seen in training — invokes test() = 10 and adds 4.",
  },
  {
    label: "9-Step Fibonacci GCD",
    prompt: "gcd: 89 55 =>",
    note: "Length generalization: trained on ≤4 Euclidean steps, solves 9-step Fibonacci GCD zero-shot.",
  },
  {
    label: "9-Step Collatz",
    prompt: "collatz: 13 =>",
    note: "Branching <if>/<else> Collatz loop (trained on ≤8 steps) with context compaction.",
  },
  {
    label: "Binary Search (0..63)",
    prompt: "search: 0..63 =>",
    note: "Interactive loop driven by live <call>probe observations (=0; low, =1; hit, =2; high).",
  },
  {
    label: "Div-by-Zero Fault",
    prompt: "Q: Share 24 apples among 0 friends. How many each? A:",
    note: "Traps division by zero to =ERR:div0; and recovers honestly in English.",
  },
  {
    label: "Verbal OOD (twice × week)",
    prompt: "Q: Maya swam twice per day, how many times did she swim in a week? A:",
    note: "'twice' and 'week' were never paired in training — composes 2 × 7 = 14 zero-shot.",
  },
  {
    label: "RAM Bitwise (<store>/<load>)",
    prompt: "ramset: 120 45 =>",
    note: "Stores operands in persistent 256-word i32 RAM, computes OR/AND/XOR/popcnt into RAM[2..5], and prints the union.",
  },
  {
    label: "Scratchpad <ref> Peek",
    prompt: "recall: 42 =>",
    note: "Persists 42 in local 0, leaves <exec>, then peeks it directly into context with <ref>0 — no stack round-trip.",
  },
  {
    label: "Free Prose (No <exec>)",
    prompt: "the quick fox jumped over",
    maxNew: 36,
    note: "Preserves TinyStories English fluency — stays in TEXT mode with 0 spurious <exec> calls.",
  },
];

export const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

export function escapeHtml(s) {
  return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}

// ------------------------------------------------------------------ 2-state persistent theme toggle
export function initThemeToggle(btn) {
  const meta = document.querySelector('meta[name="color-scheme"]');
  if (!meta) return;
  const mq = window.matchMedia("(prefers-color-scheme: dark)");

  function getStored() {
    try { return localStorage.getItem("color-scheme"); } catch { return null; }
  }
  function setStored(val) {
    try {
      if (val) localStorage.setItem("color-scheme", val);
      else localStorage.removeItem("color-scheme");
    } catch {}
  }
  function apply(stored) {
    meta.content = stored === "light" || stored === "dark" ? stored : "light dark";
  }

  apply(getStored());

  if (btn) {
    btn.addEventListener("click", () => {
      const sysDark = mq.matches;
      const stored = getStored();
      const curDark = stored ? stored === "dark" : sysDark;
      const target = curDark ? "light" : "dark";
      const nextStored = (target === (sysDark ? "dark" : "light")) ? null : target;
      setStored(nextStored);
      apply(nextStored);
    });
  }

  window.addEventListener("storage", (e) => {
    if (e.key === "color-scheme") apply(e.newValue);
  });
}

// ------------------------------------------------------------------ Safe integer arithmetic parser (zero eval)
export function compileSafeExpr(exprSrc, argName = null) {
  const tokens = [];
  let i = 0;
  while (i < exprSrc.length) {
    const ch = exprSrc[i];
    if (/\s/.test(ch)) { i++; continue; }
    if (/[0-9]/.test(ch)) {
      let j = i;
      while (j < exprSrc.length && /[0-9]/.test(exprSrc[j])) j++;
      tokens.push({ t: "num", v: parseInt(exprSrc.slice(i, j), 10) });
      i = j; continue;
    }
    if (/[A-Za-z_]/.test(ch)) {
      let j = i;
      while (j < exprSrc.length && /[A-Za-z0-9_]/.test(exprSrc[j])) j++;
      const ident = exprSrc.slice(i, j);
      if (argName && ident === argName) {
        tokens.push({ t: "arg" });
        i = j; continue;
      }
      throw new Error(`unknown variable '${ident}'`);
    }
    if ("+-*/%()".includes(ch)) { tokens.push({ t: ch }); i++; continue; }
    throw new Error(`unsupported char '${ch}'`);
  }

  let pos = 0;
  const peek = () => tokens[pos];
  const next = () => tokens[pos++];

  function parseExpr() {
    let left = parseTerm();
    while (peek() && (peek().t === "+" || peek().t === "-")) {
      const op = next().t;
      const right = parseTerm();
      const l = left, r = right;
      left = op === "+" ? (x) => l(x) + r(x) : (x) => l(x) - r(x);
    }
    return left;
  }
  function parseTerm() {
    let left = parseUnary();
    while (peek() && (peek().t === "*" || peek().t === "/" || peek().t === "%")) {
      const op = next().t;
      const right = parseUnary();
      const l = left, r = right;
      if (op === "*") left = (x) => l(x) * r(x);
      else if (op === "/") left = (x) => { const d = r(x); if (d === 0) throw new Error("div0"); return Math.trunc(l(x) / d); };
      else left = (x) => { const d = r(x); if (d === 0) throw new Error("div0"); return l(x) % d; };
    }
    return left;
  }
  function parseUnary() {
    if (peek() && peek().t === "-") { next(); const f = parseUnary(); return (x) => -f(x); }
    if (peek() && peek().t === "+") { next(); return parseUnary(); }
    if (peek() && peek().t === "(") {
      next();
      const f = parseExpr();
      if (!peek() || peek().t !== ")") throw new Error("missing ')'");
      next();
      return f;
    }
    const tok = next();
    if (!tok) throw new Error("unexpected end");
    if (tok.t === "num") return () => tok.v;
    if (tok.t === "arg") return (x) => x;
    throw new Error(`unexpected token '${tok.t}'`);
  }

  const fn = parseExpr();
  if (pos !== tokens.length) throw new Error("trailing tokens");
  return fn;
}

export function parseToolsText(src, secret) {
  const tools = { probe: makeProbeOracle(secret) };
  const summary = [];
  const errors = [];
  for (const rawLine of src.split("\n")) {
    const line = rawLine.trim();
    if (!line || line.startsWith("#")) continue;
    const m = line.match(/^([A-Za-z_][A-Za-z0-9_]*)\s*(?:\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*\))?\s*=\s*(.+)$/);
    if (!m) {
      const msg = `invalid: ${line}`;
      summary.push({ label: msg, ok: false });
      errors.push(msg);
      continue;
    }
    const name = m[1], argName = m[2] || null, rhs = m[3].trim();
    try {
      const exprFn = compileSafeExpr(rhs, argName);
      if (argName) {
        tools[name] = (x) => exprFn(x);
        summary.push({ label: `${name}(${argName}) = ${rhs}`, ok: true });
      } else {
        const val = exprFn(0);
        tools[name] = val;
        summary.push({ label: `${name}() = ${val}`, ok: true });
      }
    } catch (e) {
      const msg = `${name}: ${e.message}`;
      summary.push({ label: msg, ok: false });
      errors.push(msg);
    }
  }
  return { tools, summary, errors };
}

// ------------------------------------------------------------------ Token & compaction helpers
export function tokenClass(ev) {
  if (ev.type === "observation") {
    if (ev.isErr) return "tok err";
    return ev.ephemeral ? "tok obs ephemeral" : "tok obs";
  }
  if (ev.piece === "<exec>" || ev.piece === "<end>") return "tok exec-bound";
  if (ev.piece.startsWith("<call")) return "tok call";
  if (ev.id >= BASE) return "tok op";
  if (ev.wasExec) return "tok imm";
  return "tok";
}

export function markLastExecBlockEvicted(container, appendTitle = false) {
  const spans = Array.from(container.querySelectorAll(".tok"));
  let startIdx = -1;
  for (let i = spans.length - 1; i >= 0; i--) {
    if (spans[i].textContent === "<exec>" && !spans[i].classList.contains("evicted")) {
      startIdx = i;
      break;
    }
  }
  if (startIdx < 0) return;
  for (let i = startIdx; i < spans.length; i++) {
    const sp = spans[i];
    const kept = (sp.classList.contains("obs") && !sp.classList.contains("ephemeral")) || sp.classList.contains("err");
    if (!kept) {
      sp.classList.add("evicted");
      if (appendTitle) sp.title += " · evicted from context on <end>";
    }
  }
}
