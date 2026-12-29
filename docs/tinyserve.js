/**
 * tinyserve.js — Pure-JavaScript real neural-network inference engine for tiny-serve v4.
 *
 * Zero dependencies. Runs identically in modern browsers (ES modules) and Node.js:
 *   - BPETokenizer   : byte-level BPE matching tinyserve/tokenizer.py
 *   - TinyModel      : 4-layer Llama transformer (RoPE, RMSNorm, SwiGLU, tied embeddings)
 *                      loading raw IEEE-754 fp16 weights (~1.88 MB) from docs/model.bin
 *   - Interpreter    : 25-opcode WebAssembly-flavoured stack machine + static grammar validator
 *                      (mode-switched <exec>...<end>, <ref> scratchpad context peeks, exact
 *                       BigInt-checked i32, observable faults, and unified <call> <name> tools)
 *   - TinyEngine     : live streaming decode loop yielding tokens, observations, stack/locals,
 *                      and top-5 next-token probabilities for real-time visualization.
 */

export const BASE = 1024;
export const ACTION_NAMES = [
  "<i32.const>", "<i32.add>", "<i32.sub>", "<i32.mul>", "<i32.div>",
  "<i32.eqz>", "<i32.lt>",
  "<local.get>", "<local.set>", "<drop>",
  "<if>", "<else>",
  "<print>", "<end>",
  "<exec>", "<dup>", "<i32.neg>", "<i32.rem>",
  "<i32.sqrt>", "<i32.pow>", "<i32.abs>", "<swap>", "<call>", "<observe>",
  "<ref>",
];
export const ACTION_ID = Object.fromEntries(ACTION_NAMES.map((n, i) => [n, BASE + i]));
export const ID_ACTION = Object.fromEntries(ACTION_NAMES.map((n, i) => [BASE + i, n]));
export const VOCAB_SIZE = BASE + ACTION_NAMES.length; // 1049

// Optional memory / bitwise VM extension (ids 1049..1054, EXT_VOCAB_SIZE = 1055)
export const EXT_ACTION_NAMES = [
  "<load>", "<store>",
  "<i32.and>", "<i32.or>", "<i32.xor>", "<i32.popcnt>",
];
export const ALL_ACTION_NAMES = [...ACTION_NAMES, ...EXT_ACTION_NAMES];
export const EXT_ACTION_ID = Object.fromEntries(EXT_ACTION_NAMES.map((n, i) => [n, BASE + ACTION_NAMES.length + i]));
export const ALL_ACTION_ID = { ...ACTION_ID, ...EXT_ACTION_ID };
export const ALL_ID_ACTION = Object.fromEntries(ALL_ACTION_NAMES.map((n, i) => [BASE + i, n]));
export const EXT_VOCAB_SIZE = BASE + ALL_ACTION_NAMES.length; // 1055
const RAM_SIZE = 256;

const N_LOCALS = 8;
const MAX_STACK = 256;
const MAX_CALLS = 32;
const MAX_STEPS = 2048;
const MAX_DEPTH = 3;
const MAX_DIGITS = 5;
const I32_MIN = -2147483648n;
const I32_MAX = 2147483647n;

const DIGIT_IDS = Array.from({ length: 10 }, (_, i) => 48 + i);
const LOCAL_DIGIT_IDS = Array.from({ length: N_LOCALS }, (_, i) => 48 + i);
const TEXT_IDS = Array.from({ length: BASE }, (_, i) => i);

const BINARY_OPS = new Set([
  "<i32.add>", "<i32.sub>", "<i32.mul>", "<i32.div>", "<i32.rem>", "<i32.pow>", "<i32.lt>",
  "<i32.and>", "<i32.or>", "<i32.xor>",
]);
const UNARY_OPS = new Set(["<i32.eqz>", "<i32.neg>", "<i32.sqrt>", "<i32.abs>", "<i32.popcnt>"]);

// ------------------------------------------------------------------ IEEE-754 float16 decode
function f16ToF32(h) {
  const s = (h & 0x8000) ? -1 : 1;
  const e = (h >> 10) & 0x1f;
  const m = h & 0x3ff;
  if (e === 0) return s * Math.pow(2, -14) * (m / 1024);
  if (e === 31) return m ? NaN : s * Infinity;
  return s * Math.pow(2, e - 15) * (1 + m / 1024);
}

function decodeF16Buffer(buf, byteOffset, numel) {
  const u16 = new Uint16Array(buf, byteOffset, numel);
  const out = new Float32Array(numel);
  for (let i = 0; i < numel; i++) out[i] = f16ToF32(u16[i]);
  return out;
}

// ------------------------------------------------------------------ Byte-level BPE tokenizer
const BPE_PAT = /'(?:s|t|re|ve|m|ll|d)| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+/g;
const UTF8_ENC = new TextEncoder();
const UTF8_DEC = new TextDecoder("utf-8", { fatal: false });

export class BPETokenizer {
  constructor(merges, vocabSize) {
    this.vocabSize = vocabSize;
    this.specialId = vocabSize - 1; // <|endoftext|> = 1023
    this.rank = new Map();
    this._bytes = [];
    for (let i = 0; i < 256; i++) this._bytes.push(new Uint8Array([i]));
    for (let r = 0; r < merges.length; r++) {
      const [a, b] = merges[r];
      this.rank.set((a << 16) | b, r);
      const ba = this._bytes[a], bb = this._bytes[b];
      const merged = new Uint8Array(ba.length + bb.length);
      merged.set(ba, 0);
      merged.set(bb, ba.length);
      this._bytes.push(merged);
    }
    this._bytes.push(new Uint8Array(0)); // special token decodes to ""
    this._cache = new Map();
  }

  _encodeChunk(bytes) {
    let ids = Array.from(bytes);
    while (ids.length >= 2) {
      let bestI = -1, bestR = Infinity;
      for (let i = 0; i < ids.length - 1; i++) {
        const r = this.rank.get((ids[i] << 16) | ids[i + 1]);
        if (r !== undefined && r < bestR) {
          bestR = r;
          bestI = i;
        }
      }
      if (bestI < 0) break;
      ids.splice(bestI, 2, 256 + bestR);
    }
    return ids;
  }

  encode(text) {
    const out = [];
    const matches = text.match(BPE_PAT);
    if (!matches) return out;
    for (const chunk of matches) {
      let hit = this._cache.get(chunk);
      if (!hit) {
        hit = this._encodeChunk(UTF8_ENC.encode(chunk));
        this._cache.set(chunk, hit);
      }
      for (let i = 0; i < hit.length; i++) out.push(hit[i]);
    }
    return out;
  }

  decode(ids) {
    let total = 0;
    const chunks = [];
    for (const id of ids) {
      if (id >= 0 && id < this._bytes.length) {
        const b = this._bytes[id];
        chunks.push(b);
        total += b.length;
      }
    }
    const buf = new Uint8Array(total);
    let off = 0;
    for (const b of chunks) {
      buf.set(b, off);
      off += b.length;
    }
    return UTF8_DEC.decode(buf);
  }
}

// ------------------------------------------------------------------ Exact BigInt i32 helpers
function checkI32(v) {
  if (typeof v === "number") {
    if (!Number.isFinite(v)) throw new TypeError("non-finite tool result");
    v = Math.trunc(v);
  }
  const b = BigInt(v);
  if (b < I32_MIN || b > I32_MAX) throw new RangeError("ovf");
  return Number(b);
}

function truncDiv(a, b) {
  const ba = BigInt(a), bb = BigInt(b);
  if (bb === 0n) throw new Error("div0");
  if (ba === I32_MIN && bb === -1n) throw new RangeError("ovf");
  return Number(ba / bb); // JS BigInt division truncates toward 0!
}

function truncRem(a, b) {
  const ba = BigInt(a), bb = BigInt(b);
  if (bb === 0n) throw new Error("div0");
  return Number(ba % bb); // JS BigInt remainder keeps dividend sign (WASM i32.rem_s)!
}

function i32Pow(a, b) {
  if (b < 0) throw new Error("neg");
  if (b === 0) return 1;
  if (a === 0 || a === 1) return a;
  if (a === -1) return (b & 1) ? -1 : 1;
  if (b >= 32) throw new RangeError("ovf");
  return checkI32(BigInt(a) ** BigInt(b));
}

function i32Sqrt(x) {
  if (x < 0) throw new Error("neg");
  if (x < 2) return x;
  let r = Math.floor(Math.sqrt(x));
  while ((r + 1) * (r + 1) <= x) r++;
  while (r * r > x) r--;
  return r;
}

export function makeProbeOracle(secret) {
  const s = Math.trunc(Number(secret));
  return (x) => (x < s ? 0 : (x === s ? 1 : 2));
}

export const DEFAULT_TOOLS = {
  double: (x) => 2 * x,
  inc: (x) => x + 1,
  sq: (x) => BigInt(x) * BigInt(x),
  mix: (x) => ((((7 * x + 3) % 97) + 97) % 97),
  probe: makeProbeOracle(42),
};

// ------------------------------------------------------------------ 25-Opcode Stack Interpreter
export class Interpreter {
  constructor(tok, tools = null, startInExec = false, vocabSize = VOCAB_SIZE) {
    this.tok = tok;
    this.vocabSize = vocabSize;
    this.tools = new Map();     // bareName -> { fn, arity }
    this._callSeqs = new Map(); // bareName -> number[]
    const merged = { ...DEFAULT_TOOLS, ...(tools || {}) };
    for (const [k, raw] of Object.entries(merged)) {
      const isNum = typeof raw === "number";
      const fn = isNum ? (() => raw) : raw;
      const arity = isNum ? 0 : (fn.length === 0 ? 0 : 1);
      const bare = (k.startsWith("<call:") && k.endsWith(">")) ? k.slice(6, -1) : k;
      if (bare) {
        this.tools.set(bare, { fn, arity });
        this._callSeqs.set(bare, this.tok.encode(bare));
      }
    }
    this.inExec = Boolean(startInExec);
    this.blocks = startInExec ? 1 : 0;
    this.stack = [];
    this.locals = new Array(N_LOCALS).fill(0);
    this.ram = new Array(RAM_SIZE).fill(0);
    this.out = [];
    this.trace = [];
    this.faults = [];
    this.frames = [];
    this.pending = null;
    this.buf = "";
    this.callIds = [];
    this.skipPending = null;
    this.skipBuf = "";
    this.terminated = false;
    this.error = null;
    this.observations = [];
    this._obsKeep = [];
    this.calls = 0;
    this.steps = 0;
  }

  piece(tid) {
    return tid >= BASE ? (ALL_ID_ACTION[tid] || "<?>") : this.tok.decode([tid]);
  }

  decode(ids) {
    return ids.map((i) => this.piece(i)).join("");
  }

  executing() {
    if (!this.inExec) return false;
    for (const f of this.frames) {
      if (!(f.inElse ? !f.taken : f.taken)) return false;
    }
    return true;
  }

  _push(v) {
    if (this.stack.length >= MAX_STACK) throw new Error("stack overflow");
    this.stack.push(checkI32(v));
  }

  _pop() {
    if (!this.stack.length) throw new Error("stack underflow");
    return this.stack.pop();
  }

  _fault(code, opName) {
    this.faults.push(code);
    const obs = `=ERR:${code};`;
    this.trace.push(`${opName} -> ${obs}`);
    this.observations.push(obs);
    this._obsKeep.push(true);
  }

  _execCall(name) {
    const entry = this.tools.get(name);
    if (!entry) throw new Error(`unknown tool '${name}'`);
    this.calls++;
    if (this.calls > MAX_CALLS) throw new Error("call limit");
    if (entry.arity === 0) {
      try {
        const r = checkI32(entry.fn());
        this._push(r);
        this.trace.push(`<call:${name}>() -> ${r}`);
      } catch (e) {
        this._fault(e instanceof RangeError ? "ovf" : "tool", `<call:${name}>`);
      }
    } else {
      const x = this._pop();
      try {
        const r = checkI32(entry.fn(x));
        this._push(r);
        this.trace.push(`<call:${name}>(${x}) -> ${r}`);
      } catch (e) {
        this._fault(e instanceof RangeError ? "ovf" : "tool", `<call:${name}>`);
      }
    }
  }

  _finishImm() {
    if (this.pending === null) return true;
    const kind = this.pending;
    const buf = this.buf, callIds = this.callIds;
    this.pending = null; this.buf = ""; this.callIds = [];

    if (kind === "call") {
      const name = this.tok.decode(callIds).trim();
      if (!name) { this.error = "empty <call> name"; return false; }
      try { this._execCall(name); }
      catch (e) { this.error = `<call>:${name}: ${e.message}`; return false; }
      return true;
    }

    const s = buf.trim();
    if (!s || !/^\d+$/.test(s)) { this.error = `bad immediate '${s}' for ${kind}`; return false; }
    const v = parseInt(s, 10);
    try {
      if (kind === "const") this._push(v);
      else if (kind === "get") {
        if (v < 0 || v >= N_LOCALS) { this.error = `local index out of range: ${v}`; return false; }
        this._push(this.locals[v]);
      } else if (kind === "set") {
        if (v < 0 || v >= N_LOCALS) { this.error = `local index out of range: ${v}`; return false; }
        this.locals[v] = this._pop();
      } else if (kind === "ref") {
        if (v < 0 || v >= N_LOCALS) { this.error = `local index out of range: ${v}`; return false; }
        const val = this.locals[v];
        this.trace.push(`ref ${v} -> ${val}`);
        this.observations.push(`=${val};`);
        this._obsKeep.push(true);
      }
    } catch (e) {
      this.error = `${kind}: ${e.message}`;
      return false;
    }
    return true;
  }

  _exec(name) {
    if (name === "<i32.const>") { this.pending = "const"; this.buf = ""; }
    else if (name === "<local.get>") { this.pending = "get"; this.buf = ""; }
    else if (name === "<local.set>") { this.pending = "set"; this.buf = ""; }
    else if (name === "<call>") { this.pending = "call"; this.callIds = []; }
    else if (name === "<dup>") {
      if (!this.stack.length) throw new Error("stack underflow");
      this._push(this.stack[this.stack.length - 1]);
    } else if (name === "<drop>") { this._pop(); }
    else if (name === "<swap>") {
      if (this.stack.length < 2) throw new Error("stack underflow");
      const n = this.stack.length;
      [this.stack[n - 2], this.stack[n - 1]] = [this.stack[n - 1], this.stack[n - 2]];
    } else if (name === "<i32.neg>") {
      const x = this._pop();
      try { this._push(-BigInt(x)); } catch { this._fault("ovf", name); }
    } else if (name === "<i32.abs>") {
      const x = this._pop();
      const bx = BigInt(x);
      try { this._push(bx < 0n ? -bx : bx); } catch { this._fault("ovf", name); }
    } else if (name === "<i32.sqrt>") {
      const x = this._pop();
      try { this._push(i32Sqrt(x)); } catch { this._fault("neg", name); }
    } else if (name === "<i32.add>") {
      const b = this._pop(), a = this._pop();
      try { this._push(BigInt(a) + BigInt(b)); } catch { this._fault("ovf", name); }
    } else if (name === "<i32.sub>") {
      const b = this._pop(), a = this._pop();
      try { this._push(BigInt(a) - BigInt(b)); } catch { this._fault("ovf", name); }
    } else if (name === "<i32.mul>") {
      const b = this._pop(), a = this._pop();
      try { this._push(BigInt(a) * BigInt(b)); } catch { this._fault("ovf", name); }
    } else if (name === "<i32.div>") {
      const b = this._pop(), a = this._pop();
      try { this._push(truncDiv(a, b)); }
      catch (e) { this._fault(e instanceof RangeError ? "ovf" : "div0", name); }
    } else if (name === "<i32.rem>") {
      const b = this._pop(), a = this._pop();
      try { this._push(truncRem(a, b)); } catch { this._fault("div0", name); }
    } else if (name === "<i32.pow>") {
      const b = this._pop(), a = this._pop();
      try { this._push(i32Pow(a, b)); }
      catch (e) { this._fault(e instanceof RangeError ? "ovf" : "neg", name); }
    } else if (name === "<i32.eqz>") {
      this._push(this._pop() === 0 ? 1 : 0);
    } else if (name === "<i32.lt>") {
      const b = this._pop(), a = this._pop();
      this._push(a < b ? 1 : 0);
    } else if (name === "<observe>") {
      const x = this._pop();
      this.trace.push(`observe ${x}`);
      this.observations.push(`=${x};`);
      this._obsKeep.push(false);
    } else if (name === "<print>") {
      const x = this._pop();
      this.out.push(x);
      this.trace.push(`print ${x}`);
      this.observations.push(`=${x};`);
      this._obsKeep.push(true);
    } else if (name === "<ref>") {
      this.pending = "ref";
      this.buf = "";
    } else if (name === "<load>") {
      const addr = this._pop();
      if (addr < 0 || addr >= RAM_SIZE) throw new Error(`memory address out of range: ${addr}`);
      const val = this.ram[addr];
      this._push(val);
      this.trace.push(`load ${addr} -> ${val}`);
    } else if (name === "<store>") {
      const val = this._pop(), addr = this._pop();
      if (addr < 0 || addr >= RAM_SIZE) throw new Error(`memory address out of range: ${addr}`);
      checkI32(val);
      this.ram[addr] = val;
      this.trace.push(`store ${addr} <- ${val}`);
    } else if (name === "<i32.and>") {
      const b = this._pop(), a = this._pop();
      this._push(a & b);
    } else if (name === "<i32.or>") {
      const b = this._pop(), a = this._pop();
      this._push(a | b);
    } else if (name === "<i32.xor>") {
      const b = this._pop(), a = this._pop();
      this._push(a ^ b);
    } else if (name === "<i32.popcnt>") {
      let u = (this._pop() >>> 0), cnt = 0;
      while (u) { u &= (u - 1); cnt++; }
      this._push(cnt);
    } else {
      throw new Error(`unknown op ${name}`);
    }
  }

  feed(tid) {
    if (this.error !== null) return true;

    if (!this.inExec) {
      if (this.pending === "ref") {
        if (tid >= BASE) { this.error = "expected digit for <ref> in text mode"; return true; }
        const p = this.tok.decode([tid]);
        if (p.length !== 1 || p < "0" || p > "9") { this.error = `expected digit, got '${p}'`; return true; }
        if (parseInt(p, 10) >= N_LOCALS) { this.error = `local index out of range: ${p}`; return true; }
        this.buf = p;
        if (!this._finishImm()) return true;
        return false;
      }
      if (tid < BASE) return false;
      const name = ID_ACTION[tid];
      if (name === "<exec>") {
        this.inExec = true; this.terminated = false; this.blocks++;
        this.stack.length = 0; this.frames.length = 0;
        this.pending = null; this.buf = ""; this.callIds = [];
        this.skipPending = null; this.skipBuf = "";
        return false;
      }
      if (name === "<ref>") {
        this.steps++;
        if (this.steps > MAX_STEPS) { this.error = "step limit"; return true; }
        this.pending = "ref"; this.buf = "";
        return false;
      }
      this.error = `action ${name || tid} outside <exec>`;
      return true;
    }

    if (tid >= BASE) {
      const name = ALL_ID_ACTION[tid];
      if (!name) { this.error = "unknown action"; return true; }
      if (name === "<exec>") { this.error = "nested <exec>"; return true; }
      this.steps++;
      if (this.steps > MAX_STEPS) { this.error = "step limit"; return true; }

      if (name === "<if>" || name === "<else>" || name === "<end>") {
        if (this.executing()) {
          if (this.pending !== null && !this._finishImm()) return true;
        } else if (this.skipPending !== null) {
          if (!this.skipBuf) { this.error = `empty immediate for ${this.skipPending} in skipped branch`; return true; }
          this.skipPending = null; this.skipBuf = "";
        }
        if (name === "<if>") {
          if (this.frames.length >= MAX_DEPTH) { this.error = "if: depth limit"; return true; }
          if (!this.executing()) this.frames.push({ taken: true, inElse: false });
          else if (!this.stack.length) { this.error = "if: no condition on stack"; return true; }
          else this.frames.push({ taken: this.stack.pop() !== 0, inElse: false });
        } else if (name === "<else>") {
          if (!this.frames.length || this.frames[this.frames.length - 1].inElse) {
            this.error = "else: no matching if"; return true;
          }
          this.frames[this.frames.length - 1].inElse = true;
        } else {
          if (this.frames.length) this.frames.pop();
          else { this.inExec = false; this.terminated = true; return true; }
        }
        return false;
      }

      if (!this.executing()) {
        if (this.skipPending !== null) {
          if (!this.skipBuf) { this.error = `empty immediate for ${this.skipPending} in skipped branch`; return true; }
          this.skipPending = null; this.skipBuf = "";
        }
        if (name === "<i32.const>") { this.skipPending = "const"; this.skipBuf = ""; }
        else if (name === "<local.get>") { this.skipPending = "get"; this.skipBuf = ""; }
        else if (name === "<local.set>") { this.skipPending = "set"; this.skipBuf = ""; }
        else if (name === "<call>") { this.skipPending = "call"; this.skipBuf = ""; }
        else if (name === "<ref>") { this.skipPending = "ref"; this.skipBuf = ""; }
        return false;
      }

      if (this.pending !== null) {
        const nf = this.faults.length;
        if (!this._finishImm()) return true;
        if (this.faults.length > nf) return false;
      }
      try { this._exec(name); } catch (e) { this.error = `${name}: ${e.message}`; }
      return this.error !== null;
    }

    // Text token inside <exec>
    if (!this.executing()) {
      if (this.skipPending === null) { this.error = "unexpected text in skipped branch"; return true; }
      if (this.skipPending === "call") { this.skipBuf += this.tok.decode([tid]); return false; }
      const p = this.tok.decode([tid]);
      if (p.length !== 1 || p < "0" || p > "9") { this.error = `expected digit in skipped branch, got '${p}'`; return true; }
      const maxLen = (this.skipPending === "get" || this.skipPending === "set" || this.skipPending === "ref") ? 1 : MAX_DIGITS;
      if (this.skipBuf.length >= maxLen || (this.skipPending === "const" && this.skipBuf === "0")) {
        this.error = "immediate too long in skipped branch"; return true;
      }
      if ((this.skipPending === "get" || this.skipPending === "set" || this.skipPending === "ref") && parseInt(p, 10) >= N_LOCALS) {
        this.error = `local index out of range in skipped branch: ${p}`; return true;
      }
      this.skipBuf += p;
      return false;
    }

    if (this.pending === null) { this.error = `unexpected text '${this.tok.decode([tid])}' inside <exec>`; return true; }
    if (this.pending === "call") {
      this.callIds.push(tid);
      const k = this.callIds.length;
      let exact = null;
      let hasLonger = false;
      for (const [name, seq] of this._callSeqs.entries()) {
        if (seq.length >= k && this.callIds.every((v, i) => seq[i] === v)) {
          if (seq.length === k) exact = name;
          else hasLonger = true;
        }
      }
      if (exact === null && !hasLonger) {
        this.error = `unknown tool prefix '${this.tok.decode(this.callIds)}'`;
        return true;
      }
      if (exact !== null && !hasLonger) {
        this.pending = null;
        this.callIds = [];
        try { this._execCall(exact); }
        catch (e) { this.error = `<call>:${exact}: ${e.message}`; return true; }
      }
      return false;
    }

    const p = this.tok.decode([tid]);
    if (p.length !== 1 || p < "0" || p > "9") { this.error = `expected digit, got '${p}'`; return true; }
    const maxLen = (this.pending === "get" || this.pending === "set" || this.pending === "ref") ? 1 : MAX_DIGITS;
    if (this.buf.length >= maxLen || (this.pending === "const" && this.buf === "0")) {
      this.error = "immediate too long"; return true;
    }
    if ((this.pending === "get" || this.pending === "set" || this.pending === "ref") && parseInt(p, 10) >= N_LOCALS) {
      this.error = `local index out of range: ${p}`; return true;
    }
    this.buf += p;
    if (this.pending === "ref" && !this._finishImm()) return true;
    return false;
  }

  _hasCallableTool(effDepth, effCalls) {
    if (effCalls >= MAX_CALLS || this.tools.size === 0) return false;
    for (const { arity } of this.tools.values()) {
      if ((arity === 0 && effDepth < MAX_STACK) || (arity === 1 && effDepth >= 1)) return true;
    }
    return false;
  }

  validIds() {
    if (this.error !== null) return [];
    if (!this.inExec) {
      if (this.pending === "ref") return [...LOCAL_DIGIT_IDS];
      const out = [...TEXT_IDS, ACTION_ID["<exec>"]];
      if (ACTION_ID["<ref>"] < this.vocabSize && this.steps < MAX_STEPS) out.push(ACTION_ID["<ref>"]);
      return out;
    }
    if (this.steps >= MAX_STEPS) return [];

    if (!this.executing()) {
      let allowed = [];
      if (this.skipPending === "const") {
        const digits = (this.skipBuf.length < MAX_DIGITS && this.skipBuf !== "0") ? DIGIT_IDS : [];
        if (!this.skipBuf) return [...digits];
        allowed = [...digits];
      } else if (this.skipPending === "get" || this.skipPending === "set" || this.skipPending === "ref") {
        if (!this.skipBuf) return [...LOCAL_DIGIT_IDS];
      } else if (this.skipPending === "call") {
        const s = new Set();
        for (const seq of this._callSeqs.values()) for (const id of seq) s.add(id);
        if (!this.skipBuf) return Array.from(s).sort((a, b) => a - b);
        allowed = Array.from(s);
      }
      for (const [name, aid] of Object.entries(ALL_ACTION_ID)) {
        if (aid >= this.vocabSize) continue;
        if (name === "<exec>") continue;
        if (name === "<call>" && this.tools.size === 0) continue;
        if (name === "<if>" && this.frames.length >= MAX_DEPTH) continue;
        if (name === "<else>" && (!this.frames.length || this.frames[this.frames.length - 1].inElse)) continue;
        allowed.push(aid);
      }
      return Array.from(new Set(allowed)).sort((a, b) => a - b);
    }

    let effDepth = this.stack.length;
    let effCalls = this.calls;
    let prefixTokens = [];

    if (this.pending === "call") {
      const k = this.callIds.length;
      let matchedArity = null;
      const nextToks = new Set();
      for (const [name, { arity }] of this.tools.entries()) {
        if (!((arity === 0 && effDepth < MAX_STACK) || (arity === 1 && effDepth >= 1))) continue;
        const seq = this._callSeqs.get(name);
        if (seq.length >= k && this.callIds.every((v, i) => seq[i] === v)) {
          if (k < seq.length) nextToks.add(seq[k]);
          else matchedArity = arity;
        }
      }
      if (matchedArity === null) return Array.from(nextToks).sort((a, b) => a - b);
      prefixTokens = Array.from(nextToks).sort((a, b) => a - b);
      effDepth += matchedArity === 0 ? 1 : 0;
      effCalls += 1;
    } else if (this.pending === "const") {
      const digits = (this.buf.length < MAX_DIGITS && this.buf !== "0") ? DIGIT_IDS : [];
      if (!this.buf) return [...digits];
      if (effDepth >= MAX_STACK) return [...digits];
      prefixTokens = [...digits];
      effDepth += 1;
    } else if (this.pending === "get") {
      if (!this.buf) return [...LOCAL_DIGIT_IDS];
      if (effDepth >= MAX_STACK) return [];
      effDepth += 1;
    } else if (this.pending === "set") {
      if (!this.buf) return [...LOCAL_DIGIT_IDS];
      if (effDepth < 1) return [];
      effDepth -= 1;
    } else if (this.pending === "ref") {
      if (!this.buf) return [...LOCAL_DIGIT_IDS];
    }

    const allowed = [...prefixTokens];
    for (const [name, aid] of Object.entries(ALL_ACTION_ID)) {
      if (aid >= this.vocabSize) continue;
      if (name === "<exec>") continue;
      else if (name === "<i32.const>" || name === "<local.get>") { if (effDepth < MAX_STACK) allowed.push(aid); }
      else if (name === "<load>") { if (effDepth >= 1) allowed.push(aid); }
      else if (name === "<dup>") { if (effDepth >= 1 && effDepth < MAX_STACK) allowed.push(aid); }
      else if (name === "<swap>") { if (effDepth >= 2) allowed.push(aid); }
      else if (name === "<local.set>") { if (effDepth >= 1) allowed.push(aid); }
      else if (BINARY_OPS.has(name) || name === "<store>") { if (effDepth >= 2) allowed.push(aid); }
      else if (UNARY_OPS.has(name) || name === "<drop>" || name === "<observe>" || name === "<print>") { if (effDepth >= 1) allowed.push(aid); }
      else if (name === "<ref>") allowed.push(aid);
      else if (name === "<call>") { if (this._hasCallableTool(effDepth, effCalls)) allowed.push(aid); }
      else if (name === "<if>") { if (effDepth >= 1 && this.frames.length < MAX_DEPTH) allowed.push(aid); }
      else if (name === "<else>") { if (this.frames.length && !this.frames[this.frames.length - 1].inElse) allowed.push(aid); }
      else if (name === "<end>") allowed.push(aid);
    }
    return allowed;
  }

  popObservationsMeta() {
    const obs = this.observations;
    const keep = this._obsKeep;
    this.observations = [];
    this._obsKeep = [];
    return obs.map((text, i) => ({ text, keep: Boolean(keep[i]) }));
  }
}

// ------------------------------------------------------------------ 4-Layer Llama Transformer (Float32)
function rmsnorm(x, w, eps, out) {
  let ss = 0;
  for (let i = 0; i < x.length; i++) ss += x[i] * x[i];
  const inv = 1.0 / Math.sqrt(ss / x.length + eps);
  for (let i = 0; i < x.length; i++) out[i] = x[i] * inv * w[i];
}

function matvec(W, x, rows, cols, out) {
  for (let r = 0; r < rows; r++) {
    const off = r * cols;
    let acc = 0;
    for (let c = 0; c < cols; c++) acc += W[off + c] * x[c];
    out[r] = acc;
  }
}

export class TinyModel {
  constructor(meta, binBuffer) {
    this.cfg = meta.config;
    const { d_model: C, n_layers: L, n_heads: H, d_ff: FF, max_seq_len: T, rope_theta: theta } = this.cfg;
    this.C = C; this.L = L; this.H = H; this.D = C / H; this.FF = FF; this.T = T;

    const tensors = {};
    for (const t of meta.tensors) {
      tensors[t.name] = decodeF16Buffer(binBuffer, t.byte_offset, t.numel);
    }
    this.embed = tensors["model.embed_tokens.weight"]; // tied with lm_head
    this.finalNorm = tensors["model.norm.weight"];
    this.layers = [];
    for (let i = 0; i < L; i++) {
      const p = `model.layers.${i}`;
      this.layers.push({
        inNorm: tensors[`${p}.input_layernorm.weight`],
        wq: tensors[`${p}.self_attn.q_proj.weight`],
        wk: tensors[`${p}.self_attn.k_proj.weight`],
        wv: tensors[`${p}.self_attn.v_proj.weight`],
        wo: tensors[`${p}.self_attn.o_proj.weight`],
        postNorm: tensors[`${p}.post_attention_layernorm.weight`],
        wGate: tensors[`${p}.mlp.gate_proj.weight`],
        wUp: tensors[`${p}.mlp.up_proj.weight`],
        wDown: tensors[`${p}.mlp.down_proj.weight`],
      });
    }

    // Precompute split-half RoPE cos/sin tables (matches tinyserve/model.py)
    const half = this.D / 2;
    this.ropeCos = new Float32Array(T * half);
    this.ropeSin = new Float32Array(T * half);
    const invFreq = new Float32Array(half);
    for (let i = 0; i < half; i++) invFreq[i] = 1.0 / Math.pow(theta, (2 * i) / this.D);
    for (let pos = 0; pos < T; pos++) {
      for (let i = 0; i < half; i++) {
        const f = pos * invFreq[i];
        this.ropeCos[pos * half + i] = Math.cos(f);
        this.ropeSin[pos * half + i] = Math.sin(f);
      }
    }

    // Reusable scratch buffers (zero GC during decode!)
    this._x = new Float32Array(C);
    this._xn = new Float32Array(C);
    this._q = new Float32Array(C);
    this._k = new Float32Array(C);
    this._v = new Float32Array(C);
    this._att = new Float32Array(C);
    this._proj = new Float32Array(C);
    this._gate = new Float32Array(FF);
    this._up = new Float32Array(FF);
    this._scores = new Float32Array(T);
    this._logits = new Float32Array(this.cfg.vocab_size);
  }

  newCache() {
    const { L, T, C } = this;
    return {
      k: Array.from({ length: L }, () => new Float32Array(T * C)),
      v: Array.from({ length: L }, () => new Float32Array(T * C)),
      pos: 0,
    };
  }

  step(tokenId, cache) {
    const pos = cache.pos;
    const { C, H, D, FF, L } = this;
    const half = D / 2;
    const scale = 1.0 / Math.sqrt(D);
    const eps = this.cfg.norm_eps;
    const x = this._x, xn = this._xn, q = this._q, k = this._k, v = this._v;
    const att = this._att, proj = this._proj, gate = this._gate, up = this._up, scores = this._scores;

    // Embedding lookup
    const eOff = tokenId * C;
    for (let i = 0; i < C; i++) x[i] = this.embed[eOff + i];

    const rOff = pos * half;
    for (let li = 0; li < L; li++) {
      const ly = this.layers[li];
      rmsnorm(x, ly.inNorm, eps, xn);
      matvec(ly.wq, xn, C, C, q);
      matvec(ly.wk, xn, C, C, k);
      matvec(ly.wv, xn, C, C, v);

      // Apply split-half RoPE per head
      for (let h = 0; h < H; h++) {
        const hOff = h * D;
        for (let i = 0; i < half; i++) {
          const c = this.ropeCos[rOff + i], s = this.ropeSin[rOff + i];
          const q1 = q[hOff + i], q2 = q[hOff + half + i];
          q[hOff + i] = q1 * c - q2 * s;
          q[hOff + half + i] = q2 * c + q1 * s;
          const k1 = k[hOff + i], k2 = k[hOff + half + i];
          k[hOff + i] = k1 * c - k2 * s;
          k[hOff + half + i] = k2 * c + k1 * s;
        }
      }

      // Store k, v into KV cache at pos
      const kc = cache.k[li], vc = cache.v[li];
      const pOff = pos * C;
      kc.set(k, pOff);
      vc.set(v, pOff);

      // Multi-head attention over 0..pos
      for (let h = 0; h < H; h++) {
        const hOff = h * D;
        let maxS = -Infinity;
        for (let t = 0; t <= pos; t++) {
          const kOff = t * C + hOff;
          let dot = 0;
          for (let d = 0; d < D; d++) dot += q[hOff + d] * kc[kOff + d];
          const sc = dot * scale;
          scores[t] = sc;
          if (sc > maxS) maxS = sc;
        }
        let sumE = 0;
        for (let t = 0; t <= pos; t++) {
          const e = Math.exp(scores[t] - maxS);
          scores[t] = e;
          sumE += e;
        }
        const invE = 1.0 / sumE;
        for (let d = 0; d < D; d++) att[hOff + d] = 0;
        for (let t = 0; t <= pos; t++) {
          const w = scores[t] * invE;
          const vOff = t * C + hOff;
          for (let d = 0; d < D; d++) att[hOff + d] += w * vc[vOff + d];
        }
      }

      matvec(ly.wo, att, C, C, proj);
      for (let i = 0; i < C; i++) x[i] += proj[i];

      // SwiGLU MLP
      rmsnorm(x, ly.postNorm, eps, xn);
      matvec(ly.wGate, xn, FF, C, gate);
      matvec(ly.wUp, xn, FF, C, up);
      for (let i = 0; i < FF; i++) {
        const g = gate[i];
        gate[i] = (g / (1.0 + Math.exp(-g))) * up[i];
      }
      matvec(ly.wDown, gate, C, FF, proj);
      for (let i = 0; i < C; i++) x[i] += proj[i];
    }

    cache.pos = pos + 1;
    rmsnorm(x, this.finalNorm, eps, xn);
    matvec(this.embed, xn, this.cfg.vocab_size, C, this._logits);
    return this._logits;
  }
}

// ------------------------------------------------------------------ Sampling + Live Engine
function topProbs(logits, validSet, temp = 0) {
  const V = logits.length;
  const invT = temp > 0 ? 1.0 / temp : 1.0;
  let maxL = -Infinity;
  for (let i = 0; i < V; i++) {
    if (validSet && !validSet.has(i)) continue;
    const v = logits[i] * invT;
    if (v > maxL) maxL = v;
  }
  const probs = new Float32Array(V);
  let sum = 0;
  for (let i = 0; i < V; i++) {
    if (validSet && !validSet.has(i)) continue;
    const e = Math.exp(logits[i] * invT - maxL);
    probs[i] = e;
    sum += e;
  }
  if (sum > 0) for (let i = 0; i < V; i++) probs[i] /= sum;
  return probs;
}

export class TinyEngine {
  constructor(model, tok, { compactExec = false } = {}) {
    this.model = model;
    this.tok = tok;
    this.cfg = model.cfg;
    this.compactExec = Boolean(compactExec);
  }

  static async load(baseUrl = ".", suffix = "") {
    const base = baseUrl.replace(/\/+$/, "");
    const [meta, bin, tokData] = await Promise.all([
      fetch(`${base}/model${suffix}.json`).then((r) => { if (!r.ok) throw new Error(`HTTP ${r.status} model${suffix}.json`); return r.json(); }),
      fetch(`${base}/model${suffix}.bin`).then((r) => { if (!r.ok) throw new Error(`HTTP ${r.status} model${suffix}.bin`); return r.arrayBuffer(); }),
      fetch(`${base}/tokenizer.json`).then((r) => { if (!r.ok) throw new Error(`HTTP ${r.status} tokenizer.json`); return r.json(); }),
    ]);
    return new TinyEngine(
      new TinyModel(meta, bin),
      new BPETokenizer(tokData.merges, tokData.vocab_size),
      { compactExec: Boolean(meta.compact_exec) },
    );
  }

  *stream(prompt, { maxNew = 220, constrained = true, temp = 0.0, topK = 50, tools = null, compactExec = null } = {}) {
    const doCompact = compactExec === null ? this.compactExec : Boolean(compactExec);
    let ids = this.tok.encode(prompt).slice(0, this.cfg.max_seq_len);
    if (ids.length === 0) ids = [this.tok.specialId];
    const cache = this.model.newCache();
    let logits = null;
    let totalPos = 0;
    for (const id of ids) {
      logits = this.model.step(id, cache);
      totalPos++;
    }

    const interp = new Interpreter(this.tok, tools, false, this.cfg.vocab_size);
    const newIds = [];
    const fullIds = [];
    const activeCtx = [...ids];
    const observations = [];
    let execStartPos = null;
    let blockObs = [];
    let compactedTokens = 0;
    let eosHit = false, truncated = false;

    while (newIds.length < maxNew) {
      if (cache.pos >= this.cfg.max_seq_len) { truncated = true; break; }
      const validArr = constrained ? interp.validIds() : null;
      if (validArr && validArr.length === 0) break;
      const validSet = validArr ? new Set(validArr) : null;

      // Pick next token + compute top-5 preview
      const probs = topProbs(logits, validSet, temp > 0 ? temp : 1.0);
      const top5 = [];
      const cand = validArr || Array.from({ length: logits.length }, (_, i) => i);
      cand.sort((a, b) => logits[b] - logits[a]);
      for (let i = 0; i < Math.min(5, cand.length); i++) {
        const id = cand[i];
        top5.push({ id, piece: id === this.tok.specialId ? "<|endoftext|>" : interp.piece(id), prob: probs[id] });
      }

      let t;
      if (temp <= 0) {
        t = cand[0];
      } else {
        const k = Math.min(topK, cand.length);
        let pSum = 0;
        for (let i = 0; i < k; i++) pSum += probs[cand[i]];
        let r = Math.random() * pSum;
        t = cand[0];
        for (let i = 0; i < k; i++) {
          r -= probs[cand[i]];
          if (r <= 0) { t = cand[i]; break; }
        }
      }

      newIds.push(t);
      fullIds.push(t);
      const piece = t === this.tok.specialId ? "<|endoftext|>" : interp.piece(t);
      const wasExec = interp.inExec;
      if (!wasExec && piece === "<exec>") {
        execStartPos = cache.pos;
        blockObs = [];
      }

      if (t === this.tok.specialId) {
        eosHit = true;
        yield {
          type: "token", id: t, piece, wasExec, inExec: interp.inExec, top5,
          stack: [...interp.stack], locals: [...interp.locals], out: [...interp.out],
          faults: [...interp.faults], trace: [...interp.trace],
        };
        break;
      }

      interp.feed(t);
      yield {
        type: "token", id: t, piece, wasExec, inExec: interp.inExec, top5,
        stack: [...interp.stack], locals: [...interp.locals], out: [...interp.out],
        faults: [...interp.faults], trace: [...interp.trace],
      };

      if (interp.error !== null) break;

      const exitedExec = wasExec && !interp.inExec && interp.error === null;
      if (exitedExec && doCompact && execStartPos !== null && blockObs.length > 0) {
        const oldPos = cache.pos;
        cache.pos = execStartPos;
        activeCtx.length = execStartPos;
        const keptStr = blockObs.join("");
        for (const oid of this.tok.encode(keptStr)) {
          if (cache.pos >= this.cfg.max_seq_len) { truncated = true; break; }
          activeCtx.push(oid);
          logits = this.model.step(oid, cache);
          totalPos++;
        }
        const evicted = Math.max(0, (oldPos + 1) - cache.pos);
        compactedTokens += evicted;
        execStartPos = null;
        blockObs = [];
        yield {
          type: "compact", evicted, kept: keptStr, contextPos: cache.pos,
          stack: [...interp.stack], locals: [...interp.locals], out: [...interp.out],
          faults: [...interp.faults], trace: [...interp.trace],
        };
        if (truncated) break;
        continue;
      }
      if (exitedExec) {
        execStartPos = null;
        blockObs = [];
      }

      if (cache.pos >= this.cfg.max_seq_len) { truncated = true; break; }
      activeCtx.push(t);
      logits = this.model.step(t, cache);
      totalPos++;

      for (const { text: s, keep } of interp.popObservationsMeta()) {
        observations.push(s);
        if (interp.inExec && keep) blockObs.push(s);
        for (const oid of this.tok.encode(s)) {
          if (cache.pos >= this.cfg.max_seq_len) { truncated = true; break; }
          fullIds.push(oid);
          activeCtx.push(oid);
          logits = this.model.step(oid, cache);
          totalPos++;
        }
        yield {
          type: "observation", text: s, isErr: s.startsWith("=ERR:"), ephemeral: !keep,
          inExec: interp.inExec,
          stack: [...interp.stack], locals: [...interp.locals], out: [...interp.out],
          faults: [...interp.faults], trace: [...interp.trace],
        };
        if (truncated) break;
      }
      if (truncated) break;
    }

    yield {
      type: "done",
      result: {
        text: interp.decode(newIds),
        fullText: interp.decode(fullIds),
        contextText: interp.decode(activeCtx),
        output: [...interp.out],
        faults: [...interp.faults],
        trace: [...interp.trace],
        observations,
        blocks: interp.blocks,
        success: interp.error === null && !interp.inExec && (eosHit || interp.terminated),
        error: interp.error,
        truncated,
        tokens: newIds.length,
        positions: totalPos,
        contextPos: cache.pos,
        compactedTokens,
      },
    };
  }

  generate(prompt, opts = {}) {
    let res = null;
    for (const ev of this.stream(prompt, opts)) {
      if (ev.type === "done") res = ev.result;
    }
    return res;
  }
}
