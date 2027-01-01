"""Action tokens on a scratchpad — a tiny WebAssembly-flavoured stack & RAM VM.

Vocab = 1024 BPE text tokens + 31 action tokens (ids 1024..1054):

  Mode switch:
    <exec>                     enter execution mode (starts an ISA block)
    <end>                      close an <if> block, or exit execution mode back to text

  Stack & exact signed 32-bit (i32) arithmetic:
    <i32.const> <0..99999>     push non-negative decimal integer
    <i32.neg> <i32.abs>        unary negation / absolute value (ovf on I32_MIN)
    <i32.add> <i32.sub> <i32.mul>   pop b, pop a, push a op b (traps =ERR:ovf; on overflow)
    <i32.div> <i32.rem>        exact truncating div/rem toward 0 (traps =ERR:div0; if b == 0)
    <i32.sqrt>                 integer square root isqrt(x) (traps =ERR:neg; if x < 0)
    <i32.pow>                  exact integer a ** b (traps =ERR:neg; if b < 0, =ERR:ovf; on overflow)
    <i32.and> <i32.or> <i32.xor> <i32.popcnt>   signed-32-bit bitwise ALU + 32-bit popcount
    <i32.eqz> <i32.lt>         comparisons -> 0/1  (eqz: x==0 ; lt: a<b)
    <dup> <drop> <swap>        stack manipulation (capacity 256)

  Persistent scratchpad (8 locals + 256-word i32 RAM, both survive <end> compaction):
    <local.get> <0..7>         push locals[idx]
    <local.set> <0..7>         locals[idx] = pop()
    <ref> <0..7>               context peek: inject "=locals[idx];" directly into context (no stack touch; TEXT or EXEC)
    <load>                     pop addr -> push ram[addr] (bounds-checked 0..255)
    <store>                    pop val, pop addr -> ram[addr] = val (bounds-checked 0..255)

  Unified pluggable tools:
    <call> <name>              invoke any registered tool (0-arg or 1-arg via inspect.signature,
                               prefix-trie validated in valid_ids() with zero speculative calls).
                               Built-ins (double, inc, sq, mix, probe) are pre-registered in
                               DEFAULT_TOOLS; custom external tools are passed via tools={...}.

  Control flow & observation feedback:
    <if> <else> <end>          structured conditional (max nesting depth 3)
    <observe>                  pop x -> inject internal observation "=x;" (not added to user output; evicted on <end>)
    <print>                    pop x -> user output; engine injects observation "=x;" (kept on <end>)

Key design invariants:
  1. Mode-switched constrained decoding: free prose outside <exec>, static ISA grammar inside.
  2. Static validation only: valid_ids() NEVER executes tool callbacks (zero side effects).
  3. Observable runtime faults: div0, ovf, and neg are NOT masked into silent hallucinations;
     they trap cleanly and inject "=ERR:div0;", "=ERR:ovf;", or "=ERR:neg;".
"""
from __future__ import annotations

import inspect
import math

BASE = 1024
ACTION_NAMES = [
    "<i32.const>", "<i32.add>", "<i32.sub>", "<i32.mul>", "<i32.div>",
    "<i32.eqz>", "<i32.lt>",
    "<local.get>", "<local.set>", "<drop>",
    "<if>", "<else>",
    "<print>", "<end>",
    "<exec>", "<dup>", "<i32.neg>", "<i32.rem>",
    "<i32.sqrt>", "<i32.pow>", "<i32.abs>", "<swap>", "<call>", "<observe>",
    "<ref>",
    "<load>", "<store>",
    "<i32.and>", "<i32.or>", "<i32.xor>", "<i32.popcnt>",
]
FLOAT_ACTION_NAMES = [
    "<f.const>", "<f.add>", "<f.sub>", "<f.mul>", "<f.div>", "<f.to_i>", "<f.eq>",
]
ALL_ACTION_NAMES = ACTION_NAMES + FLOAT_ACTION_NAMES
ACTION_ID = {n: BASE + i for i, n in enumerate(ALL_ACTION_NAMES)}
ID_ACTION = {v: k for k, v in ACTION_ID.items()}
VOCAB_SIZE = BASE + len(ACTION_NAMES)          # 1055 (1024 BPE + 31 legacy i32 VM opcodes)
VOCAB_SIZE_F32 = BASE + len(ALL_ACTION_NAMES)  # 1062 (+ 7 float/equality opcodes at IDs 1055..1061)

RAM_SIZE = 256
N_LOCALS = 8
MAX_STACK = 256
MAX_CALLS = 32
MAX_STEPS = 2048
MAX_DEPTH = 3          # max nested <if>
MAX_DIGITS = 5         # const immediates 0..99999 (4-5 digit operands for exact arithmetic)
MAX_FCONST_LEN = 12    # <f.const> decimal literal buffer max chars (digits + optional single '.')
I32_MIN = -(1 << 31)
I32_MAX = (1 << 31) - 1

DIGIT_IDS = tuple(range(48, 58))                   # ASCII '0'..'9'
LOCAL_DIGIT_IDS = tuple(range(48, 48 + N_LOCALS))  # ASCII '0'..'7'
TEXT_IDS = tuple(range(BASE))                      # 0..1023 (BPE text + <|endoftext|>)

BINARY_OPS = frozenset({
    "<i32.add>", "<i32.sub>", "<i32.mul>", "<i32.div>", "<i32.rem>", "<i32.pow>", "<i32.lt>",
    "<i32.and>", "<i32.or>", "<i32.xor>",
    "<f.add>", "<f.sub>", "<f.mul>", "<f.div>", "<f.eq>",
})
UNARY_OPS = frozenset({"<i32.eqz>", "<i32.neg>", "<i32.sqrt>", "<i32.abs>", "<i32.popcnt>", "<f.to_i>"})
_IMM_KIND = {
    "<i32.const>": "const", "<f.const>": "fconst",
    "<local.get>": "get", "<local.set>": "set", "<call>": "call", "<ref>": "ref",
}


def make_probe_oracle(secret: int):
    """Binary-search oracle: 0 = guess too low, 1 = exact match, 2 = guess too high."""
    s = int(secret)
    return lambda x: 0 if x < s else (1 if x == s else 2)


DEFAULT_TOOLS = {
    "double": lambda x: 2 * x,
    "inc": lambda x: x + 1,
    "sq": lambda x: x * x,
    "mix": lambda x: (7 * x + 3) % 97,
    "probe": make_probe_oracle(42),
}


def _infer_arity(fn) -> tuple[object, int]:
    """Normalize a pluggable tool (callable or int constant) to (callable, arity in {0, 1})."""
    if isinstance(fn, int) and not isinstance(fn, bool):
        val = int(fn)
        return (lambda v=val: v), 0
    if not callable(fn):
        raise TypeError(f"tool must be callable or int, got {type(fn).__name__}")
    try:
        sig = inspect.signature(fn)
        req = [
            p for p in sig.parameters.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            and p.default is inspect.Parameter.empty
        ]
        arity = 0 if len(req) == 0 else 1
    except (TypeError, ValueError):
        arity = 1
    return fn, arity


def _check_i32(v: int) -> int:
    if isinstance(v, float):
        if not math.isfinite(v):
            raise OverflowError("ovf")
        return int(v)
    v = int(v)
    if v < I32_MIN or v > I32_MAX:
        raise OverflowError("ovf")
    return v


def _check_num(v):
    """Allow exact ints in i32 range or finite moderate float64 values on the numeric stack/locals."""
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, float):
        if not math.isfinite(v) or abs(v) >= 1e15:
            raise OverflowError("ovf")
        return v
    v = int(v)
    if v < I32_MIN or v > I32_MAX:
        raise OverflowError("ovf")
    return v


def _round_to_int(x) -> int:
    """Round float to nearest int, ties away from zero (avoids 11.999999 -> 11 truncation errors)."""
    xf = float(x)
    if not math.isfinite(xf) or abs(xf) >= I32_MAX:
        raise OverflowError("ovf")
    v = math.floor(xf + 0.5) if xf >= 0 else math.ceil(xf - 0.5)
    return _check_i32(v)


def _fmt_num(v) -> str:
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    return str(v)


def _wrap_i32(v: int) -> int:
    """Wrap a Python int into signed two's-complement 32-bit range (for bitwise ops)."""
    u = int(v) & 0xFFFFFFFF
    return u - 0x100000000 if u >= 0x80000000 else u


def _trunc_div(a: int, b: int) -> int:
    """Exact integer division truncated toward zero (WASM i32.div_s; no float64 loss)."""
    if b == 0:
        raise ZeroDivisionError("div0")
    if a == I32_MIN and b == -1:
        raise OverflowError("ovf")
    q = abs(a) // abs(b)
    return -q if (a < 0) ^ (b < 0) else q


def _trunc_rem(a: int, b: int) -> int:
    """Exact integer remainder matching truncating division (WASM i32.rem_s)."""
    if b == 0:
        raise ZeroDivisionError("div0")
    r = abs(a) % abs(b)
    return -r if a < 0 else r


def _i32_pow(a: int, b: int) -> int:
    """Exact signed 32-bit exponentiation in O(1)-guarded memory."""
    if b < 0:
        raise ValueError("neg")
    if b == 0:
        return 1
    if a in (0, 1):
        return a
    if a == -1:
        return -1 if (b & 1) else 1
    if b >= 32:
        raise OverflowError("ovf")
    return _check_i32(a ** b)


def _i32_sqrt(x: int) -> int:
    """Exact integer square root (traps neg if x < 0)."""
    if x < 0:
        raise ValueError("neg")
    return math.isqrt(x)


class Interpreter:
    """Mode-switched stack machine on a scratchpad; feed() one committed token at a time."""

    def __init__(self, tok, tools=None, start_in_exec: bool = False, vocab_size: int | None = None):
        self.tok = tok
        self.vocab_size = int(vocab_size) if vocab_size is not None else VOCAB_SIZE
        self.tools: dict[str, tuple[object, int]] = {}             # bare name -> (callable, arity)
        self._call_seqs: dict[str, list[int]] = {}                 # bare name -> tok.encode(name)
        merged = dict(DEFAULT_TOOLS)
        merged.update(tools or {})
        for k, v in merged.items():
            fn, arity = _infer_arity(v)
            bare = k[6:-1] if (k.startswith("<call:") and k.endswith(">")) else k
            if bare:
                self.tools[bare] = (fn, arity)
                self._call_seqs[bare] = self.tok.encode(bare)

        self.in_exec: bool = bool(start_in_exec)
        self.blocks: int = 1 if start_in_exec else 0
        self.stack: list = []
        self.locals: list = [0] * N_LOCALS
        dot_enc = self.tok.encode(".")
        self._dot_id: int | None = dot_enc[0] if len(dot_enc) == 1 and dot_enc[0] < BASE else None
        self.ram: list[int] = [0] * RAM_SIZE
        self.out: list[int] = []
        self.trace: list[str] = []
        self.faults: list[str] = []            # observable runtime faults, e.g. ["div0"], ["ovf"], ["neg"]
        self.frames: list[dict] = []           # {"taken": bool, "in_else": bool}
        self.pending: str | None = None        # None | "const" | "get" | "set" | "call" | "ref"
        self.buf: str = ""
        self.call_ids: list[int] = []          # token IDs accumulated for pending <call> name
        self.skip_pending: str | None = None   # immediate tracking inside skipped <if>/<else> branches
        self.skip_buf: str = ""
        self.terminated: bool = False
        self.error: str | None = None          # fatal structural/grammar error (unconstrained mode)
        self.observations: list[str] = []      # pending "=v;" or "=ERR:code;" strings
        self._obs_keep: list[bool] = []        # True for <print>/fault (kept on <end>), False for <observe>
        self.calls: int = 0
        self.steps: int = 0

    # ------------------------------------------------------------------ helpers
    def piece(self, tid: int) -> str:
        tid = int(tid)
        if tid >= BASE:
            return ID_ACTION.get(tid, "<?>")
        return self.tok.decode([tid])

    def decode(self, ids) -> str:
        return "".join(self.piece(int(i)) for i in ids)

    def executing(self) -> bool:
        if not self.in_exec:
            return False
        for f in self.frames:
            if not ((not f["taken"]) if f["in_else"] else f["taken"]):
                return False
        return True

    def _push(self, v):
        if len(self.stack) >= MAX_STACK:
            raise ValueError("stack overflow")
        self.stack.append(_check_num(v))

    def _pop(self) -> int:
        if not self.stack:
            raise ValueError("stack underflow")
        return self.stack.pop()

    def _fault(self, code: str, op_name: str):
        self.faults.append(code)
        obs = f"=ERR:{code};"
        self.trace.append(f"{op_name} -> {obs}")
        self.observations.append(obs)
        self._obs_keep.append(True)

    def _exec_call(self, name: str):
        if name not in self.tools:
            raise ValueError(f"unknown tool {name!r}")
        fn, arity = self.tools[name]
        self.calls += 1
        if self.calls > MAX_CALLS:
            raise ValueError("call limit")
        if arity == 0:
            try:
                r = _check_i32(fn())
                self._push(r)
                self.trace.append(f"<call:{name}>() -> {r}")
            except OverflowError:
                self._fault("ovf", f"<call:{name}>")
            except Exception as e:
                self._fault("tool", f"<call:{name}>(): {e}")
        else:
            x = self._pop()
            try:
                r = _check_i32(fn(x))
                self._push(r)
                self.trace.append(f"<call:{name}>({x}) -> {r}")
            except OverflowError:
                self._fault("ovf", f"<call:{name}>")
            except Exception as e:
                self._fault("tool", f"<call:{name}>({x}): {e}")

    def _finish_imm(self) -> bool:
        """Finalize a pending immediate (const / local index / call name)."""
        if self.pending is None:
            return True
        kind, self.pending = self.pending, None
        buf, call_ids = self.buf, self.call_ids
        self.buf, self.call_ids = "", []

        if kind == "call":
            name = self.tok.decode(call_ids).strip()
            if not name:
                self.error = "empty <call> name"
                return False
            try:
                self._exec_call(name)
            except Exception as e:
                self.error = f"<call>:{name}: {e}"
                return False
            return True

        s = buf.strip()
        try:
            if kind == "fconst":
                if not s or s == "." or not s[0].isdigit() or len(s) > MAX_FCONST_LEN:
                    self.error = f"bad float immediate {s!r}"
                    return False
                self._push(float(s))
                return True
            if not s or not s.isdigit():
                self.error = f"bad immediate {s!r} for {kind}"
                return False
            v = int(s)
            if kind == "const":
                self._push(v)
            elif kind == "get":
                if not (0 <= v < N_LOCALS):
                    self.error = f"local index out of range: {v}"
                    return False
                self._push(self.locals[v])
            elif kind == "set":
                if not (0 <= v < N_LOCALS):
                    self.error = f"local index out of range: {v}"
                    return False
                self.locals[v] = self._pop()
            elif kind == "ref":
                if not (0 <= v < N_LOCALS):
                    self.error = f"local index out of range: {v}"
                    return False
                val = self.locals[v]
                self.trace.append(f"ref {v} -> {_fmt_num(val)}")
                self.observations.append(f"={_fmt_num(val)};")
                self._obs_keep.append(True)
        except Exception as e:
            self.error = f"{kind}: {e}"
            return False
        return True

    def _exec(self, name: str):
        if name in _IMM_KIND:
            self.pending = _IMM_KIND[name]
            if self.pending == "call":
                self.call_ids = []
            else:
                self.buf = ""
        elif name == "<dup>":
            if not self.stack:
                raise ValueError("stack underflow")
            self._push(self.stack[-1])
        elif name == "<drop>":
            self._pop()
        elif name == "<swap>":
            if len(self.stack) < 2:
                raise ValueError("stack underflow")
            self.stack[-1], self.stack[-2] = self.stack[-2], self.stack[-1]
        elif name == "<i32.neg>":
            x = self._pop()
            try:
                self._push(-x)
            except OverflowError:
                self._fault("ovf", name)
        elif name == "<i32.abs>":
            x = self._pop()
            try:
                self._push(abs(x))
            except OverflowError:
                self._fault("ovf", name)
        elif name == "<i32.sqrt>":
            x = self._pop()
            try:
                self._push(_i32_sqrt(int(x)))
            except ValueError:
                self._fault("neg", name)
        elif name == "<i32.add>":
            b = self._pop(); a = self._pop()
            try:
                self._push(float(a) + float(b) if (isinstance(a, float) or isinstance(b, float)) else a + b)
            except OverflowError:
                self._fault("ovf", name)
        elif name == "<i32.sub>":
            b = self._pop(); a = self._pop()
            try:
                self._push(float(a) - float(b) if (isinstance(a, float) or isinstance(b, float)) else a - b)
            except OverflowError:
                self._fault("ovf", name)
        elif name == "<i32.mul>":
            b = self._pop(); a = self._pop()
            try:
                self._push(float(a) * float(b) if (isinstance(a, float) or isinstance(b, float)) else a * b)
            except OverflowError:
                self._fault("ovf", name)
        elif name == "<f.add>":
            b = self._pop(); a = self._pop()
            try:
                self._push(float(a) + float(b))
            except OverflowError:
                self._fault("ovf", name)
        elif name == "<f.sub>":
            b = self._pop(); a = self._pop()
            try:
                self._push(float(a) - float(b))
            except OverflowError:
                self._fault("ovf", name)
        elif name == "<f.mul>":
            b = self._pop(); a = self._pop()
            try:
                self._push(float(a) * float(b))
            except OverflowError:
                self._fault("ovf", name)
        elif name == "<f.div>":
            b = self._pop(); a = self._pop()
            if float(b) == 0.0:
                self._fault("div0", name)
            else:
                try:
                    self._push(float(a) / float(b))
                except OverflowError:
                    self._fault("ovf", name)
        elif name == "<f.to_i>":
            x = self._pop()
            try:
                self._push(_round_to_int(x))
            except OverflowError:
                self._fault("ovf", name)
        elif name == "<f.eq>":
            b = self._pop(); a = self._pop()
            tol = 1e-9 * max(1.0, abs(float(a)), abs(float(b)))
            self._push(1 if abs(float(a) - float(b)) <= tol else 0)
        elif name == "<i32.div>":
            b = self._pop(); a = self._pop()
            try:
                self._push(_trunc_div(int(a), int(b)))
            except ZeroDivisionError:
                self._fault("div0", name)
            except OverflowError:
                self._fault("ovf", name)
        elif name == "<i32.rem>":
            b = self._pop(); a = self._pop()
            try:
                self._push(_trunc_rem(int(a), int(b)))
            except ZeroDivisionError:
                self._fault("div0", name)
        elif name == "<i32.pow>":
            b = self._pop(); a = self._pop()
            try:
                self._push(_i32_pow(int(a), int(b)))
            except ValueError:
                self._fault("neg", name)
            except OverflowError:
                self._fault("ovf", name)
        elif name == "<i32.eqz>":
            self._push(1 if self._pop() == 0 else 0)
        elif name == "<i32.lt>":
            b = self._pop(); a = self._pop()
            self._push(1 if a < b else 0)
        elif name == "<observe>":
            x = self._pop()
            self.trace.append(f"observe {_fmt_num(x)}")
            self.observations.append(f"={_fmt_num(x)};")
            self._obs_keep.append(False)
        elif name == "<print>":
            x = self._pop()
            self.out.append(int(x) if isinstance(x, float) and x.is_integer() else x)
            self.trace.append(f"print {_fmt_num(x)}")
            self.observations.append(f"={_fmt_num(x)};")
            self._obs_keep.append(True)
        elif name == "<load>":
            addr = int(self._pop())
            if not (0 <= addr < RAM_SIZE):
                raise ValueError(f"memory address out of range: {addr}")
            val = self.ram[addr]
            self._push(val)
            self.trace.append(f"load {addr} -> {val}")
        elif name == "<store>":
            val = self._pop()
            addr = int(self._pop())
            if not (0 <= addr < RAM_SIZE):
                raise ValueError(f"memory address out of range: {addr}")
            self.ram[addr] = _check_i32(val)
            self.trace.append(f"store {addr} <- {val}")
        elif name == "<i32.and>":
            b = self._pop(); a = self._pop()
            self._push(_wrap_i32(int(a) & int(b)))
        elif name == "<i32.or>":
            b = self._pop(); a = self._pop()
            self._push(_wrap_i32(int(a) | int(b)))
        elif name == "<i32.xor>":
            b = self._pop(); a = self._pop()
            self._push(_wrap_i32(int(a) ^ int(b)))
        elif name == "<i32.popcnt>":
            x = self._pop()
            self._push(bin(int(x) & 0xFFFFFFFF).count("1"))
        else:
            raise ValueError("unknown op " + name)

    # ------------------------------------------------------------------ execute one token
    def feed(self, tid: int) -> bool:
        """Execute one committed token."""
        if self.error is not None:
            return True
        tid = int(tid)

        # ---- TEXT MODE ----
        if not self.in_exec:
            if self.pending == "ref":
                if tid >= BASE:
                    self.error = "expected digit for <ref> in text mode"
                    return True
                return self._append_digit(tid, "ref", skipped=False)
            if tid < BASE:
                return False
            if tid >= self.vocab_size:
                self.error = f"action token {tid} outside interpreter vocab_size {self.vocab_size}"
                return True
            name = ID_ACTION.get(tid)
            if name == "<exec>":
                self.in_exec = True
                self.terminated = False
                self.blocks += 1
                self.stack.clear()
                self.frames.clear()
                self.pending = None
                self.buf = ""
                self.call_ids = []
                self.skip_pending = None
                self.skip_buf = ""
                return False
            if name == "<ref>":
                self.steps += 1
                if self.steps > MAX_STEPS:
                    self.error = "step limit"
                    return True
                self.pending = "ref"
                self.buf = ""
                return False
            self.error = f"action {name or tid} outside <exec>"
            return True

        # ---- EXECUTION MODE ----
        if tid >= BASE:
            if tid >= self.vocab_size:
                self.error = f"action token {tid} outside interpreter vocab_size {self.vocab_size}"
                return True
            name = ID_ACTION.get(tid)
            if name is None:
                self.error = "unknown action"
                return True
            if name == "<exec>":
                self.error = "nested <exec>"
                return True

            self.steps += 1
            if self.steps > MAX_STEPS:
                self.error = "step limit"
                return True

            if name in ("<if>", "<else>", "<end>"):
                if self.executing():
                    if self.pending is not None and not self._finish_imm():
                        return True
                elif self.skip_pending is not None:
                    if not self.skip_buf:
                        self.error = f"empty immediate for {self.skip_pending} in skipped branch"
                        return True
                    self.skip_pending, self.skip_buf = None, ""
                if name == "<if>":
                    if len(self.frames) >= MAX_DEPTH:
                        self.error = "if: depth limit"
                        return True
                    if not self.executing():
                        self.frames.append({"taken": True, "in_else": False})
                    elif not self.stack:
                        self.error = "if: no condition on stack"
                        return True
                    else:
                        self.frames.append({"taken": self.stack.pop() != 0, "in_else": False})
                elif name == "<else>":
                    if not self.frames or self.frames[-1]["in_else"]:
                        self.error = "else: no matching if"
                        return True
                    self.frames[-1]["in_else"] = True
                else:  # <end>
                    if self.frames:
                        self.frames.pop()
                    else:
                        self.in_exec = False
                        self.terminated = True
                        return True
                return False

            if not self.executing():
                if self.skip_pending is not None:
                    if not self.skip_buf:
                        self.error = f"empty immediate for {self.skip_pending} in skipped branch"
                        return True
                    self.skip_pending, self.skip_buf = None, ""
                if name in _IMM_KIND:
                    self.skip_pending, self.skip_buf = _IMM_KIND[name], ""
                return False

            if self.pending is not None:
                n_faults = len(self.faults)
                if not self._finish_imm():
                    return True
                if len(self.faults) > n_faults:
                    return False  # dynamic <call> faulted -> let observation propagate before next op
            try:
                self._exec(name)
            except Exception as e:
                self.error = f"{name}: {e}"
            return self.error is not None

        # ---- text token inside <exec> ----
        if not self.executing():
            if self.skip_pending is None:
                self.error = f"unexpected text {self.tok.decode([tid])!r} in skipped branch"
                return True
            if self.skip_pending == "call":
                self.skip_buf += self.tok.decode([tid])
                return False
            return self._append_digit(tid, self.skip_pending, skipped=True)

        if self.pending is None:
            self.error = f"unexpected text {self.tok.decode([tid])!r} inside <exec>"
            return True

        if self.pending == "call":
            self.call_ids.append(tid)
            k = len(self.call_ids)
            exact: str | None = None
            has_longer = False
            for name, seq in self._call_seqs.items():
                if len(seq) >= k and seq[:k] == self.call_ids:
                    if len(seq) == k:
                        exact = name
                    else:
                        has_longer = True
            if exact is None and not has_longer:
                self.error = f"unknown tool prefix {self.tok.decode(self.call_ids)!r}"
                return True
            if exact is not None and not has_longer:
                self.pending = None
                self.call_ids = []
                try:
                    self._exec_call(exact)
                except Exception as e:
                    self.error = f"<call>:{exact}: {e}"
                    return True
            return False

        return self._append_digit(tid, self.pending, skipped=False)

    def _append_digit(self, tid: int, kind: str, skipped: bool) -> bool:
        p = self.tok.decode([tid])
        ctx = " in skipped branch" if skipped else ""
        buf = self.skip_buf if skipped else self.buf
        if kind == "fconst":
            is_digit = len(p) == 1 and p.isdigit()
            is_dot = (p == ".")
            if not (is_digit or is_dot):
                self.error = f"expected digit or '.'{ctx}, got {p!r}"
                return True
            if len(buf) >= MAX_FCONST_LEN:
                self.error = f"float immediate too long{ctx}"
                return True
            if is_dot:
                if not buf or "." in buf:
                    self.error = f"invalid decimal point{ctx}"
                    return True
            elif buf == "0" and is_digit:
                self.error = f"leading zero in float immediate{ctx}"
                return True
            if skipped:
                self.skip_buf += p
            else:
                self.buf += p
            return False
        if not (len(p) == 1 and p.isdigit()):
            self.error = f"expected digit{ctx}, got {p!r}"
            return True
        max_len = 1 if kind in ("get", "set", "ref") else MAX_DIGITS
        if len(buf) >= max_len or (kind == "const" and buf == "0"):
            self.error = f"immediate too long{ctx}"
            return True
        if kind in ("get", "set", "ref") and int(p) >= N_LOCALS:
            self.error = f"local index out of range{ctx}: {p}"
            return True
        if skipped:
            self.skip_buf += p
        else:
            self.buf += p
            if kind == "ref":
                if not self._finish_imm():
                    return True
        return False

    # ------------------------------------------------------------------ static validation (zero side effects!)
    def _has_callable_tool(self, eff_depth: int, eff_calls: int) -> bool:
        if eff_calls >= MAX_CALLS or not self.tools:
            return False
        for _, (_, arity) in self.tools.items():
            if (arity == 0 and eff_depth < MAX_STACK) or (arity == 1 and eff_depth >= 1):
                return True
        return False

    def valid_ids(self) -> list[int]:
        """Return token IDs that are structurally valid right now.

        Purely static: NEVER executes tool callbacks or mutates state.
        Runtime faults (div0, ovf, neg) are intentionally ALLOWED so they
        produce observable '=ERR:...;' feedback instead of silent semantic mutations.
        """
        if self.error is not None:
            return []

        if not self.in_exec:
            if self.pending == "ref":
                return list(LOCAL_DIGIT_IDS)
            allowed = list(TEXT_IDS) + [ACTION_ID["<exec>"]]
            if ACTION_ID["<ref>"] < self.vocab_size and self.steps < MAX_STEPS:
                allowed.append(ACTION_ID["<ref>"])
            return allowed

        if self.steps >= MAX_STEPS:
            return []

        if not self.executing():
            # Respect immediate grammar even inside skipped branches (no stray digits like <print>3!)
            if self.skip_pending in ("const", "fconst"):
                if self.skip_pending == "const":
                    digits = list(DIGIT_IDS) if (len(self.skip_buf) < MAX_DIGITS and self.skip_buf != "0") else []
                else:
                    digits = list(DIGIT_IDS) if (len(self.skip_buf) < MAX_FCONST_LEN and self.skip_buf != "0") else []
                    if self._dot_id is not None and self.skip_buf and "." not in self.skip_buf and len(self.skip_buf) < MAX_FCONST_LEN:
                        digits.append(self._dot_id)
                if not self.skip_buf:
                    return digits
                allowed = list(digits)
            elif self.skip_pending in ("get", "set", "ref"):
                if not self.skip_buf:
                    return list(LOCAL_DIGIT_IDS)
                allowed = []
            elif self.skip_pending == "call":
                ctoks = sorted({tid for seq in self._call_seqs.values() for tid in seq})
                if not self.skip_buf:
                    return ctoks
                allowed = list(ctoks)
            else:
                allowed = []
            for name, aid in ACTION_ID.items():
                if aid >= self.vocab_size:
                    continue
                if name == "<exec>":
                    continue
                if name == "<call>" and not self.tools:
                    continue
                if name == "<if>" and len(self.frames) >= MAX_DEPTH:
                    continue
                if name == "<else>" and (not self.frames or self.frames[-1]["in_else"]):
                    continue
                allowed.append(aid)
            return sorted(set(allowed))

        # Active execution: resolve pending immediate first
        eff_depth = len(self.stack)
        eff_calls = self.calls
        prefix_tokens: list[int] = []

        if self.pending == "call":
            k = len(self.call_ids)
            matched_arity: int | None = None
            next_toks: set[int] = set()
            for name, (_, arity) in self.tools.items():
                if not ((arity == 0 and eff_depth < MAX_STACK) or (arity == 1 and eff_depth >= 1)):
                    continue
                seq = self._call_seqs[name]
                if seq[:k] == self.call_ids:
                    if k < len(seq):
                        next_toks.add(seq[k])
                    else:
                        matched_arity = arity
            if matched_arity is None:
                return sorted(next_toks)
            prefix_tokens = sorted(next_toks)
            eff_depth = eff_depth + (1 if matched_arity == 0 else 0)
            eff_calls += 1
        elif self.pending == "const":
            digits = list(DIGIT_IDS) if (len(self.buf) < MAX_DIGITS and self.buf != "0") else []
            if not self.buf:
                return digits
            if eff_depth >= MAX_STACK:
                return digits
            prefix_tokens = digits
            eff_depth += 1
        elif self.pending == "fconst":
            digits = list(DIGIT_IDS) if (len(self.buf) < MAX_FCONST_LEN and self.buf != "0") else []
            if self._dot_id is not None and self.buf and "." not in self.buf and len(self.buf) < MAX_FCONST_LEN:
                digits.append(self._dot_id)
            if not self.buf:
                return digits
            if eff_depth >= MAX_STACK:
                return digits
            prefix_tokens = digits
            eff_depth += 1
        elif self.pending == "get":
            if not self.buf:
                return list(LOCAL_DIGIT_IDS)
            if eff_depth >= MAX_STACK:
                return []
            eff_depth += 1
        elif self.pending == "set":
            if not self.buf:
                return list(LOCAL_DIGIT_IDS)
            if eff_depth < 1:
                return []
            eff_depth -= 1
        elif self.pending == "ref":
            if not self.buf:
                return list(LOCAL_DIGIT_IDS)

        allowed: list[int] = list(prefix_tokens)
        for name, aid in ACTION_ID.items():
            if aid >= self.vocab_size:
                continue
            if name == "<exec>":
                continue
            elif name in ("<i32.const>", "<f.const>", "<local.get>"):
                if eff_depth < MAX_STACK:
                    allowed.append(aid)
            elif name == "<dup>":
                if 1 <= eff_depth < MAX_STACK:
                    allowed.append(aid)
            elif name in BINARY_OPS or name in ("<store>", "<swap>"):
                if eff_depth >= 2:
                    allowed.append(aid)
            elif name in UNARY_OPS or name in ("<drop>", "<observe>", "<print>", "<local.set>", "<load>"):
                if eff_depth >= 1:
                    allowed.append(aid)
            elif name in ("<ref>", "<end>"):
                allowed.append(aid)
            elif name == "<call>":
                if self._has_callable_tool(eff_depth, eff_calls):
                    allowed.append(aid)
            elif name == "<if>":
                if eff_depth >= 1 and len(self.frames) < MAX_DEPTH:
                    allowed.append(aid)
            elif name == "<else>":
                if self.frames and not self.frames[-1]["in_else"]:
                    allowed.append(aid)
        return allowed

    def mask(self, vocab_size: int | None = None):
        vocab_size = self.vocab_size if vocab_size is None else vocab_size
        import torch
        m = torch.zeros(vocab_size, dtype=torch.bool)
        ids = self.valid_ids()
        if ids:
            m[torch.tensor(ids, dtype=torch.long)] = True
        return m

    def pop_observations_meta(self) -> list[tuple[str, bool]]:
        obs, keep = self.observations, self._obs_keep
        self.observations, self._obs_keep = [], []
        return list(zip(obs, keep))

    def result(self) -> dict:
        return dict(
            out=list(self.out),
            stack=list(self.stack),
            locals=list(self.locals),
            trace=list(self.trace),
            faults=list(self.faults),
            ram=list(self.ram),
            blocks=self.blocks,
            in_exec=self.in_exec,
            terminated=self.terminated,
            error=self.error,
        )
