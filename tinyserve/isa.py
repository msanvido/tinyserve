"""Action tokens on a scratchpad — a tiny WebAssembly-flavoured ISA (v4).

Vocab = 1024 BPE text tokens + 29 action tokens (ids 1024..1052):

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
    <i32.eqz> <i32.lt>         comparisons -> 0/1  (eqz: x==0 ; lt: a<b)
    <dup> <drop> <swap>        stack manipulation

  Scratchpad (8 persistent i32 locals):
    <local.get> <0..7>         push locals[idx]
    <local.set> <0..7>         locals[idx] = pop()

  Pluggable tools:
    <call:double> <call:inc> <call:sq> <call:mix> <call:probe>   built-in fixed tools (1-arg)
    <call> <name>              dynamic external tool call! Reads any registered tool name from
                               tools={"test": fn, ...} (auto 0-arg or 1-arg via inspect.signature,
                               prefix-trie validated in valid_ids() with zero speculative calls)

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
    "<call:double>", "<call:inc>", "<call:sq>", "<call:mix>",
    "<if>", "<else>",
    "<print>", "<end>",
    "<exec>", "<dup>", "<i32.neg>", "<i32.rem>", "<call:probe>",
    "<i32.sqrt>", "<i32.pow>", "<i32.abs>", "<swap>", "<call>", "<observe>",
]
ACTION_ID = {n: BASE + i for i, n in enumerate(ACTION_NAMES)}
ID_ACTION = {v: k for k, v in ACTION_ID.items()}
VOCAB_SIZE = BASE + len(ACTION_NAMES)          # 1053

N_LOCALS = 8
MAX_STACK = 16
MAX_CALLS = 32
MAX_STEPS = 400
MAX_DEPTH = 3          # max nested <if>
MAX_DIGITS = 5         # const immediates 0..99999 (4-5 digit operands for exact arithmetic)
I32_MIN = -(1 << 31)
I32_MAX = (1 << 31) - 1

DIGIT_IDS = tuple(range(48, 58))                   # ASCII '0'..'9'
LOCAL_DIGIT_IDS = tuple(range(48, 48 + N_LOCALS))  # ASCII '0'..'7'
TEXT_IDS = tuple(range(BASE))                      # 0..1023 (BPE text + <|endoftext|>)

BINARY_OPS = frozenset({
    "<i32.add>", "<i32.sub>", "<i32.mul>", "<i32.div>", "<i32.rem>", "<i32.pow>", "<i32.lt>",
})
UNARY_OPS = frozenset({"<i32.eqz>", "<i32.neg>", "<i32.sqrt>", "<i32.abs>"})
TOOL_NAMES = frozenset({"<call:double>", "<call:inc>", "<call:sq>", "<call:mix>", "<call:probe>"})


def make_probe_oracle(secret: int):
    """Binary-search oracle: 0 = guess too low, 1 = exact match, 2 = guess too high."""
    s = int(secret)
    return lambda x: 0 if x < s else (1 if x == s else 2)


DEFAULT_TOOLS = {
    "<call:double>": lambda x: 2 * x,
    "<call:inc>": lambda x: x + 1,
    "<call:sq>": lambda x: x * x,
    "<call:mix>": lambda x: (7 * x + 3) % 97,
    "<call:probe>": make_probe_oracle(42),
}
FN_TOKEN = {
    "double": "<call:double>",
    "inc": "<call:inc>",
    "sq": "<call:sq>",
    "mix": "<call:mix>",
    "probe": "<call:probe>",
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
    v = int(v)
    if v < I32_MIN or v > I32_MAX:
        raise OverflowError("ovf")
    return v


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

    def __init__(self, tok, tools=None, start_in_exec: bool = False):
        self.tok = tok
        self.tools = dict(DEFAULT_TOOLS)
        self.dynamic_tools: dict[str, tuple[object, int]] = {}     # bare name -> (callable, arity)
        self._call_seqs: dict[str, list[int]] = {}                 # bare name -> tok.encode(name)
        for k, v in (tools or {}).items():
            fn, arity = _infer_arity(v)
            if k.startswith("<call:") and k.endswith(">"):
                bare = k[6:-1]
                self.tools[k] = fn
            else:
                bare = k
                if "<call:" + bare + ">" in self.tools:
                    self.tools["<call:" + bare + ">"] = fn
            if bare:
                self.dynamic_tools[bare] = (fn, arity)
                self._call_seqs[bare] = self.tok.encode(bare)

        self.in_exec: bool = bool(start_in_exec)
        self.blocks: int = 1 if start_in_exec else 0
        self.stack: list[int] = []
        self.locals: list[int] = [0] * N_LOCALS
        self.out: list[int] = []
        self.trace: list[str] = []
        self.faults: list[str] = []            # observable runtime faults, e.g. ["div0"], ["ovf"], ["neg"]
        self.frames: list[dict] = []           # {"taken": bool, "in_else": bool}
        self.pending: str | None = None        # None | "const" | "get" | "set" | "call"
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

    def _push(self, v: int):
        if len(self.stack) >= MAX_STACK:
            raise ValueError("stack overflow")
        self.stack.append(_check_i32(v))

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

    def _exec_dynamic_call(self, name: str):
        if name not in self.dynamic_tools:
            raise ValueError(f"unknown tool {name!r}")
        fn, arity = self.dynamic_tools[name]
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
        """Finalize a pending immediate (const / local index / dynamic call name)."""
        if self.pending is None:
            return True
        kind, self.pending = self.pending, None
        buf, call_ids = self.buf, self.call_ids
        self.buf, self.call_ids = "", []

        if kind == "call":
            name = self.tok.decode(call_ids).strip()
            if not name:
                self.error = "empty dynamic <call> name"
                return False
            try:
                self._exec_dynamic_call(name)
            except Exception as e:
                self.error = f"<call>:{name}: {e}"
                return False
            return True

        s = buf.strip()
        if not s or not s.isdigit():
            self.error = f"bad immediate {s!r} for {kind}"
            return False
        v = int(s)
        try:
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
        except Exception as e:
            self.error = f"{kind}: {e}"
            return False
        return True

    def _exec(self, name: str):
        if name == "<i32.const>":
            self.pending, self.buf = "const", ""
        elif name == "<local.get>":
            self.pending, self.buf = "get", ""
        elif name == "<local.set>":
            self.pending, self.buf = "set", ""
        elif name == "<call>":
            self.pending, self.call_ids = "call", []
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
                self._push(_i32_sqrt(x))
            except ValueError:
                self._fault("neg", name)
        elif name == "<i32.add>":
            b = self._pop(); a = self._pop()
            try:
                self._push(a + b)
            except OverflowError:
                self._fault("ovf", name)
        elif name == "<i32.sub>":
            b = self._pop(); a = self._pop()
            try:
                self._push(a - b)
            except OverflowError:
                self._fault("ovf", name)
        elif name == "<i32.mul>":
            b = self._pop(); a = self._pop()
            try:
                self._push(a * b)
            except OverflowError:
                self._fault("ovf", name)
        elif name == "<i32.div>":
            b = self._pop(); a = self._pop()
            try:
                self._push(_trunc_div(a, b))
            except ZeroDivisionError:
                self._fault("div0", name)
            except OverflowError:
                self._fault("ovf", name)
        elif name == "<i32.rem>":
            b = self._pop(); a = self._pop()
            try:
                self._push(_trunc_rem(a, b))
            except ZeroDivisionError:
                self._fault("div0", name)
        elif name == "<i32.pow>":
            b = self._pop(); a = self._pop()
            try:
                self._push(_i32_pow(a, b))
            except ValueError:
                self._fault("neg", name)
            except OverflowError:
                self._fault("ovf", name)
        elif name == "<i32.eqz>":
            self._push(1 if self._pop() == 0 else 0)
        elif name == "<i32.lt>":
            b = self._pop(); a = self._pop()
            self._push(1 if a < b else 0)
        elif name in self.tools:
            x = self._pop()
            self.calls += 1
            if self.calls > MAX_CALLS:
                raise ValueError("call limit")
            try:
                r = _check_i32(self.tools[name](x))
                self._push(r)
                self.trace.append(f"{name}({x}) -> {r}")
            except OverflowError:
                self._fault("ovf", name)
            except Exception as e:
                self._fault("tool", f"{name}({x}): {e}")
        elif name == "<observe>":
            x = self._pop()
            self.trace.append(f"observe {x}")
            self.observations.append(f"={x};")
            self._obs_keep.append(False)
        elif name == "<print>":
            x = self._pop()
            self.out.append(x)
            self.trace.append(f"print {x}")
            self.observations.append(f"={x};")
            self._obs_keep.append(True)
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
            if tid < BASE:
                return False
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
            self.error = f"action {name or tid} outside <exec>"
            return True

        # ---- EXECUTION MODE ----
        if tid >= BASE:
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
                if name == "<i32.const>":
                    self.skip_pending, self.skip_buf = "const", ""
                elif name == "<local.get>":
                    self.skip_pending, self.skip_buf = "get", ""
                elif name == "<local.set>":
                    self.skip_pending, self.skip_buf = "set", ""
                elif name == "<call>":
                    self.skip_pending, self.skip_buf = "call", ""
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
            p = self.tok.decode([tid])
            if not (len(p) == 1 and p.isdigit()):
                self.error = f"expected digit in skipped branch, got {p!r}"
                return True
            max_len = 1 if self.skip_pending in ("get", "set") else MAX_DIGITS
            if len(self.skip_buf) >= max_len or (self.skip_pending == "const" and self.skip_buf == "0"):
                self.error = "immediate too long in skipped branch"
                return True
            if self.skip_pending in ("get", "set") and int(p) >= N_LOCALS:
                self.error = f"local index out of range in skipped branch: {p}"
                return True
            self.skip_buf += p
            return False

        if self.pending is None:
            self.error = f"unexpected text {self.tok.decode([tid])!r} inside <exec>"
            return True

        if self.pending == "call":
            self.call_ids.append(tid)
            # Check prefix validity against registered dynamic tools
            if not any(seq[:len(self.call_ids)] == self.call_ids for seq in self._call_seqs.values()):
                self.error = f"unknown dynamic tool prefix {self.tok.decode(self.call_ids)!r}"
                return True
            return False

        p = self.tok.decode([tid])
        if not (len(p) == 1 and p.isdigit()):
            self.error = f"expected digit, got {p!r}"
            return True
        max_len = 1 if self.pending in ("get", "set") else MAX_DIGITS
        if len(self.buf) >= max_len or (self.pending == "const" and self.buf == "0"):
            self.error = "immediate too long"
            return True
        if self.pending in ("get", "set") and int(p) >= N_LOCALS:
            self.error = f"local index out of range: {p}"
            return True
        self.buf += p
        return False

    # ------------------------------------------------------------------ static validation (zero side effects!)
    def _has_callable_dynamic_tool(self, eff_depth: int, eff_calls: int) -> bool:
        if eff_calls >= MAX_CALLS or not self.dynamic_tools:
            return False
        for _, (_, arity) in self.dynamic_tools.items():
            if (arity == 0 and eff_depth < MAX_STACK) or (arity == 1 and eff_depth >= 1):
                return True
        return False

    def valid_ids(self, vocab_size: int = VOCAB_SIZE) -> list[int]:
        """Return token IDs that are structurally valid right now.

        Purely static: NEVER executes tool callbacks or mutates state.
        Runtime faults (div0, ovf, neg) are intentionally ALLOWED so they
        produce observable '=ERR:...;' feedback instead of silent semantic mutations.
        """
        if self.error is not None:
            return []

        if not self.in_exec:
            return list(TEXT_IDS) + [ACTION_ID["<exec>"]]

        if self.steps >= MAX_STEPS:
            return []

        if not self.executing():
            # Respect immediate grammar even inside skipped branches (no stray digits like <print>3!)
            if self.skip_pending == "const":
                digits = list(DIGIT_IDS) if (len(self.skip_buf) < MAX_DIGITS and self.skip_buf != "0") else []
                if not self.skip_buf:
                    return digits
                allowed = list(digits)
            elif self.skip_pending in ("get", "set"):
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
                if name == "<exec>":
                    continue
                if name == "<call>" and not self.dynamic_tools:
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
            for name, (_, arity) in self.dynamic_tools.items():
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

        allowed: list[int] = list(prefix_tokens)
        for name, aid in ACTION_ID.items():
            if name == "<exec>":
                continue
            elif name in ("<i32.const>", "<local.get>"):
                if eff_depth < MAX_STACK:
                    allowed.append(aid)
            elif name == "<dup>":
                if 1 <= eff_depth < MAX_STACK:
                    allowed.append(aid)
            elif name == "<swap>":
                if eff_depth >= 2:
                    allowed.append(aid)
            elif name == "<local.set>":
                if eff_depth >= 1:
                    allowed.append(aid)
            elif name in BINARY_OPS:
                if eff_depth >= 2:
                    allowed.append(aid)
            elif name in UNARY_OPS or name in ("<drop>", "<observe>", "<print>"):
                if eff_depth >= 1:
                    allowed.append(aid)
            elif name in TOOL_NAMES:
                if eff_depth >= 1 and eff_calls < MAX_CALLS:
                    allowed.append(aid)
            elif name == "<call>":
                if self._has_callable_dynamic_tool(eff_depth, eff_calls):
                    allowed.append(aid)
            elif name == "<if>":
                if eff_depth >= 1 and len(self.frames) < MAX_DEPTH:
                    allowed.append(aid)
            elif name == "<else>":
                if self.frames and not self.frames[-1]["in_else"]:
                    allowed.append(aid)
            elif name == "<end>":
                allowed.append(aid)
        return allowed

    def mask(self, vocab_size: int = VOCAB_SIZE):
        import torch
        m = torch.zeros(vocab_size, dtype=torch.bool)
        ids = self.valid_ids(vocab_size)
        if ids:
            m[torch.tensor(ids, dtype=torch.long)] = True
        return m

    def pop_observations(self) -> list[str]:
        obs, self.observations = self.observations, []
        self._obs_keep = []
        return obs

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
            blocks=self.blocks,
            in_exec=self.in_exec,
            terminated=self.terminated,
            error=self.error,
        )


def run_program(tok, ids, tools=None, start_in_exec: bool = False) -> dict:
    """Offline helper: execute a token sequence through the interpreter."""
    it = Interpreter(tok, tools=tools, start_in_exec=start_in_exec)
    for t in ids:
        it.feed(int(t))
        if it.error is not None:
            break
    return it.result()
