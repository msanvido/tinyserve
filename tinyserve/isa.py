"""Action tokens on a scratchpad — a tiny WebAssembly-flavoured ISA (v2) for the MPC memory.

Vocab 1035 -> 1042: 18 action tokens (ids 1024..1041) on top of the 1024 BPE text tokens.

    <i32.const> <imm>        push imm (decimal integer from the following numeral tokens)
    <i32.add> <i32.sub> <i32.mul> <i32.div>   pop b, pop a, push a op b  (div truncates toward 0)
    <i32.eqz> <i32.lt>       comparisons -> 0/1  (eqz: x==0 ; lt: a<b)
    <local.get> <imm>        push locals[imm]      (scratchpad read)
    <local.set> <imm>        locals[imm] = pop()   (scratchpad write)
    <drop>                   pop and forget
    <call:double> <call:inc> <call:sq> <call:mix>   tool calls: pop x, push f(x)
    <if> <else> <end>        structured conditional; <end> closes <if> or ends the program
    <print>                  pop x -> output; the engine injects the observation "=x;" into the context

The Interpreter runs token by token inside the inference engine. It also VALIDATES: valid_ids()
returns the tokens that cannot error right now (state is simulated on a copy), which the engine
uses to mask the logits (constrained decoding over the ISA grammar).
"""
from __future__ import annotations

BASE = 1024
ACTION_NAMES = [
    "<i32.const>", "<i32.add>", "<i32.sub>", "<i32.mul>", "<i32.div>",
    "<i32.eqz>", "<i32.lt>",
    "<local.get>", "<local.set>", "<drop>",
    "<call:double>", "<call:inc>", "<call:sq>", "<call:mix>",
    "<if>", "<else>",
    "<print>", "<end>",
]
ACTION_ID = {n: BASE + i for i, n in enumerate(ACTION_NAMES)}
ID_ACTION = {v: k for k, v in ACTION_ID.items()}
VOCAB_SIZE = BASE + len(ACTION_NAMES)          # 1042
N_LOCALS = 8
MAX_STACK = 16
MAX_CALLS = 32
MAX_STEPS = 400
MAX_DEPTH = 3          # max nested <if>
MAX_DIGITS = 3         # immediates 0..999
DIGIT_IDS = tuple(range(48, 58))               # '0'..'9' are single byte tokens in the BPE vocab

DEFAULT_TOOLS = {
    "<call:double>": lambda x: 2 * x,
    "<call:inc>": lambda x: x + 1,
    "<call:sq>": lambda x: x * x,
    "<call:mix>": lambda x: (7 * x + 3) % 97,   # deterministic hash-like tool (hard to guess)
}
FN_TOKEN = {"double": "<call:double>", "inc": "<call:inc>", "sq": "<call:sq>", "mix": "<call:mix>"}


class Interpreter:
    """stack machine on the scratchpad; feed() one committed token at a time."""

    def __init__(self, tok, tools=None):
        self.tok = tok
        self.tools = dict(DEFAULT_TOOLS)
        for k, v in (tools or {}).items():
            self.tools[k if k.startswith("<") else "<call:" + k + ">"] = v
        self.stack: list[int] = []
        self.locals: list[int] = [0] * N_LOCALS
        self.out: list[int] = []
        self.trace: list[str] = []
        self.frames: list[dict] = []           # {"taken": bool, "in_else": bool}
        self.pending: str | None = None        # None | "const" | "get" | "set"
        self.buf = ""
        self.terminated = False
        self.error: str | None = None
        self.observations: list[str] = []      # observations for the engine to inject into context
        self.calls = 0
        self.steps = 0

    # ------------------------------------------------------------------ helpers
    def piece(self, tid: int) -> str:
        tid = int(tid)
        if tid >= BASE:
            return ID_ACTION.get(tid, "<?>")
        return self.tok.decode([tid])

    def decode(self, ids) -> str:
        return "".join(self.piece(int(i)) for i in ids)

    def executing(self) -> bool:
        act = True
        for f in self.frames:
            act = act and ((not f["taken"]) if f["in_else"] else f["taken"])
        return act

    def clone(self) -> "Interpreter":
        c = Interpreter.__new__(Interpreter)
        c.tok, c.tools = self.tok, self.tools
        c.stack, c.locals, c.out, c.trace = list(self.stack), list(self.locals), list(self.out), list(self.trace)
        c.frames = [dict(f) for f in self.frames]
        c.pending, c.buf, c.terminated, c.error = self.pending, self.buf, self.terminated, self.error
        c.observations, c.calls, c.steps = list(self.observations), self.calls, self.steps
        return c

    def _push(self, v: int):
        if len(self.stack) >= MAX_STACK:
            raise ValueError("stack overflow")
        self.stack.append(int(v))

    def _pop(self) -> int:
        if not self.stack:
            raise ValueError("stack underflow")
        return self.stack.pop()

    def _finish_imm(self) -> bool:
        """returns True if ok (or nothing pending); sets self.error on failure"""
        if self.pending is None:
            return True
        kind, self.pending, buf = self.pending, None, self.buf
        self.buf = ""
        s = buf.strip()
        if not s or not s.isdigit():
            self.error = f"bad immediate {s!r} for {kind}"
            return False
        v = int(s)
        try:
            if kind == "const":
                self._push(v)
            elif kind == "get":
                self._push(self.locals[v % N_LOCALS])
            elif kind == "set":
                self.locals[v % N_LOCALS] = self._pop()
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
        elif name == "<i32.add>":
            b = self._pop(); a = self._pop(); self._push(a + b)
        elif name == "<i32.sub>":
            b = self._pop(); a = self._pop(); self._push(a - b)
        elif name == "<i32.mul>":
            b = self._pop(); a = self._pop(); self._push(a * b)
        elif name == "<i32.div>":
            b = self._pop(); a = self._pop()
            if b == 0:
                raise ValueError("division by zero")
            self._push(int(a / b))                        # truncate toward zero (WASM i32.div_s)
        elif name == "<i32.eqz>":
            self._push(1 if self._pop() == 0 else 0)
        elif name == "<i32.lt>":
            b = self._pop(); a = self._pop(); self._push(1 if a < b else 0)
        elif name == "<drop>":
            self._pop()
        elif name in self.tools:
            x = self._pop()
            self.calls += 1
            if self.calls > MAX_CALLS:
                raise ValueError("call limit")
            r = self.tools[name](x)
            self._push(r)
            self.trace.append(f"{name}({x}) -> {r}")
        elif name == "<print>":
            x = self._pop()
            self.out.append(x)
            self.trace.append(f"print {x}")
            self.observations.append(f"={x};")            # <- injected into the context by the engine
        else:
            raise ValueError("unknown op " + name)

    # ------------------------------------------------------------------ execute one token
    def feed(self, tid: int) -> bool:
        """execute one token. Returns True when the program is over (terminated or error)."""
        if self.terminated or self.error:
            return True
        tid = int(tid)
        if tid >= BASE:
            name = ID_ACTION.get(tid)
            if name is None:
                self.error = "unknown action"
                return True
            if name in ("<if>", "<else>", "<end>"):
                if self.pending is not None and not self._finish_imm():
                    return True
                if name == "<if>":
                    if not self.executing():
                        self.frames.append({"taken": True, "in_else": False})
                    elif len(self.frames) >= MAX_DEPTH:
                        self.error = "if: depth limit"
                    elif not self.stack:
                        self.error = "if: no condition on stack"
                    else:
                        self.frames.append({"taken": self.stack.pop() != 0, "in_else": False})
                elif name == "<else>":
                    if not self.frames or self.frames[-1]["in_else"]:
                        self.error = "else: no matching if"
                    else:
                        self.frames[-1]["in_else"] = True
                else:                                    # <end>
                    if self.frames:
                        self.frames.pop()
                    else:
                        self.terminated = True
                return self.terminated or self.error is not None
            if not self.executing():
                return False                             # token inside a skipped branch: ignore it
            if self.pending is not None and not self._finish_imm():
                return True
            self.steps += 1
            if self.steps > MAX_STEPS:
                self.error = "step limit"
                return True
            try:
                self._exec(name)
            except Exception as e:
                self.error = f"{name}: {e}"
            return self.terminated or self.error is not None
        # text token (only meaningful while a numeral immediate is expected)
        if self.pending is not None and self.executing():
            p = self.tok.decode([tid])
            if p.strip().isdigit():
                if len(self.buf) >= MAX_DIGITS:
                    self.error = "immediate too long"
                    return True
                self.buf += p.strip()
            else:
                self.error = f"expected numeral, got {p!r}"
                return True
        return False

    # ------------------------------------------------------------------ validation (for constrained decoding)
    def valid_ids(self, vocab_size: int = VOCAB_SIZE) -> list[int]:
        """tokens that cannot put the interpreter into an error state if emitted now.
        When a branch is being skipped, any action / digit is allowed (they are ignored)."""
        if self.terminated or self.error:
            return []
        if not self.executing():
            ok = list(DIGIT_IDS)
            for name, aid in ACTION_ID.items():
                c = self.clone(); c.feed(aid)
                if c.error is None:
                    ok.append(aid)
            return ok
        allowed: list[int] = []
        if self.pending is not None and len(self.buf) < MAX_DIGITS:
            allowed.extend(DIGIT_IDS)
        for name, aid in ACTION_ID.items():
            c = self.clone()
            c.feed(aid)
            if c.error is None:
                allowed.append(aid)
        return allowed

    def mask(self, vocab_size: int = VOCAB_SIZE):
        """boolean tensor (vocab_size,) of valid next tokens (engine uses it to mask logits)."""
        import torch
        m = torch.zeros(vocab_size, dtype=torch.bool)
        ids = self.valid_ids(vocab_size)
        if ids:
            m[torch.tensor(ids, dtype=torch.long)] = True
        return m

    def pop_observations(self) -> list[str]:
        obs, self.observations = self.observations, []
        return obs

    def result(self) -> dict:
        return dict(out=list(self.out), stack=list(self.stack), locals=list(self.locals),
                    trace=list(self.trace), terminated=self.terminated, error=self.error)


def run_program(tok, ids, tools=None) -> dict:
    """offline helper: execute a full token sequence through the interpreter."""
    it = Interpreter(tok, tools=tools)
    for t in ids:
        if it.feed(int(t)):
            break
    return it.result()
