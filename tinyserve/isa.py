"""Action tokens on a scratchpad — a tiny WebAssembly-flavoured ISA for the MPC memory.

The model's vocabulary is extended with 11 special tokens (ids 1024..1034):

    <i32.const>  <imm>          push imm (decimal integer given by the following numeral tokens)
    <i32.add>  <i32.sub>  <i32.mul>   pop b, pop a, push a op b
    <local.get>  <imm>          push locals[imm]      (scratchpad read)
    <local.set>  <imm>          locals[imm] = pop()   (scratchpad write)
    <call:double> <call:inc> <call:sq>   tool call: pop x, push f(x)
    <print>                     pop x -> output (the observation the harness reads)
    <end>                       terminate the program

The interpreter is driven by the inference engine token by token: every committed action token
executes immediately on the scratchpad (stack + 8 locals) — these are the "function calls".
"""
from __future__ import annotations

BASE = 1024          # old vocab size (0..1023); id 1023 is <|endoftext|>
ACTION_NAMES = [
    "<i32.const>", "<i32.add>", "<i32.sub>", "<i32.mul>",
    "<local.get>", "<local.set>",
    "<call:double>", "<call:inc>", "<call:sq>",
    "<print>", "<end>",
]
ACTION_ID = {n: BASE + i for i, n in enumerate(ACTION_NAMES)}
ID_ACTION = {v: k for k, v in ACTION_ID.items()}
VOCAB_SIZE = BASE + len(ACTION_NAMES)         # 1035
N_LOCALS = 8

TOOLS = {
    "<call:double>": lambda x: 2 * x,
    "<call:inc>": lambda x: x + 1,
    "<call:sq>": lambda x: x * x,
}
FN_TOKEN = {"double": "<call:double>", "inc": "<call:inc>", "sq": "<call:sq>"}


class Interpreter:
    """stack machine on the scratchpad. feed() one committed token at a time."""

    def __init__(self, tok):
        self.tok = tok
        self.stack: list[int] = []
        self.locals: list[int] = [0] * N_LOCALS
        self.out: list[int] = []
        self.trace: list[str] = []
        self.pending: str | None = None     # None | "const" | "get" | "set"
        self.buf = ""
        self.terminated = False
        self.error: str | None = None

    def piece(self, tid: int) -> str:
        if tid >= BASE:
            return ID_ACTION.get(tid, "<?>")
        return self.tok.decode([tid])

    def decode(self, ids) -> str:
        return "".join(self.piece(int(i)) for i in ids)

    # ------------------------------------------------------------------ internals
    def _pop(self) -> int:
        if not self.stack:
            raise ValueError("stack underflow")
        return self.stack.pop()

    def _finish_imm(self) -> bool:
        if self.pending is None:
            return True
        s = self.buf.strip()
        kind, self.pending, self.buf = self.pending, None, ""
        if not s or not s.isdigit():
            self.error = f"bad immediate {s!r} for {kind}"
            return False
        v = int(s)
        try:
            if kind == "const":
                self.stack.append(v)
            elif kind == "get":
                self.stack.append(self.locals[v % N_LOCALS])
            elif kind == "set":
                self.locals[v % N_LOCALS] = self._pop()
        except Exception as e:  # underflow
            self.error = f"{kind}: {e}"
            return False
        return True

    # ------------------------------------------------------------------ public
    def feed(self, tid: int) -> bool:
        """execute one token. Returns True when the program is over (terminated or error)."""
        if self.terminated or self.error:
            return True
        tid = int(tid)
        if tid >= BASE:
            if not self._finish_imm():
                return True
            name = ID_ACTION[tid]
            try:
                if name == "<i32.const>":
                    self.pending, self.buf = "const", ""
                elif name == "<local.get>":
                    self.pending, self.buf = "get", ""
                elif name == "<local.set>":
                    self.pending, self.buf = "set", ""
                elif name == "<i32.add>":
                    b = self._pop(); a = self._pop(); self.stack.append(a + b)
                elif name == "<i32.sub>":
                    b = self._pop(); a = self._pop(); self.stack.append(a - b)
                elif name == "<i32.mul>":
                    b = self._pop(); a = self._pop(); self.stack.append(a * b)
                elif name in TOOLS:
                    x = self._pop(); r = TOOLS[name](x); self.stack.append(r)
                    self.trace.append(f"{name}({x}) -> {r}")
                elif name == "<print>":
                    x = self._pop(); self.out.append(x); self.trace.append(f"print {x}")
                elif name == "<end>":
                    self.terminated = True
            except Exception as e:
                self.error = f"{name}: {e}"
            return self.terminated or self.error is not None
        # a text token
        if self.pending is not None:
            p = self.tok.decode([tid])
            if p.strip().isdigit():
                self.buf += p.strip()
            else:
                self.error = f"expected numeral, got {p!r}"
                return True
        return False

    def result(self) -> dict:
        return dict(out=list(self.out), stack=list(self.stack), locals=list(self.locals),
                    trace=list(self.trace), terminated=self.terminated, error=self.error)


def run_program(tok, ids) -> dict:
    """offline helper: execute a full token sequence through the interpreter."""
    it = Interpreter(tok)
    for t in ids:
        if it.feed(int(t)):
            break
    return it.result()
