# Related work — where should computation live?

**tiny-serve**'s bet: keep a tiny (<1M parameter) language model as a **program writer**, execute
discrete action tokens inline inside the decode loop on an inspectable scratchpad, constrain syntax
with a static grammar validator, inject observations (`=v;`, `=ERR:div0;`) directly into the KV
cache, and mask observation tokens out of the training loss.

Six closely related lines of work (2021–2026) frame every design choice in `tiny-serve`:

| line of work | key papers | core mechanism | relation to `tiny-serve` |
|---|---|---|---|
| **Scratchpads & Program-Aided LMs** | Nye et al. (2021, *arXiv:2112.00114*); Gao et al. — **PAL** (2022, *arXiv:2211.10435*) | Offload exact computation from weights to an intermediate workspace or external Python interpreter | Same separation of concerns ("LM writes the program, interpreter computes"), compressed down to a 23-opcode stack ISA inside a 987K model |
| **Tool-Integrated Reasoning (TIR) & Loss Masking** | Schick et al. — **Toolformer** (2023, *arXiv:2302.04761*); Gou et al. — **ToRA** (2023, *arXiv:2309.17452*); Wang et al. — **CodeAct** (2024, *arXiv:2402.01030*) | Interleave text and inline executable actions; feed back tool results/errors; mask observation tokens (`ignore_index=-100`) during SFT | `tiny-serve` v3 adopts exact TIR training: `<exec>...<end>` mode switching, observable fault feedback (`=ERR:div0;`), and policy-only loss masking |
| **Grammar-Constrained Decoding & Semantic Traps** | Willard & Louf — **Outlines** (2023, *arXiv:2307.09702*); Dong et al. — **XGrammar** (2024, *arXiv:2411.15100*); Tam et al. — *Let Me Speak Freely?* (2024, *arXiv:2408.02442*) | Compile CFGs/FSMs into logit masks for 100% structural validity — while warning that over-constraining causes semantic distortion | Explains why `tiny-serve` v3 uses *mode-switched* static validation (free prose outside `<exec>`, static arity/syntax inside `<exec>`, and runtime faults like div-by-zero trapped as observations rather than masked away) |
| **Memory & Autoregressive Universality** | Schuurmans (2023, *arXiv:2301.04589*); Schuurmans et al. (2024, *arXiv:2410.03170*); Lewandowski et al. (2026, *arXiv:2601.08061*) | Frozen LM + external read-write memory (or chained autoregressive decoding) is computationally universal | Our stack + 8 locals + observation feedback is a concrete, inspectable external memory; binary search (`search: 0..63 =>`) demonstrates "autoregression as the loop" |
| **Computation Inside the Weights** | Lai et al. — **CAEF** (2024, *arXiv:2410.07896*); Sah — *A CPU Inside an LLM* (2026, *arXiv:2611.26450*); Marosi (2026, *arXiv:2612.04520*) | Learn step-by-step Turing execution in weights, or compile exact arithmetic/Boolean circuits into pretrained weights with zero gradients | The dual philosophy: they put the ALU *inside* the weights; `tiny-serve` puts the ALU *outside* so the 987K model never has to learn arithmetic itself |
| **Test-Time Depth via Looped Transformers** | Zhao et al. — **LoopRes** (2026, *arXiv:2611.31094*) | Reuse a shared block of transformer layers across loops for runtime compute scaling without new parameters | Orthogonal axis: spending more depth per token inside the forward pass vs. delegating multi-step computation to an external interpreter |

---

## Key references & why each matters here

### 1. Inline execution, scratchpads, and Tool-Integrated Reasoning
* **Show Your Work: Scratchpads for Intermediate Computation with Language Models** — Maxwell Nye et al. (*arXiv:2112.00114*, 2021). Established that delegating multi-step computation to an explicit intermediate trace unlocks accuracy transformers cannot reach in a single forward pass.
* **PAL: Program-aided Language Models** — Luyu Gao et al. (*arXiv:2211.10435*, 2022). Decouples reasoning (generating a program) from execution (running it in a Python runtime). `tiny-serve` shrinks this pattern to a single 3.9 MB model with token-level bytecode execution inside the inference loop.
* **Toolformer: Language Models Can Teach Themselves to Use Tools** — Timo Schick et al. (*arXiv:2302.04761*, 2023). Demonstrated inline API calls embedded directly in token streams (`[Calc(3+4) -> 7]`), showing that models can condition future text generation on inline execution results.
* **ToRA: A Tool-Integrated Reasoning Agent for Mathematical Problem Solving** — Zhibin Gou et al. (*arXiv:2309.17452*, 2023). Interleaves natural-language reasoning with external execution and environment observations (including errors/tracebacks), using **loss masking on observation tokens** so SFT updates train only the model's reasoning and action policy.
* **Executable Code Actions Elicit Better LLM Agents (CodeAct)** — Xingyao Wang et al. (*arXiv:2402.01030*, 2024). Shows that unifying agent actions into executable code — rather than fixed JSON tool templates — enables composition, control flow, and multi-turn error recovery.
* **Continual Learning with Deep Generative Replay** — Hanul Shin et al. (*arXiv:1705.08690*, 2017). Motivates `train.py`'s zero-download prose replay: sampling stories from frozen `weights/base.pt` and mixing them into SFT minimizes `KL(p_base || p_theta)`, preventing catastrophic forgetting and teaching the model *when not to invoke `<exec>`*.

### 2. Constrained decoding: guarantees and pitfalls
* **Efficient Guided Generation for Large Language Models (Outlines)** — Brandon T. Willard & Rémi Louf (*arXiv:2307.09702*, 2023) and **XGrammar: Flexible and Efficient Structured Generation Engine for Large Language Models** — Yixin Dong et al. (*arXiv:2411.15100*, 2024). Formalize CFG/FSM logit masking inside the inference engine for 100% structural validity.
* **Let Me Speak Freely? A Study on the Impact of Format Restrictions on Performance of Large Language Models** — Zhi Rui Tam et al. (*arXiv:2408.02442*, 2024). Shows that overly rigid format constraints can degrade reasoning quality and cause semantic errors. `tiny-serve` v3 illustrates a concrete instance of this hazard: masking out `<i32.div>` on division by zero forced the v2 model to silently emit `<i32.lt>` (`10 / 0 = 0`, `success=True`)! Fixing this requires **static structural constraints** combined with **observable runtime faults** (`=ERR:div0;`) and **mode-switching** (`<exec>...<end>`).

### 3. Universality, in-weight circuits, and looped depth
* **Memory Augmented Large Language Models are Computationally Universal** — Dale Schuurmans (*arXiv:2301.04589*, 2023); *Autoregressive LLMs are Computationally Universal* (*arXiv:2410.03170*, 2024); *Universal computation is intrinsic to language model decoding* — Lewandowski et al. (*arXiv:2601.08061*, 2026). Formalize how an LM paired with external read-write memory or autoregressive feedback achieves universal computation, with training supplying *programmability*.
* **Executing Arithmetic: Fine-Tuning LLMs as Turing Machines (CAEF)** — Junyu Lai et al. (*arXiv:2410.07896*, 2024) and **A CPU Inside an LLM: Zero-Gradient Compilation of Exact Circuits into Pretrained Weights** — Tanmay Sah (*arXiv:2611.26450*, 2026). Show the complementary path — putting exact step-by-step execution or compiled circuits *inside* the transformer weights rather than in an external interpreter.
* **Unlocking the Power of Loops in Pretrained LLMs with Loop Residuals (LoopRes)** — Xuanlei Zhao et al. (*arXiv:2611.31094*, 2026). Spends test-time compute by looping layers inside the forward pass — orthogonal to offloading computation to external action tokens.

---

## Broader Literature & Precursors

The references below expand on the four design axes of `tiny-serve` — inline action tokens, discrete VM/interpreter substrates, grammar/execution-guided decoding, and execution-grounded training — complementing the core papers summarized above (`PAL`, `Toolformer`, `ToRA`, `CodeAct`, `Outlines`, `XGrammar`, *Let Me Speak Freely?*, and `Deep Generative Replay`).

### 1. Action Tokens, Tool Embeddings & Inline Tool Execution

* **ToolkenGPT: Augmenting Frozen Language Models with Massive Tools via Tool Embeddings** — Shibo Hao, Tianyang Liu, Zhen Wang, Zhiting Hu (NeurIPS 2023, *arXiv:2305.11554*). Represents each tool as a learned vocabulary token ("toolken") whose emission pauses decoding to invoke the tool and feed results back — the closest token-level precursor to `tiny-serve`'s discrete opcode tokens.
* **Calc-X and Calcformers: Empowering Arithmetical Chain-of-Thought through Interaction with Symbolic Systems** — Marek Kadlčík, Michal Štefánik, Ondřej Sotolář, Vlastimil Martinek (EMNLP 2023, *arXiv:2305.15017*). Interleaves chain-of-thought with inline symbolic calculator tags whose evaluated outputs are spliced back into the decode stream.
* **Program of Thoughts Prompting: Disentangling Computation from Reasoning for Numerical Reasoning Tasks** — Wenhu Chen, Xueguang Ma, Xinyi Wang, William W. Cohen (TMLR 2023, *arXiv:2211.12588*). Co-established alongside PAL the separation between linguistic reasoning (emitting executable programs) and numerical computation (offloaded to an external interpreter).
* **ReAct: Synergizing Reasoning and Acting in Language Models** — Shunyu Yao, Jeffrey Zhao, Dian Yu, Nan Du, Izhak Shafran, Karthik Narasimhan, Yuan Cao (ICLR 2023, *arXiv:2210.03629*). Formalized interleaved *Thought → Action → Observation* loops; `tiny-serve` compresses this loop down to single-token opcodes inside the decode step.
* **ART: Automatic Multi-Step Reasoning and Tool-Use for Large Language Models** — Bhargavi Paranjape, Scott M. Lundberg, Sameer Singh, Hannaneh Hajishirzi, Luke Zettlemoyer, Marco Tulio Ribeiro (2023, *arXiv:2303.09014*). Pauses decoding on structured tool calls, executes the tool, and resumes conditioned on injected output.
* **CRITIC: Large Language Models Can Self-Correct with Tool-Interactive Critiquing** — Zhibin Gou, Zhihong Shao, Yeyun Gong, Yelong Shen, Yujiu Yang, Nan Duan, Weizhu Chen (ICLR 2024, *arXiv:2305.11738*). Shows external interpreter feedback enables reliable self-correction where pure-text critique fails, reinforcing `tiny-serve`'s observable runtime faults (`=ERR:div0;`, `=ERR:ovf;`).
* **Massive-API Tool Calling** — **Gorilla** (Patil et al., NeurIPS 2024, *arXiv:2305.15334*), **ToolLLM** (Qin et al., ICLR 2024, *arXiv:2307.16789*), and **TaskMatrix.AI** (Liang et al., 2023, *arXiv:2303.16434*). Represent the wide-API pole of tool-augmented LMs; `tiny-serve` explores the opposite extreme — a minimal, composable stack ISA small enough for a sub-1M parameter model to master completely.
* **Conveyor: Efficient Tool-aware LLM Serving with Tool Partial Execution** — Yechen Xu, Xinhao Kong, Tingjun Chen, Danyang Zhuo (2024, *arXiv:2406.00059*). Co-schedules partial/streaming tool execution directly inside the LLM serving engine.
* **Understanding Tool-Integrated Reasoning** — Heng Lin, Zhongwen Xu (NeurIPS 2025, *arXiv:2508.19201*). Formally proves that interleaving an LLM with an external interpreter strictly expands the model's feasible support beyond pure-text decoding.

### 2. Neuro-Symbolic Architectures, Neural Stack Machines & Interpreter-in-the-Loop LLMs

**Historical neural-machine precursors (2014–2018)**
* **Neural Turing Machines (NTM)** — Alex Graves, Greg Wayne, Ivo Danihelka (2014, *arXiv:1410.5401*) and **Differentiable Neural Computer (DNC)** — Alex Graves et al. (*Nature* 538:471–476, 2016). Coupled a neural controller to differentiable external memory; `tiny-serve` replaces soft memory with a *discrete* deterministic stack machine for exact integer arithmetic and zero drift.
* **Learning to Transduce with Unbounded Memory (Neural Stack)** — Edward Grefenstette, Karl Moritz Hermann, Mustafa Suleyman, Phil Blunsom (NeurIPS 2015, *arXiv:1506.02516*). Introduced a continuous differentiable stack controlled by learned push/pop actions — directly foreshadowing `tiny-serve`'s discrete stack scratchpad.
* **Neural Programmer-Interpreters (NPI)** — Scott Reed, Nando de Freitas (ICLR 2016, *arXiv:1511.06279*). Learned a controller emitting discrete program invocations over an external call stack and registers.
* **Neural GPUs** (Kaiser & Sutskever, ICLR 2016, *arXiv:1511.08228*) and **Neural Arithmetic Logic Units (NALU)** (Trask et al., NeurIPS 2018, *arXiv:1808.00508*). Attempted to build arithmetic primitives directly inside neural layers, illustrating why offloading exact math to an external ALU is dramatically simpler and more reliable.

**Modern neuro-symbolic, external-memory & Wasm LLM systems (2023–2026)**
* **Faithful Symbolic Offloading** — **Faithful Chain-of-Thought** (Lyu et al., IJCNLP-AACL 2023, *arXiv:2301.13379*), **Logic-LM** (Pan et al., Findings of EMNLP 2023, *arXiv:2305.12295*), and **LINC** (Olausson et al., EMNLP 2023, *arXiv:2310.15164*). Translate problems into deterministic symbolic programs executed externally so reasoning is faithful by construction.
* **Looped Transformers as Programmable Computers** — Angeliki Giannou et al. (ICML 2023, *arXiv:2301.13196*). Shows a fixed-weight looped transformer can execute a minimal ISA (SUBLEQ) inside its residual stream — the theoretical dual of `tiny-serve`'s external minimal ISA.
* **External Memory Hierarchies** — **MemGPT** (Packer et al., 2023, *arXiv:2310.08560*) and **Larimar** (Das et al., ICML 2024, *arXiv:2403.11901*). Pair LLMs with explicit external read/write memory across turns, analogous to `tiny-serve`'s persistent scratchpad locals (`locals[0..7]`) across `<exec>` blocks.
* **Execution-Aware Code Models** — **OpenCodeInterpreter** (Zheng et al., Findings of ACL 2024, *arXiv:2402.14658*) and **NExT** (Ni et al., ICML 2024, *arXiv:2404.14662*). Train models on runtime execution traces and diagnostics to reason over intermediate variable states.
* **WebAssembly Substrates** — **WebLLM** (Ruan et al., 2024, *arXiv:2412.15803*) and **MCP-SandboxScan** (Tan, Hao, Singer, 2026, *arXiv:2601.01241*). Reflect WebAssembly's adoption as a portable, deterministic sandboxed stack-machine runtime for LLM tools and inference.

### 3. Constrained Decoding, Semantic Distortion & Execution-Guided Decoding

* **PICARD** — Torsten Scholak, Nathan Schucher, Dzmitry Bahdanau (EMNLP 2021, *arXiv:2109.05093*). Early incremental-parsing decoder pruning grammatically invalid tokens during beam search.
* **Fast CFG Engines** — **SynCode** (Ugare et al., TMLR 2025, *arXiv:2403.01632*), **DOMINO** (Beurer-Kellner et al., ICML 2024, *arXiv:2403.06988*), **SGLang** (Zheng et al., NeurIPS 2024, *arXiv:2312.07104*), and **Guidance / `llguidance`** (Microsoft / Guidance AI). Co-design KV-cache prefix reuse and microsecond-level CFG logit masking inside inference engines.
* **Grammar-Aligned Decoding** — Kanghee Park et al. (NeurIPS 2024, *arXiv:2405.21047*). Proves greedy token-level logit masking distorts the true grammar-conditioned posterior and proposes Adaptive Sampling with Grammar Constraints (ASAp).
* **CRANE: Reasoning with Constrained LLM Generation** — Debangshu Banerjee et al. (ICML 2025, *arXiv:2502.09061*). Formally shows why globally constrained decoding hurts reasoning and introduces **delimiter-triggered dynamic mode switching** between unconstrained reasoning and constrained generation — the exact theoretical counterpart to `tiny-serve`'s `<exec>...<end>` mode switching.
* **Type-Constrained Code Generation with Language Models** — Niels Mündler et al. (PLDI 2025, *arXiv:2504.09246*). Lifts constrained decoding from syntax to static type invariants via prefix automata, paralleling `tiny-serve`'s static stack-depth and arity checks inside `<exec>`.
* **Execution-Guided Decoding** — **Execution-Guided Neural Program Synthesis** (Chen, Liu, Song, ICLR 2019) and **EG-CFG** (Lavon, Katz, Wolf, NeurIPS 2025, *arXiv:2506.10948*). Execute partial programs mid-generation and condition subsequent token probabilities on intermediate runtime states.

### 4. Execution-Feedback Training, Observation Loss Masking & Verifiable-Reward RL

* **Iterative Execution-Filtered Self-Training** — **STaR** (Zelikman et al., NeurIPS 2022, *arXiv:2203.14465*) and **$\text{ReST}^{\text{EM}}$** (Singh et al., TMLR 2024, *arXiv:2312.06585*). Bootstrap reasoning traces via rejection sampling filtered by verifiable execution outcomes.
* **Verifiable-Reward & Execution RL** — **CodeRL** (Le et al., NeurIPS 2022, *arXiv:2207.01780*), **DeepSeekMath** (Shao et al., 2024, *arXiv:2402.03300*), **DeepSeek-R1** (DeepSeek-AI, *Nature* 645, 2025, *arXiv:2501.12948*), and **rStar-Math** (Guan et al., ICML 2025, *arXiv:2501.04519*). Show that RL/MCTS with deterministic execution rewards lets even small models master complex multi-step reasoning.
* **Tool-Integrated RL with Observation Loss Masking (2025–2026)** — **ToRL** (Li et al., 2025, *arXiv:2503.23383*), **Search-R1** (Jin et al., COLM 2025, *arXiv:2503.09516*), **ReTool** (Feng et al., ICLR 2026, *arXiv:2504.11536*), **ToolRL** (Qian et al., 2025, *arXiv:2504.13958*), and **Tool-Star** (Dong et al., 2025, *arXiv:2505.16410*). Train LLMs inside live execution loops and explicitly adopt **observation loss masking** — zeroing gradients on interpreter outputs and retrieved tokens, exactly like `tiny-serve`'s policy-only `ignore_index=-100` masking.

---

## Takeaway

`tiny-serve` sits at the intersection of **ToolkenGPT / Calcformers / PAL / Toolformer / ToRA** (inline token-level execution + observation feedback + policy-only loss masking), **Outlines / XGrammar / CRANE / Type-Constrained Decoding** (mode-switched static grammar & stack-arity masking inside the decode loop), **Deep Generative Replay** (preserving prose fluency without catastrophic forgetting), and **memory-augmented universality** — distilled to a ~550-line PyTorch engine and a 987K-parameter model small enough to inspect every token, logit mask, and scratchpad mutation in real time.
