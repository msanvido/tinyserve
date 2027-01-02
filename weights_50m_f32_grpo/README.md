# tinyllmvm 50M — Float-ISA `grpo_best` (best GSM8K + clean word problems checkpoint)

Lineage (pure single-lineage gradient updates — no verifiers, no weight soups, no ensembles, single-pass greedy):
`50M pretrain (600M tokens) → SFT1 → SFT2 → Float-native SFT (vocab 1062, 3M verified float traces + blindspots, 45k steps) → GRPO on GSM8K-train + blindspots (300 steps)`

- Parameters: **50,368,000** (vocab **1062** = 1024 BPE + 31 legacy i32 opcodes + 7 `<f.*>` opcodes at IDs 1055–1061).
- Load & run (note `tinyllmvm` must be from commit >= `422b054` so `isa.py` has `<f.*>` opcodes):
  ```python
  from tinyllmvm import TinyEngine, GreedyController
  eng = TinyEngine("weights_50m_f32_grpo", device="cpu")  # or "cuda"
  res = eng.generate("Q: Marco has 100 bananas and gives away a fifth of them, eats another fifth. How many apples remain? A:", GreedyController())
  ```
- Full single-pass greedy results on untouched test (`seed=999`, GSM8K test all 1,319 items): see `eval_seed999_q0.json`
  - **Full GSM8K: 41.09% (542/1,319)** (2.37x previous best 17.36% on this lineage)
  - Option B held-out phrasings `ood_phrasing`: **88.0%**; never-trained `ood_schema`: **69.8%**; second paraphrase set: **74.8%**
  - Core ID 260: **260/260 (100%)**, BBH: 99/100, AST: 99/100, BFCL: 86.7%
