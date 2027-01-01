# tinyllmvm 50M — Option B `sft2_best` (pure SFT lineage, champion on `ood_phrasing`)

Lineage (pure single-lineage gradient updates — no verifiers, no weight soups, no ensembles):
`pretrain (600M tokens on math/code/textbook-rich mix) → SFT1 (clean Option B + clean TinyGSM + replay) → SFT2 (paraphrase-rich clean SFT)`

- Parameters: 50,364,416 (50M preset, `d_model=512, n_layers=16, n_heads=8, d_ff=1344, ctx=1024`, vocab 1055 = 1024 BPE + 31 VM opcodes).
- Load & run:
  ```python
  from tinyllmvm import TinyEngine, GreedyController
  eng = TinyEngine("weights_50m_sft2", device="cpu")  # or device="cuda"
  res = eng.generate("Q: Maya has 45 apples and gives away half of them. How many remain? A:", GreedyController(), max_new=240)
  print(res.output, res.text)
  ```
- Full single-pass greedy results (`seed=999`, untouched test): see `eval_seed999_q0.json` (87.2% held-out `ood_phrasing`, 17.36% full 1,319 GSM8K, 100% BBH, 100% AST, 100% core ID 260).
