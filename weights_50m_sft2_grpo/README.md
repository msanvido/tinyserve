# tinyllmvm 50M — Option B `grpo2_best` (SFT + GRPO single lineage)

Lineage (pure single-lineage gradient updates — SFT then RLVR, no verifiers/soups/ensembles):
`pretrain → SFT1 → SFT2 (paraphrase-rich) → GRPO2 (RLVR on paraphrase training pool, best dev checkpoint step 50)`

- Load with `TinyEngine("weights_50m_sft2_grpo", device="cpu")` and `tokenizer.json` in this folder.
- Full single-pass greedy results (`seed=999`): `eval_seed999_q0.json`
  (86.8% `ood_phrasing`, 77.2% `ood_phrasing_b`, 43.2% `ood_schema`, 16.45% full GSM8K, 100% BBH, 100% AST, 100% core ID).
