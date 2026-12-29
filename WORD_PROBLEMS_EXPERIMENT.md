# Word-problem SFT experiments on the 10.5M model (negative result — archived branch)

Goal: improve zero-shot GSM8K/SVAMP on the 10.5M model (`weights_10m/fc.pt`, ctx 1024) or test whether
train-split SFT could lift GSM8K on a **separate** checkpoint without hurting core skills.

**The shipped models are unchanged.** All runs were staged in `/tmp`; `weights_10m/fc.pt` kept its
exact sha256 prefix `f7c0c5d3707b2e3c` throughout. This branch is **not merged** into `main`.

## Common evaluation (greedy constrained, exact `eval_public.py` scoring)

* **GSM8K-200 / SVAMP-200:** first 200 items of seed-0 shuffle with the same ≤140-token prompt filter
  and `max_new=200` as `eval_public.py` (baseline protocol, `pred = output[-1]` or last text number).
* **Synthetic `word_multi`:** 200 `split="train"` phrasings (unseen numbers/distractors) and 200
  `split="test"` held-out phrasings from `tinyserve/wordproblems.py`.
* **Retention:** 260-task core ID greedy (`bench.py` seed 777 tasks) and 60 long-context vault tasks.

| Metric | Zero-shot baseline | Route B (synthetic zero-shot, 3.5k steps) | Route A1 (GSM8K-train compiled, 5k steps) | Route A2 (register-chained traces, 5.5k steps) |
|---|---:|---:|---:|---:|
| Core ID greedy | 260/260 | 260/260 | 260/260 | 260/260 |
| Vault retrieval | 60/60 | 60/60 | 60/60 | 60/60 |
| `word_multi` train phrasings (/200) | 7 | 199 | 186 | 183 |
| `word_multi` held-out phrasings (/200) | 9 | 60 | 57 | 62 |
| GSM8K-200 | 3 (1.5%) | 2 (1.0%) | 2 (1.0%) | 2 (1.0%) |
| SVAMP-200 | 5 (2.5%) | 13 (6.5%) | 15 (7.5%) | 9 (4.5%) |

## What each route did

### Route B — strictly zero-shot procedural word problems (`tinyserve/wordproblems.py`)
* 36 original grade-school schemas × paraphrases (1 held-out phrasing per schema for `split="test"`),
  number words, ~28% distractor numbers, local-register `<exec>` traces with one final `<print>`.
* Mixture: 150k curriculum + 45k core + 10k algos + 15k vault + 35k cached prose replay, 3,500 steps at
  batch 16, lr 8e-4 cosine, from `weights_10m/fc.pt`.

### Route A — GSM8K train-split SFT (`tinyserve/gsm8k_sft.py`)
* Compiled `<<lhs=val>>` annotations from official GSM8K **train** split into `<exec>` RPN + `<print><end>`
  blocks (interpreter injects `=val;` and compacts transient ISA on `<end>`), interleaved with cleaned
  human rationale prose. Exact integer-only chains whose final step matches gold (`70.1%` of train).
* Numeric literal augmentation (consistent map applied to question digits and ASTs, Python-recomputed
  values, neutral text glue for augmented items) plus replay (`45k` core, `10k` algos, `12k` vault, prose).
* A1: literal-only RPN per step, augmentation-heavy (`n_aug=4`), 5,000 steps, lr 7e-4.
* A2: register-chained (`<dup><local.set>r<print>` + `<local.get>r` for constants matching prior results),
  original human rationale traces repeated 3× (`~64%` weight) vs `n_aug=2`, 5,500 steps, lr 7e-4.

## Diagnosis of why GSM8K did not move

1. **Format learning and replay both worked.** Every run retained 260/260 core and 60/60 vault, and drove
   training-format accuracy on our templates to ~90–99.5%. Validation policy loss reached ~0.0008–0.0010.
2. **Trace generation budget and unclosed blocks were not the cause.** In A2, traces stop cleanly on EOS
   after 40–100 tokens; accuracy on the first 60 test prompts is identical at `max_new=200` and `max_new=400`
   (0/60 at both budgets). Context compaction works cleanly during multi-block traces.
3. **Semantic decomposition did not generalize to unseen narratives.** Sample traces on GSM8K test produce
   well-formed `<exec>`/`<local.set>`/`<print>` mechanics with wrong shallow arithmetic (`10×3`, then `3×3`;
   `30×3` then `+30`), even with `<local.get>` chaining available and present in training traces.
4. **Conclusion:** at 10.5M parameters, SFT on ~5–25k word-problem traces teaches the *syntax* of multi-step
   execution, not general English-to-equation semantic parsing. Moving GSM8K materially would require a
   fundamentally larger model or far larger supervised reasoning corpus; it is not an inference-engine or
   formatting bottleneck. Modest SVAMP gains (up to 7.5% vs 2.5% on 200 items) came from short 1-op pattern
   overlap, far below our synthetic held-out-template score (30%) due to the synthetic-to-human lexical gap.
