# tinyllmvm 10.5M: Targeted SFT (AST) + Difficulty-Mined GRPO Experiments

Branch `rl-env` (isolated worktree experiments on the **10.5M** model; the 1M model is untouched and kept as the toy demo).
All RL and SFT artifacts here are **new directories** — original `weights_10m` and `weights_tinygsm_10m/fc_v3.pt` are never overwritten.

## Included checkpoints (all vocab 1055, 31 opcodes, `compact_exec=True`, ctx 1024)

| Path | Description | GSM8K (300*) | SVAMP (200) | BBH (100) | BFCL (30) |
|---|---|---:|---:|---:|---:|
| *(baseline reference)* `fc_v3` (on `main` checkout `weights_tinygsm_10m/fc_v3.pt`) | Prior 10k-step SFT (`base_v3` TinyGSM pretrain) | 26 (8.7%) | 45 (22.5%) | 94 | 21 |
| `weights_10m_sft4/fc.pt` | **SFT4 best** — targeted AST + TinyGSM/wordmath SFT from `fc_v3` (3,000 steps, step 3000 best) | 24 (8.0%) | 47 (23.5%) | 83 | 22 |
| `weights_10m_soups/balanced_sft4_step60/fc.pt` | **Soup A** — `0.5*SFT4 + 0.5*RL_step60` (most balanced) | 31 (10.3%) | **55 (27.5%)** | **82** | **23** |
| `weights_10m_soups/best_gsm_025sft4_075step80/fc.pt` | **Soup C** — `0.25*SFT4 + 0.75*RL_step80` (best GSM8K, saved as `weights_10m_best/fc.pt` locally) | **37 (12.3%)** | 51 (25.5%) | 77 | **23** |

\*GSM8K here uses a context-fit subset: test items whose `"Q: … A:"` prompt encodes to ≤140 BPE tokens, 300 items drawn with `random.Random(0)` shuffle — **not** directly comparable to full 1,319-question leaderboard scores.

Additional SFT4/GRPO progression (all greedy, same item sets):

| Model | GSM8K (300) | SVAMP (200) | BBH (100) | BFCL (30) | Core ID (260) | AST random (100) | Tight small AST (/80) | 4-digit AST spaced/tight (/80) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `fc_v3` baseline | 26 | 45 | 94 | 21 | 257 | 89 | 42 (52%) | 8 / 3 (10% / 4%) |
| SFT4 step 2000 | 19 | 50 | 86 | 23 | — | 90 | 77 (96%) | 75 / 72 (94% / 90%) |
| SFT4 step 3000 | 24 | 47 | 83 | 22 | — | 92 | **77 (96%)** | **76 / 76 (95% / 95%)** |
| GRPO-v2 step 20 | 33 | 53 | 78 | 23 | — | 90 | — | — |
| GRPO-v2 step 60 | **36** | 53 | 78 | 21 | **257** | 90 | — | — |
| GRPO-v2 step 80 | **36** | **54** | 74 | 21 | **257** | 90 | — | — |

Core `bench.py` on GRPO-v2 step 60 and step 80: core ID **257/260**, compositional OOD expr **60/60**, modular algorithms **80/80**, GCD/Collatz length generalization **12/12**, binary search **16/16**, prose discipline **10/10**, Iris **95.3%**.

## Pipeline

1. **Targeted SFT4** (`scripts/sft_v4_targeted.py`): starts from `fc_v3.pt` and trains 3,000 steps on CPU (`lr=1.5e-4`, batch 16) mixing:
   - 12k compiled TinyGSM multi-step SFT traces (`fc_v3` SFT had `n_tinygsm=0`),
   - 8k `wordmath`, 12k dual-target AST examples (`tinyllmvm/ast_sft.py`), 3k GSM8K-train compiled traces,
   - core replay (`make_dataset` + 8k `dyn_tool` + 5k `expr` + 4k algos + 8k RAM + 1k vault), prose replay, and 25% non-compacted sequences.
   - Uses `ast_sft.py` fixed-stride `local_rpn` encoding (`<local.set>` leaves into locals 0..k−1, then RPN over `<local.get>` where every operand is 2 tokens) alongside classic inline RPN.
2. **Difficulty mining** (`scripts/mine_rl_pool.py`): scores 1,300 fresh candidate prompts (GSM8K-train outcome-only, `wordmath`, `ast_sft`, RAM) with K=8 samples each and keeps only those with pass rate in `[0.125, 0.75]` and non-zero reward variance. Result: **236 borderline prompts** (mean pass rate 36.6%: 121 GSM8K-train, 51 AST, 42 wordmath, 22 RAM) in `rl_pool_sft4.json`.
3. **Difficulty-mined GRPO** (`scripts/rl_vm.py --pool-json rl_pool_sft4.json`):
   - 80 steps, K=16 rollouts per group, 4 active groups per step, 2 epochs per batch, `lr=2e-5`, KL anchor `0.05` to SFT4, `--sft-replay 0` (SFT replay CE gradients previously drowned PG signal).
   - Log-prob exactness under live KV-cache `<end>` compaction verified to `~1e-7` vs. rollout `logp` and **`0.000e+00`** on multi-block brute-force segment checks (`--verify-only`).
4. **Model soups:** simple weight averaging of SFT4 with RL-v2 checkpoints (`torch` parameter averaging) — Soup A and Soup C gave Pareto improvements with zero extra training.

## Key lessons measured
- **SFT closes structural input-format gaps; RL sharpens borderline execution.** RL on prompts at 0–4% pass gets zero reward variance and learns nothing; RL on 80–95% solved prompts mostly reinforces existing behavior. Pre-mined borderline pools (`[0.125, 0.75]`) turned an initially flat 25-step RL pilot (24→28/300, noise) into sustained GSM8K/SVAMP gains (24→36–37/300 on RL/soup C).
- **SFT replay loss inside GRPO can dominate PG updates.** At `sft-replay-coef ~0.2`, replay CE gradients overwhelmed normalized advantages. Clean KL anchor (`--kl-beta 0.05`) worked better for the focused pool run.
- **Complementary benchmarks respond differently:** GRPO improved GSM8K/SVAMP while slightly shifting BBH's flat 8-term chain distribution (83→74–78); souping with SFT4 recovered BBH (to 82) while keeping much of the word-problem gain.

## Reproduce

```bash
# Task + verifier tests
python tests/test_rl_tasks.py
python tests/test_ast_sft.py

# GRPO trainer exactness check on 10.5M
python scripts/rl_vm.py --weights weights_10m_sft4 --verify-only --threads 4

# Difficulty mining + GRPO (10.5M only)
python scripts/mine_rl_pool.py --weights weights_10m_sft4 --ckpt weights_10m_sft4/fc.pt --out pool.json
python scripts/rl_vm.py --weights weights_10m_sft4 --ckpt weights_10m_sft4/fc.pt \
  --pool-json rl_pool_sft4.json --out-dir weights_rl_next --steps 80 --group-size 16 --epochs-per-batch 2
```


## Follow-up: Single-Lineage Grounding RFT-SFT (`weights_10m_rft/fc.pt` on branch)

Pure single-lineage gradient training from SFT4 (`fc_v3` -> SFT4 -> RFT-SFT). Candidate traces generated by SFT4 itself on training-only prompts (GSM8K-train, `wordmath`, natural arithmetic wrappers), filtered by (a) exact VM execution matching gold with clean finish and (b) operand provenance (`<i32.const>` values from prompt numbers, prior VM `=v;` observations, or unit smalls). No verifier at inference, no weight averaging.

- **Mined traces:** 2,613 clean traces kept from 17,800 rollouts (297 GSM8K-train, 1,179 `wordmath`, 1,137 natural arithmetic).
- **Fine-tune:** 2,500 steps from SFT4 (`lr=6e-5`, batch 16), 64,824 expanded sequences (~10% RFT, plus BBH-style `multistep` chain and `dyn_tool` replay pools).

| Model | GSM8K (300) | SVAMP (200) | BBH (100) | BFCL (30) | Core ID (260) | AST (100) | Invented-constant traces (300 GSM) |
|---|---:|---:|---:|---:|---:|---:|---:|
| SFT4 parent | 24 (8.0%) | 47 (23.5%) | 83 | 22 | — | 92 | 64% |
| **RFT final (`weights_10m_rft/fc.pt`)** | **30 (10.0%)** | 36 (18.0%) | **100** | 22 | **259** | **94** | **44%** |

Core `bench.py` on RFT final: core ID 259/260, OOD expr 60/60, modular algos 79/80, length generalization 12/12, binary search 16/16, prose discipline 10/10.

---

## 50M Option B from-scratch pipeline (Modal A10, Dec 2026 – Jan 2027)

### Model & tokenizer
- Architecture: `MODEL_PRESETS["fifty"]` — `d_model=512, n_layers=16, n_heads=8, d_ff=1344, max_seq_len=1024`
  (50,348,544 base params at `vocab=1024`; 50,364,416 SFT params at `vocab=1055`).
- Fresh BPE (1024 vocab, EOS=1023) trained on the pretrain mixture (cosmopedia-v2 40%, TinyGSM 25%,
  fineweb-edu 25%, TinyStories 10%) — paired with 31 VM opcode IDs 1024–1054 (`BASE=1024` unchanged).
- Pretrained 600,014,848 tokens (18,311 steps, lr 2e-3 cosine→2e-4, FP16 autocast + SDPA) on Modal A10.
  Final val losses: cosmo 1.5149, gsm 0.5180, web 2.2074, stories 1.2670 (mean best 1.3695).

### Clean compiler (variable-faithful local-RPN)
- `tinyllmvm/clean_compiler.py` compiles Python functions into local-RPN VM traces with:
  - zero computed-value `<i32.const>` inlining (uses `<local.get>` / `<local.set>` slots),
  - exact decimals/fractions via multiplicative numerator/denominator stack chains (`int` results, float `.is_integer()` accepted),
  - single `<print>`, zero free-text labels before `<exec>`, 100% `Interpreter` verification.

### SFT round 1 (narrow templates) & GRPO round 1
- SFT1 mix: 140k Option B (`optionb_words` schemas 0..25, variants 0..4 ONLY), 120k decontaminated clean
  TinyGSM, 40k AST, core/dyn_tool/expr/RAM/algo replay, prose slices; policy-only CE, `lr=3e-4` cosine→1.5e-5, 10k steps (24.4m on A10).
- Dev selection (`seed=555`) picked `fc_step5000.pt` (`ood_phrasing` 61.5%, `id_template` 99.33%).
- Final test on untouched `seed=999` (`quick=0`, single-pass greedy, exact `bench.py` / `eval_clean_sft2` criteria):
  - Option B `id_template`: **491/500 = 98.2%**
  - Option B `ood_phrasing` (held-out phrasing templates): **322/500 = 64.4%**
  - Option B `ood_schema` (schemas 26..31 never trained): **172/500 = 34.4%**
  - Full unfiltered GSM8K (all 1,319): **140/1319 = 10.61%**
  - SVAMP: **38/200 = 19.0%**, BBH: **91/100 = 91%**, BFCL: **26/30 = 86.7%**, AST: **95/100 = 95%**, core ID: **257/260 = 98.85%**
- GRPO1 on narrow training variants (`group_size=8, lr=2e-5, kl_beta=0.02`, 300 steps): pass rate saturated at ~0.94–1.00,
  active groups 0–2/16, dev `ood_phrasing` stayed flat (57–59.5%). Best dev checkpoint = initial SFT1 weights
  (i.e. final test = same weights as SFT1 above). Narrow RL on already-mastered phrasings does not generalize to unseen phrasings.

### SFT round 2 (paraphrase-rich anti-shortcut SFT) & GRPO round 2
- Error analysis on SFT1 `ood_phrasing` failures showed positional pairing shortcuts (price×quantity position instead
  of noun binding), unseen surface-cue→operation mapping, and comparative/ratio direction confusion — driven by
  training on only 5 fixed templates per schema.
- `gpu_50m/optionb_paraphrases.py`: combinatorial paraphrase pool for schemas 0..25 (synonym banks, number-free context
  prefixes, number words, explicit shuffled noun/price/quantity mention orders) with programmatic zero-skeleton-overlap
  filtering against ALL benchmark templates (both `optionb_words` variant 5 and a new frozen `ood_phrasing_b` set).
- SFT2 from SFT1-best (`fc_step5000.pt`), 8,000 steps, `lr=1.5e-4` cosine→1e-5: 180k paraphrase traces + 50k orig Option B +
  80k clean TinyGSM + AST/core/dyn/expr/RAM/algo/prose replay.
- Dev (`seed=555`) `sft2_best` (`fc.pt`): `id_template` **99.33%**, `ood_phrasing` **85.0%** (up from 61.5% on identical frozen items!),
  new harder `ood_phrasing_b` **71.33%**, BBH **40/40**.
- GRPO2 on paraphrase-diverse training prompts (`pool-type para`, 300 steps): dev best (`step 50`) `ood_phrasing` ~86.0%,
  `ood_phrasing_b` ~73.3% — modest gains over SFT2 because training-pool reward is already saturated (~0.94–1.0).

### Full final test (`seed=999`, untouched until final eval, single-pass greedy, no verifiers/soups/ensembles)

| Benchmark | SFT1 (`fc_step5000`) | **SFT2 (`sft2_best`, `fc.pt`)** | **SFT2 + GRPO2 (`grpo2_best`, step 50)** |
|---|---:|---:|---:|
| Option B `id_template` (500) | 98.2% | **98.2%** | **98.2%** |
| Option B `ood_phrasing` (500, held-out paraphrase templates) | 64.4% | **87.2%** | **86.8%** |
| Option B `ood_schema` (500, schemas 26–31 never trained) | 34.4% | **41.0%** | **43.2%** |
| Option B `ood_phrasing_b` (500, second held-out paraphrase set) | — | 74.4% | **77.2%** |
| Full unfiltered GSM8K (all 1,319) | 10.61% | **17.36%** (hallu-const 3.2%) | 16.45% (hallu-const 3.4%) |
| SVAMP (200) | 19.0% | **19.5%** | 18.5% |
| BBH multistep arithmetic (100) | 91.0% | **100%** | **100%** |
| BFCL simple (30) | 86.67% | 86.67% | 86.67% |
| AST expressions (100) | 95.0% | **100%** | **100%** |
| Core VM ID (`bench.py` criteria, 260) | 257/260 | **260/260** | **260/260** |

Checkpoints saved locally in worktree (gitignored, 194 MB each):
`weights_50m_pretrain/` (`base.pt`), `weights_50m_sft1/`, `weights_50m_sft2/`, `weights_50m_sft2_grpo/`.
Local `TinyEngine` on CPU reproduced GPU results (`86.5%` on first 200 `ood_phrasing` items for `sft2_best`).
All Modal apps stopped; zero active containers at completion.
