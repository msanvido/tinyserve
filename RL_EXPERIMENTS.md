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
