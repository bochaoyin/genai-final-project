# Experiment Log — FollowIR Binary Relevance SFT (V1)

**Date:** November 14, 2026  
**Project:** MultiConIR — Constraint-Aware Prompting for Multi-Condition Information Retrieval  
**Experiment:** V1 — FollowIR Binary Relevance Supervised Fine-Tuning  
**Base model:** `Qwen2.5-7B-Instruct`  
**Training data:** FollowIR training data  
**Evaluation:** MultiConIR Task 1, Query10 / Positive / HN1; 500 pairwise test examples (100 per domain)

## 1. Motivation / Research Question

The earlier FollowIR pairwise A/B LoRA (FT-2) improved P1 win rate only from **72.0%** (base model) to **75.2%**, whereas the MultiConIR-trained pairwise LoRA (FT-1) reached **97.2%**. This experiment tests whether using FollowIR's native **single-document binary relevance** supervision changes transfer performance on MultiConIR.

The new model is trained to answer **`Yes` / `No`** for one query–document pair rather than **`Final Answer: A` / `Final Answer: B`** for two documents. Evaluation uses both (i) relevance-score ranking and (ii) the unchanged P0/P1/P2 A/B prompts to help separate training-objective effects from inference-format effects.

## 2. Setup

### Data and split

| Item | Observed value |
|---|---:|
| Train examples | 1,598 |
| Validation examples | 178 |
| Train `Yes` / `No` | 786 / 812 |
| Validation `Yes` / `No` | 92 / 86 |
| Train max / mean sequence length | 732 / 278.4 tokens |
| Validation max / mean sequence length | 653 / 288.9 tokens |

Data checks reported:

- Cross-split exact query overlap: **0**
- Cross-split exact document overlap: **0**
- Exact overlap with protected MultiConIR test: **0**

**Limitation:** These are exact normalized-text checks; they do **not** establish the absence of semantic or near-duplicate overlaps.

### Training configuration

| Setting | Value |
|---|---|
| Base model | `models/Qwen2.5-7B-Instruct` |
| Objective | Binary relevance SFT; target `Yes` or `No` |
| LoRA rank / alpha | 16 / 32 |
| Learning rate | 1e-4 |
| Epochs | 1 |
| Batch size / gradient accumulation | 1 / 16 |
| Effective batch size | 16 |
| Maximum sequence length | 4,096; no truncation observed |
| Seed | 42 |
| Trainable parameters | 40,370,176 / 7,655,986,688 (0.5273%) |
| Optimizer steps | 100 |
| Checkpoint | `checkpoints/ft2_binary_lora` |

**Training outcome:**

- Final logged training loss: **0.00039225**
- Validation loss: **0.01390488**
- Training elapsed time: **336.53 s** (~5.6 minutes)
- Adapter successfully saved.

Very low completion-token loss shows that the model fitted the Yes/No response objective; it does **not** by itself establish good document ranking or calibrated relevance probabilities.

## 3. Evaluation Methods

**Binary Relevance Scoring:** For each of 500 MultiConIR pairs, independently score Document A and Document B using the single-document prompt and the model's first-token Yes-versus-No log-odds. Rank the higher-scoring document first; **ties are counted as incorrect**. This requires 1,000 document judgments. The run reported token IDs `Yes=9454`, `No=2753`, and a maximum input length of 933 tokens.

**P0/P1/P2 A/B Generation:** Load the same V1 adapter with the original pairwise prompts. These are identical in format to previous baseline evaluations: P0 minimal selection, P1 explicit constraint emphasis, and P2 checklist-based verification. The same 500 test examples and seed 42 were used. P0/P1 max output tokens = 24; P2 = 512. The code loaded the base + adapter once via vLLM 0.11.1.

## 4. Results

### Overall win rate

| Model / Method | P0 | P1 | P2 | Binary Scoring |
|---|---:|---:|---:|---:|
| Base Qwen | 68.2% | 72.0% | 70.0% | — |
| FT-1 MultiConIR Pairwise LoRA | 96.8% | 97.2% | 86.8% | — |
| FT-2 FollowIR Pairwise LoRA | 71.6% | 75.2% | 67.8% | — |
| **V1 FollowIR Binary LoRA** | **66.6%** | **69.8%** | **62.6%** | **89.6%** |

V1 A/B results relative to base Qwen: P0 **−1.6 pp**, P1 **−2.2 pp**, P2 **−7.4 pp**.  
V1 Binary Scoring exceeds the previous FT-2 Pairwise + P1 result by **14.4 pp**, but this comparison changes both training objective and inference method and is **not** a controlled single-variable comparison.

### Per-domain win rate (V1)

| Domain | Binary Scoring | P0 A/B | P1 A/B | P2 A/B |
|---|---:|---:|---:|---:|
| Books | 89% | 53% | 58% | 50% |
| Movies | 90% | 79% | 83% | 74% |
| People | 89% | 63% | 67% | 62% |
| Medical Case | 92% | 68% | 71% | 69% |
| Legal Document | 88% | 70% | 70% | 58% |
| **Overall** | **89.6%** | **66.6%** | **69.8%** | **62.6%** |

### Run details

| Metric | Binary Scoring | P0 A/B | P1 A/B | P2 A/B |
|---|---:|---:|---:|---:|
| Correct / total | 448 / 500 | 333 / 500 | 349 / 500 | 313 / 500 |
| Ties | 11 | — | — | — |
| Invalid outputs | — | 0 | 0 | 4 |
| Output tokens logged | — | 2,500 | 2,500 | 111,769 |
| Measured evaluation time | 68.05 s | 27.74 s | 27.66 s | 151.37 s |

The timing figures are from the individual evaluation loops; they should not be treated as a complete end-to-end hardware-normalized latency comparison across scoring and generation.

## 5. Key Findings

1. **Binary SFT plus matching relevance scoring transfers better than the previously tested FollowIR pairwise setup.** V1 reaches **89.6%** strict win rate (448/500), well above FT-2 Pairwise LoRA + P1 (75.2%). This suggests that a single-document relevance formulation is promising on MultiConIR, though the training and evaluation formulations both changed.
2. **Binary-trained LoRA does not transfer well to A/B answer generation.** The same adapter reaches only **66.6% / 69.8% / 62.6%** under P0/P1/P2, all below the respective base-model results. The Yes/No-trained output format is mismatched with the `Final Answer: A/B` task.
3. **P1 is still the strongest of the three direct A/B prompting strategies** for this adapter (69.8% vs 66.6% and 62.6%), despite being weaker than Binary Scoring.
4. **P2 is again expensive and comparatively inaccurate.** It uses 111,769 output tokens and yields 62.6%, with four invalid final answers. A single-token classification target does not directly supervise detailed verification text.
5. **Relevance scoring is consistently strong across domains** (88–92%), rather than being concentrated in a single domain. The Medical Case domain performs best (92%).
6. **The 11 exact score ties matter.** They are scored as incorrect. Inspect ties, output-score saturation, positional bias, and actual classification quality before interpreting the difference as improved constraint reasoning.

## 6. Limitations and Necessary Controls

- **Training objective and evaluation method are confounded** in the comparison of FT-2 Pairwise + P1 against V1 Binary Scoring. A more controlled 2×2 test would compare both adapters with both scoring and A/B generation, where feasible.
- **Train sizes differ:** FT-2 Pairwise used 886 training examples; V1 Binary used 1,598. FT-1 MultiConIR used 3,252. Do not attribute gains solely to objective design or data source.
- **Exact-match data-leakage checks are insufficient** to rule out paraphrases, shared records, or semantic overlap; FT-1's 97.2% warrants special scrutiny.
- **Binary scoring is not necessarily calibrated probability.** The evaluation compares first-token `Yes` vs `No` scores and does not demonstrate that the numbers are calibrated relevance probabilities.
- **No base-Qwen Binary Scoring baseline** or FT-2 Pairwise LoRA Binary Scoring baseline is reported yet. These are important controls to isolate the effect of V1 training.
- Only one epoch and one seed were run; uncertainty and run-to-run variation are not yet characterized.

## 7. Next Experiments

1. Run **Base Qwen with the identical Binary Scoring evaluator**.
2. Run **FT-2 FollowIR Pairwise LoRA with Binary Scoring** if the scoring protocol can be meaningfully adapted, or train matched-output-format comparison models to separate objective and inference changes.
3. Inspect the **52 non-correct cases**, including **11 ties**, by domain and query-constraint type.
4. Build a **matched-size training ablation** and, ideally, a fully untouched evaluation set; report paired confidence intervals.
5. Investigate instruction inclusion/ablation, and document whether the MultiConIR test query is rendered with the same instruction template at Binary Scoring inference time.

## 8. Files and Reproducibility

**Scripts:**

- `scripts/prepare_ft2_binary.py`
- `scripts/train_ft2_binary_lora.py`
- `scripts/eval_ft2_binary.py`
- `scripts/eval_multiconir_lora.py`

**Data / checkpoints / results:**

- Data: `data/ft2_binary/{train,val}.jsonl`; split report `data/ft2_binary/split_report.json`
- Protected test pairs: `data/p0_pairs.jsonl`
- Adapter: `checkpoints/ft2_binary_lora`
- Training metrics: `checkpoints/ft2_binary_lora/metrics.jsonl`
- Binary scoring: `results/ft2_binary_score_500/`
- A/B prompt tests: `results/ft2_binary_ab/{p0_lora_500,p1_lora_500,p2_lora_500}/`
- Combined A/B summary: `results/ft2_binary_ab/multiconir_lora_comparison.json`

**Source:** Server training and evaluation console output supplied for this experiment. Previous baseline values are from the preceding project runs.

**Status:** **Complete** — one epoch trained; V1 Binary Scoring and P0/P1/P2 evaluations finished. Further controls required before causal conclusions.
