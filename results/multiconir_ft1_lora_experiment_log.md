# Experiment Log: FT-1 LoRA Fine-tuning and P0/P1/P2 Evaluation

**Date:** November 14, 2026  
**Project:** MultiConIR – Multi-Condition Information Retrieval  
**Base Model:** Qwen2.5-7B-Instruct  
**Method:** LoRA Supervised Fine-tuning (SFT)  
**Dataset:** MultiConIR Task 1, Query10 + Positive + HN1

## 1. Experiment Setup

**Objective:** Evaluate whether LoRA fine-tuning improves the LLM's ability to distinguish positive documents from hard negatives under multiple query constraints.

**Training Configuration:**
- Training: 3,252 examples (1,626 source rows, augmented A/B order)
- Validation: 181 examples
- Protected Test: 500 examples (100 per domain)
- Epochs: 1
- LoRA Rank: 16; Alpha: 32
- Learning Rate: 1e-4
- Effective Batch Size: 16
- Trainable Parameters: 40.37M (0.5273%)
- Training Time: 1,137.44 seconds

**Training Results:**
- Final Training Loss: 0.000535
- Validation Loss: 0.010172
- LoRA Adapter successfully saved

## 2. Evaluation Results

All three experiments use the same 500 test pairs, original prompts, deterministic decoding, and randomized A/B document order (seed 42).

### Overall Comparison

| Prompt | Base Model | LoRA | Improvement |
|---|---:|---:|---:|
| P0 – Minimal | 68.2% | **96.8%** | +28.6 pp |
| P1 – Explicit Constraints | 72.0% | **97.2%** | +25.2 pp |
| P2 – Verification | 70.0% | **86.8%** | +16.8 pp |

### Per-Domain Comparison

| Domain | P0 Base → LoRA | P1 Base → LoRA | P2 Base → LoRA |
|---|---|---|---|
| Books | 56% → 96% | 62% → 98% | 56% → 83% |
| Movies | 79% → 96% | 83% → 96% | 82% → 90% |
| People | 63% → 98% | 66% → 98% | 69% → 87% |
| Medical Case | 70% → 98% | 74% → 97% | 79% → 92% |
| Legal Document | 73% → 96% | 75% → 97% | 64% → 82% |

### Efficiency Comparison

| Metric | P0 + LoRA | P1 + LoRA | P2 + LoRA |
|---|---:|---:|---:|
| Correct / 500 | 484 | 486 | 434 |
| Invalid Outputs | 0 | 0 | 11 |
| Output Tokens | 2,500 | 2,500 | 116,443 |
| Inference Time | 27.41s | 27.47s | 166.02s |

## 3. Key Findings

1. **LoRA substantially improves pairwise ranking accuracy** on the evaluated 500 pairs. All three strategies improve over the unadapted model, by +16.8 to +28.6 percentage points.
2. **P1 achieves the highest Win Rate: 97.2%** (486/500), though it is only 0.4 percentage points ahead of P0 after LoRA.
3. **Prompt sensitivity decreases for P0 vs P1:** The P1–P0 gap narrows from 3.8 to 0.4 percentage points.
4. **P2 remains less effective and much more costly:** It uses around 46.6× the output tokens of P0/P1, with 11 invalid answers. The A/B-only SFT objective did not explicitly supervise its verification checklist; this is a plausible explanation, not yet a verified cause.
5. **Gains appear across all five evaluated domains**, though P2 remains notably weaker on Books and Legal Document.

## 4. Conclusion and Caveats

A single epoch of LoRA SFT significantly improves pairwise Win Rate on this fixed MultiConIR Task 1 evaluation set. **P1 + LoRA has the highest observed score: 97.2% (486/500)**.

These results **do not yet establish generalization**: the original 500 pairs were previously used for experiment comparisons, and source-document-level train/test isolation needs independent auditing. Before reporting a strong generalization claim, verify that neither positive nor negative documents overlap between training and held-out pairs, and evaluate on a genuinely untouched test set.

**Next steps:**
- Audit data splitting and document overlap (including Positive and HN1).
- Evaluate on a new, untouched held-out test set.
- Inspect remaining incorrect and invalid outputs, particularly for P2.
- Optionally test whether P2 performance changes with checklist-specific fine-tuning.

**Checkpoint:** `checkpoints/ft1_multiconir_lora`  
**Evaluation Outputs:** `results/p0_lora_500/`, `results/p1_lora_500/`, `results/p2_lora_500/`
