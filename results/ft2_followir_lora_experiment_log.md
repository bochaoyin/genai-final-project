# FT-2 Experiment Log: FollowIR LoRA Fine-tuning

**Date:** November 14, 2026  
**Project:** Constraint-Aware Prompting for Multi-Condition Information Retrieval  
**Experiment:** FT-2 — FollowIR-trained LoRA evaluated on MultiConIR Task 1

## 1. Motivation and Goal

Investigate whether instruction-following relevance supervision from **FollowIR** transfers to **MultiConIR's ten-condition pairwise document selection task**. Compare the same Qwen2.5-7B-Instruct base model, the in-domain MultiConIR LoRA (FT-1), and FollowIR LoRA (FT-2) under identical evaluation prompts and a fixed 500-pair MultiConIR diagnostic test set.

## 2. Training Setup

| Item | Setting / observed value |
|---|---|
| Base model | `models/Qwen2.5-7B-Instruct` |
| Training dataset | FollowIR training data converted into pairwise A/B SFT examples |
| Supervised completion | `Final Answer: A` or `Final Answer: B` |
| Training examples | 886 |
| Epochs | 1 |
| LoRA rank / alpha | 16 / 32 |
| Learning rate | 1e-4 |
| Batch size / gradient accumulation | 1 / 16 (effective batch 16) |
| Maximum sequence length | 4096 |
| Random seed | 42 |
| Trainable parameters | 40,370,176 (0.5273% of 7,655,986,688) |
| Optimizer steps | 56 |
| Training duration | 192.01 seconds |
| Last recorded train loss | 9.9341e-8 |
| Validation loss | 0.01037285 |
| Adapter saved to | `checkpoints/ft2_followir_lora` |

**Observed log:** `First training target: 'Final Answer: A<|im_end|>\n'`. Training finished successfully and saved the adapter. The very low completion loss only measures target-token prediction, **not** ranking correctness.

## 3. Evaluation Protocol

- **Dataset:** MultiConIR Task 1; five domains — Books, Movies, People, Medical Case, Legal Document.
- **Pairs:** 500 fixed pairs total, 100 per domain; each contains `Query10`, a positive document and `HN1` (the hard negative).
- **Model:** the same Qwen2.5-7B-Instruct base with FT-2 LoRA adapter.
- **Decoding:** deterministic (`temperature=0`), A/B ordering fixed using seed 42.
- **Prompts:** unchanged P0 (Minimal), P1 (Explicit Constraints), P2 (Constraint-by-Constraint Verification).
- **Maximum generated tokens:** 24 for P0/P1; 512 for P2.
- **Metric:** strict pairwise Win Rate = correct predictions / all 500 pairs; invalid or ambiguous answers count as incorrect.
- **Implementation:** `scripts/eval_multiconir_lora.py`, vLLM + LoRA.

## 4. Main Results

| Model | P0 Minimal | P1 Explicit | P2 Verification |
|---|---:|---:|---:|
| Base Qwen (no LoRA) | 68.2% (341/500) | 72.0% (360/500) | 70.0% (350/500) |
| FT-1 MultiConIR LoRA | 96.8% (484/500) | 97.2% (486/500) | 86.8% (434/500) |
| **FT-2 FollowIR LoRA** | **71.6% (358/500)** | **75.2% (376/500)** | **67.8% (339/500)** |
| FT-2 improvement over base | +3.4 pp | +3.2 pp | −2.2 pp |
| FT-2 vs FT-1 | −25.2 pp | −22.0 pp | −19.0 pp |

**Best FT-2 configuration:** P1 + FollowIR LoRA, **75.2% Win Rate (376/500)**.

### FT-2 Per-Domain Results

| Domain (n=100 each) | P0 | P1 | P2 |
|---|---:|---:|---:|
| Books | 60% | 64% | 55% |
| Movies | 81% | 84% | 79% |
| People | 66% | 72% | 66% |
| Medical Case | 73% | 77% | 74% |
| Legal Document | 78% | 79% | 65% |
| **Overall** | **71.6%** | **75.2%** | **67.8%** |

### FT-2 Inference Efficiency

| Metric | P0 | P1 | P2 |
|---|---:|---:|---:|
| Correct | 358 | 376 | 339 |
| Invalid | 0 | 0 | 14 |
| Output tokens | 2,500 | 2,500 | 112,387 |
| Inference duration | 27.42 s | 27.46 s | 153.35 s |

P2 uses approximately **45×** the output tokens of P0/P1 while achieving a lower Win Rate.

## 5. Findings and Interpretation

1. **Limited positive cross-dataset transfer for short-form decisions.** FollowIR LoRA improves P0 and P1 by +3.4 and +3.2 percentage points compared with the unadapted model on this fixed MultiConIR set.
2. **No gain for explicit verification.** FT-2 P2 decreases by 2.2 points relative to the base model and produces 14 invalid answers. The training target directly supervises A/B decisions, not the requested verification checklist; that is a possible explanation, not a verified causal result.
3. **P1 remains the strongest FT-2 prompt.** Explicitly emphasizing every constraint produces the highest result (75.2%).
4. **FT-1 substantially outperforms FT-2 on this evaluation.** The in-domain MultiConIR-trained adapter leads by 19.0–25.2 percentage points across the three prompts, but this is not a controlled same-size training-data comparison (FT-1 had 3,252 training examples; FT-2 had 886).
5. **Near-zero training loss is not evidence of domain transfer.** Despite very low training loss, FollowIR LoRA's test accuracy remains near the base model.

## 6. Limitations and Next Steps

- **Data-isolation audit:** verify exact and near-duplicate query/document overlap between both LoRA training corpora and the MultiConIR evaluation pairs, particularly the unusually high FT-1 scores.
- **Evaluation reuse:** the 500 pairs have already been used to compare and select methods; treat this set as a **diagnostic benchmark** and reserve a new untouched test set for final generalization claims.
- **Sample-size confound:** FT-1 and FT-2 used 3,252 vs 886 training examples. A matched-example-budget experiment is needed before attributing the performance gap to training corpus alone.
- **Supervision mismatch:** the FollowIR A/B conversion and exact paired-positive/negative construction should be documented and audited; this experiment does not directly measure FollowIR's native ranking benchmark.
- **Failure analysis:** inspect wrong and invalid answers in P2, particularly Books and Legal Document, and check whether outputs obey the requested full checklist.
- **Optional follow-up:** use checklist-supervised training targets if the goal is specifically to improve P2 verification behavior.

## 7. Artifacts and Reproduction

```text
Training script:   scripts/train_ft1_lora.py
Preparation:       scripts/prepare_ft2_followir.py
Training data:     data/ft2_followir/
LoRA adapter:      checkpoints/ft2_followir_lora/
Training metrics:  checkpoints/ft2_followir_lora/metrics.jsonl
Evaluation script: scripts/eval_multiconir_lora.py
Test pairs:        data/p0_pairs.jsonl
FT-2 predictions:  results/p0_lora_500/predictions.jsonl
                 results/p1_lora_500/predictions.jsonl
                 results/p2_lora_500/predictions.jsonl
Combined summary:  results/multiconir_lora_comparison.json
```

**Artifact warning:** The evaluation script's default result directories were reused for FT-2; FT-1 outputs must be retrieved from the earlier backup if they were overwritten. Preserve future runs in versioned output paths.

**Reproduction command (after training):**

```bash
python -u scripts/eval_multiconir_lora.py \
  --model models/Qwen2.5-7B-Instruct \
  --lora checkpoints/ft2_followir_lora \
  --pairs data/p0_pairs.jsonl \
  --prompts p0 p1 p2 \
  --batch-size 16 --seed 42 \
  --max-model-len 8192 --gpu-memory-utilization 0.75
```

## 8. Final Status

**FT-2 completed:** FollowIR LoRA trained for one epoch, adapter saved, and all three MultiConIR evaluations finished. P1 was best at **75.2%**, a modest **+3.2 pp** over the base P1, and substantially below FT-1 P1's 97.2%. Further work should prioritize leakage audits and an untouched evaluation set before drawing strong conclusions about generalization.
