# Experiment Log: P2 Constraint-by-Constraint Verification

**Date:** 2026-11-14  
**Status:** Completed (500/500 evaluated)

## Objective
Evaluate whether generating an explicit constraint-by-constraint verification checklist enables a fixed generative LLM to distinguish a positive document from its hardest designated negative on 10-condition queries.

## Experimental Setup

| Item | Configuration |
|---|---|
| Dataset | MultiConIR, Task 1 (Complexity Robustness) |
| Domains | Books, Movies, People, Medical Case, Legal Document |
| Samples | First 100 examples per domain; 500 total |
| Inputs | `Query10`, `Positive`, `HN1` from the original Task 1 CSV files |
| Model | `Qwen2.5-7B-Instruct` |
| Strategy | P2 — explicit constraint-by-constraint verification, followed by `Final Answer: A/B` |
| Model weights | Frozen; no fine-tuning |
| Decoding | Deterministic / greedy |
| Random seed | 42 |
| Batch size | 16 |
| Max model length | 8192 tokens |
| Max generated tokens | 512 |
| GPU memory utilization | 0.75 |
| Runtime environment | `llm_deploy_cu128` on `supermario1`, vLLM |
| Scoring | Pairwise Win Rate (invalid/unparseable selections counted incorrect) |

The positive and hard-negative labels were hidden from the model and presented as Candidate A/B with reproducible ordering.

## Results

| Domain | Correct / Total | Win Rate | Invalid outputs | Generated tokens |
|---|---:|---:|---:|---:|
| Books | 56 / 100 | 56.0% | 2 | 19,263 |
| Movies | 82 / 100 | 82.0% | 2 | 19,490 |
| People | 69 / 100 | 69.0% | 1 | 29,656 |
| Medical Case | 79 / 100 | 79.0% | 5 | 21,263 |
| Legal Document | 64 / 100 | 64.0% | 3 | 24,296 |
| **Overall** | **350 / 500** | **70.0%** | **13** | **113,968** |

**Inference elapsed time:** 132.45 seconds (as reported by the script).  
**Invalid output rate:** 13 / 500 = 2.6%.  
**Average output tokens per example:** 113,968 / 500 = 227.94.

## Observations

- P2 achieved **70.0% overall Win Rate** on the 500 evaluated Query10 pairs.
- **Medical Case** had the highest Win Rate (79.0%); **Books** had the lowest (56.0%).
- **People** generated the most output tokens (29,656), while **Medical Case** had the most invalid outputs (5).
- The 13 invalid decisions were counted as incorrect. Their causes (e.g., failure to produce the required final answer or hitting the generation limit) have **not yet been diagnosed**.
- This is a preliminary, first-100-per-domain subset and a single 10-condition setting; it is not a full benchmark evaluation.

## Files and Reproduction

**Project:** `~/src/mulconir`  
**Script:** `scripts/p2_multiconir.py`  
**Input pairs:** `data/p0_pairs.jsonl`  
**Predictions:** `results/p2_query10_500/predictions.jsonl`  
**Summary:** `results/p2_query10_500/summary.json`

```bash
cd ~/src/mulconir
source /media/Bootes/bochaoy/venvs/llm_deploy_cu128/bin/activate

python scripts/p2_multiconir.py \
  --pairs data/p0_pairs.jsonl \
  --model models/Qwen2.5-7B-Instruct \
  --outdir results/p2_query10_500 \
  --per-domain 100 \
  --seed 42 \
  --batch-size 16 \
  --max-model-len 8192 \
  --max-tokens 512 \
  --gpu-memory-utilization 0.75
```

## Next Step
Inspect the 13 invalid predictions and determine whether they reflect malformed responses, exhausted output budgets, or other parsing issues. Keep the original prediction file unchanged for reproducibility.
