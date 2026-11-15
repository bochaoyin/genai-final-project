# Experiment Log — MultiConIR P0 Baseline (Query10 vs HN1)

**Date:** 2026-11-14  
**Status:** Completed — 500/500 inference decisions

## Objective
Evaluate a minimal-prompt generative pairwise reranker on 10-condition queries from MultiConIR Task 1, using the designated HN1 hard negative against each positive document. This is a preliminary fixed-subset baseline for later P1/P2 comparisons.

## Environment and code
- **Host:** `supermario1`
- **Project:** `~/src/mulconir`
- **Environment:** `/media/Bootes/bochaoy/venvs/llm_deploy_cu128`
- **Script:** `scripts/p0_multiconir.py`
- **Model:** `models/Qwen2.5-7B-Instruct` (Qwen2.5-7B-Instruct)
- **Data source:** `MultiConIR/datasets/Task1/{domain}_Task1.csv`
- **Built pairs:** `data/p0_pairs.jsonl`
- **Output:** `results/p0_query10_500/predictions.jsonl` (per-sample predictions)
- **Reported seed:** 42

## Dataset and evaluation
- Five domains: Books, Movies, People, Medical Case, Legal Document.
- First 100 rows per domain; **500 total pairs** (not a random representative test split).
- Each pair: `Query10` + `Positive` + `HN1`, displayed in randomized A/B order without revealing the positive label.
- P0 prompt: choose the document that best matches the query; output `Final Answer: A` or `Final Answer: B`.
- Metric: pairwise win rate = number of correct A/B decisions / number of evaluated pairs. Invalid answers count as incorrect.
- Dataset build produced 500 rows; dry-run validated 500 pairs across all 5 domains.

## Inference settings
Command used:

```bash
python scripts/p0_multiconir.py \
  --run \
  --pairs data/p0_pairs.jsonl \
  --model models/Qwen2.5-7B-Instruct \
  --outdir results/p0_query10_500 \
  --per-domain 100 \
  --seed 42 \
  --batch-size 16 \
  --max-model-len 8192 \
  --max-tokens 24 \
  --gpu-memory-utilization 0.75
```

- **Decoding:** deterministic/greedy as configured in script (verify configuration for report).
- **GPU/backend:** CUDA, vLLM FLASH_ATTN backend.
- **Model weight memory reported by vLLM:** 14.2488 GiB.
- **Inference elapsed (reported):** 23.53 s; model initialization time is shown separately in engine logs.

## Results

| Domain | Correct | Total | Invalid | Output tokens | Win Rate |
|---|---:|---:|---:|---:|---:|
| Books | 56 | 100 | 0 | 500 | 56.0% |
| Movies | 79 | 100 | 0 | 500 | 79.0% |
| People | 63 | 100 | 0 | 500 | 63.0% |
| Medical Case | 70 | 100 | 0 | 500 | 70.0% |
| Legal Document | 73 | 100 | 0 | 500 | 73.0% |
| **Overall** | **341** | **500** | **0** | **2500** | **68.2%** |

**Observations:** Movies performed best (79%); Books performed worst (56%). All 500 outputs were parseable (0 invalid). Each output used 5 generated tokens according to the reported totals.

## Interpretation and limitations
- The preliminary P0 baseline obtained **68.2% pairwise win rate** on the selected Query10 / HN1 pairs.
- This is **not** an end-to-end retrieval score or full benchmark result; candidates were supplied to the model.
- Results reflect the **first 100** source rows of each domain and should not be generalized without broader evaluation.
- HN1 was selected as the hardest-negative field under the assumed MultiConIR Task 1 convention; confirm the official negative-order convention before publication.
- Wall-clock inference time should not be confused with end-to-end runtime including model startup.

## Next steps
1. Preserve the exact 500 pairs and A/B assignments for fair P1/P2 comparison.
2. Run P1 (explicit constraint guidance) and P2 (constraint-by-constraint verification) on the same pairs.
3. Compare overall and per-domain WR, invalid counts, output tokens, and latency.
4. Inspect failure cases, particularly Books, and test order-swapped examples for position bias.
5. Expand beyond the first 100 rows and evaluate additional query complexity levels for the final study.

## Console summary (verbatim key fields)

```json
{
  "model": "models/Qwen2.5-7B-Instruct",
  "seed": 42,
  "elapsed_sec": 23.53,
  "overall": {"correct": 341, "total": 500, "win_rate": 0.682},
  "domains": {
    "Books": {"correct": 56, "total": 100, "invalid": 0, "output_tokens": 500, "win_rate": 0.56},
    "Movies": {"correct": 79, "total": 100, "invalid": 0, "output_tokens": 500, "win_rate": 0.79},
    "People": {"correct": 63, "total": 100, "invalid": 0, "output_tokens": 500, "win_rate": 0.63},
    "Medical Case": {"correct": 70, "total": 100, "invalid": 0, "output_tokens": 500, "win_rate": 0.7},
    "Legal Document": {"correct": 73, "total": 100, "invalid": 0, "output_tokens": 500, "win_rate": 0.73}
  }
}
```
