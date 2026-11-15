# MultiConIR — P1 Explicit Constraint Guidance Experiment Log

**Date:** 2026-11-14  
**Status:** Completed (500/500)  
**Host / project:** `supermario1` / `~/src/mulconir`  
**Environment:** `/media/Bootes/bochaoy/venvs/llm_deploy_cu128`  
**Inference engine:** vLLM 0.11.1; single GPU, BF16

## Objective
Evaluate whether explicit guidance to consider every constraint improves generative pairwise document selection over P0 Minimal Prompt on ten-condition MultiConIR queries.

## Setup
- **Model:** local `models/Qwen2.5-7B-Instruct` (weights fixed)
- **Strategy:** P1 (Explicit Constraint Guidance); final A/B choice
- **Dataset:** MultiConIR Task 1; five domains, 100 samples each (first 100 rows per domain)
- **Input:** `Query10` + positive document + `HN1` hard negative; candidates A/B with hidden labels
- **Pairs:** `data/p0_pairs.jsonl` (same 500-pair file as P0)
- **Seed:** 42; **batch size:** 16; **max model length:** 8192; **max generated tokens:** 24; **GPU memory utilization:** 0.75
- **Context check:** all 500 inputs fit; longest 1,660 tokens (`Legal Document_89`)
- **Evaluation:** pairwise Win Rate (correct A/B selections ÷ 100 within each domain); invalid outputs counted separately

## Launch command
```bash
cd ~/src/mulconir
source /media/Bootes/bochaoy/venvs/llm_deploy_cu128/bin/activate
python scripts/p1_multiconir.py \
  --pairs data/p0_pairs.jsonl \
  --model models/Qwen2.5-7B-Instruct \
  --outdir results/p1_query10_500 \
  --per-domain 100 \
  --seed 42 \
  --batch-size 16 \
  --max-model-len 8192 \
  --max-tokens 24 \
  --gpu-memory-utilization 0.75
```

## Results

| Domain | Correct / Total | P1 Win Rate | P0 Win Rate | P1 − P0 |
|---|---:|---:|---:|---:|
| Books | 62 / 100 | 62% | 56% | +6 pp |
| Movies | 83 / 100 | 83% | 79% | +4 pp |
| People | 66 / 100 | 66% | 63% | +3 pp |
| Medical Case | 74 / 100 | 74% | 70% | +4 pp |
| Legal Document | 75 / 100 | 75% | 73% | +2 pp |
| **Overall** | **360 / 500** | **72.0%** | **68.2%** | **+3.8 pp** |

**P1 runtime and output:** 23.90 s (script-reported elapsed); 0 invalid decisions; 2,500 output tokens total (500 per domain, 5.0 per decision on average). All 500 samples completed.

**P0 comparison:** 341/500 correct; 68.2% Win Rate; runtime 23.53 s (earlier run). Runtime differences are descriptive only, as execution conditions and warmup may vary.

## Observations and limitations
- P1 improves the aggregate result by **19 additional correct selections** and **3.8 percentage points** relative to P0. Every domain shows a positive aggregate change, with the largest gain in Books (+6 pp).
- Domain-level totals alone do **not** reveal which individual queries P1 fixed or broke. Analyze paired predictions before making significance claims.
- This is a preliminary subset of the first 100 samples per domain and evaluates only `Query10` against `HN1`; it does not establish trends over condition count or generalize to the full benchmark.
- The script reports generated-token totals, not per-request token usage or full end-to-end resource cost. The 23.90 s elapsed figure should be interpreted according to the script's timer placement.

## Outputs
- `results/p1_query10_500/predictions.jsonl`
- `results/p1_query10_500/summary.json`
- Compare with `results/p0_query10_500/predictions.jsonl` and `summary.json`

## Next steps
1. Run P2 on the **same 500 pairs with the same candidate-order assignment**; capture accuracy, invalid decisions, output-token count, and latency.
2. Compare P0/P1/P2 at the **sample level** (fixed, broken, overlap; optionally paired confidence intervals or McNemar test).
3. Extend to multiple query complexity levels and a held-out, non-order-biased sample when ready for final evaluation.
