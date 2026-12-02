# Constraint-Aware Prompting for Multi-Condition Information Retrieval

**Consolidated Final Experiment Results — Updated December 2, 2026**  
**Course:** CMU 10-423/623/723 Generative AI  
**Base model:** Qwen2.5-7B-Instruct  
**Task:** MultiConIR Task 1 (Complexity Robustness)  
**Source branch:** [`hanwenyang092/final-experiments`](https://github.com/bochaoyin/genai-final-project/tree/hanwenyang092/final-experiments)

> **Scope and source integrity.** This document combines (A) the final matched-complexity evaluation, (B) the independent final latency benchmark, (C) the original 500-pair midpoint diagnostic experiments, and (D) the BM25 literature replication. They have different datasets/protocols; results must not be merged or compared as if they were the same test set. Values come from the provided project README and the publicly accessible branch files linked below. Figures not directly available are marked as such rather than invented.

## 1. Executive summary — conclusions aligned with the FINAL evaluation

1. **Prompt effectiveness depends on query complexity.** In the final, held-out 2,000-pair comparison, P2 beats P1 at `k=10` by **8.60 percentage points (pp)** (95% paired bootstrap CI **[4.80, 12.40]**) but loses to P1 at `k=1` by **8.80 pp** (CI **[-12.20, -5.40]**). P2 therefore cannot be described as universally worse or universally better. Overall P0/P1/P2 win rates are **73.60% / 75.45% / 76.25%**.
2. **Detailed verification has substantial inference cost.** On the 2,000-pair final evaluation P2 generates **308,405** tokens versus P1's **10,019** (about **30.8x**) and takes **768.41 s** versus **298.89 s** (about **2.57x**) of evaluation-loop time, excluding model initialization.
3. **Task-aligned SFT still helps on the protected final split.** A **fresh** MultiConIR FT-1 adapter reaches **84.35%** with P1 on the same 2,000 pairs, versus frozen P1's **75.45%**: **+8.90 pp**, CI **[7.05, 10.85]**. This is a more defensible final finding than the older 97.2% diagnostic result. It does not establish a matched-size comparison against FollowIR.
4. **Inference formulation matters independently of binary fine-tuning.** On the *older 500-pair diagnostic set*, frozen Qwen with Yes/No logit scoring reaches **87.4%**, versus binary-LoRA scoring **89.6%** (+2.2 pp). The large 19.8 pp gap between binary-LoRA scoring (89.6%) and binary-LoRA P1 generation (69.8%) is therefore **not evidence that binary fine-tuning alone produced the entire benefit**.
5. **Position/order sensitivity remains substantial.** When swapping candidate order on 200 selected examples per prompt, agreement on the selected *document* is **50.5%** (P0), **51.0%** (P1), and approximately **58.8%** (P2), restricted to jointly valid answers.
6. **Literature baseline replication is complete.** CPU BM25 reproduces published Task 1 Table 2 values to two decimals at **9/10** complexity levels over **23,070 official comparisons**; `k=7` differs by **0.04 pp** after rounding.

**Main scientific story:** Query-complexity-aware verification has a conditional quality benefit but costs markedly more computation; clean task-aligned fine-tuning improves performance; binary inference format and A/B position can affect conclusions. The old midpoint results are retained for traceability, not promoted as final generalization results.

## 2. Experimental methods and evaluation boundaries

### 2.1 Prompt variants

| Prompt | Instruction | Required output | Generation limit |
|---|---|---|---:|
| **P0: Minimal** | Select the better-matching document with little guidance | `Final Answer: A/B` | 24 output tokens |
| **P1: Explicit constraints** | Explicitly consider *every* query constraint, not only overall topical similarity | `Final Answer: A/B` | 24 output tokens |
| **P2: Constraint verification** | Enumerate constraints and assess both candidates as `Satisfied`, `Violated`, or `Unknown` | Checklist followed by `Final Answer: A/B` | 512 output tokens |

All strategies use Qwen2.5-7B-Instruct and deterministic decoding (`temperature=0`). For a controlled comparison, the same query, paired candidates, and original candidate order are used within each comparison. Missing, malformed, and ambiguous A/B answers count as **incorrect**, not as excluded examples. **Pairwise win rate = number of correct selections / number of evaluated pairs**.

### 2.2 Separate datasets/evaluations

| Set | Data and pairing | Main use | Important distinction |
|---|---|---|---|
| **Midpoint diagnostic** | 500 `Query10/Positive/HN1` pairs, first 100 source rows from each of 5 domains, A/B seed 42 | Original 13 model/prompt evaluations; binary scoring | Reused during development; may involve source overlap with the original FT-1 training pool |
| **Final matched-complexity evaluation** | 500 new source groups (100/domain) × `k ∈ {1,4,7,10}` = **2,000 pairs per prompt**, released `Query{k}/Positive/HN{k}` pairing | Main final accuracy/statistical comparisons; fresh FT-1 | Different query/negative construction from midpoint; protected source groups in fresh FT-1 |
| **Dedicated latency benchmark** | 500 requests per `k × prompt` cell, **k ∈ {1,3,5}** | E2E request latency, TTFT, throughput, output tokens | **1,3,5**, not 1,4,7,10; timing is not a substitute for accuracy results |
| **BM25 published-protocol replication** | 23,070 official comparisons over k=1 to k=10 | Reproduce literature baseline | Dataset size and macro-averaging differ from 2,000-pair final test |

The five domains are **Books, Movies, People, Medical Case, and Legal Document**. The source-group bootstrap confidence intervals resample groups within each domain. The final 2,000-pair experiment represents 500 groups repeated across four complexity levels, not 2,000 independent source documents.

## 3. FINAL: frozen Qwen prompting results across complexity

**Primary final accuracy table** (500 pairs at each k, 2,000 pairs per prompt):

| Number of constraints (k) | P0 Minimal | P1 Explicit | P2 Verification | Best |
|---:|---:|---:|---:|---|
| 1 | **84.6%** | 84.4% | 75.6% | P0 |
| 4 | 77.6% | **79.6%** | **79.6%** | P1/P2 tie |
| 7 | 71.2% | 75.0% | **78.4%** | P2 |
| 10 | 61.0% | 62.8% | **71.4%** | P2 |
| **Overall (2,000)** | 73.60% | 75.45% | **76.25%** | P2 |

**Paired effects and uncertainty:**

| Contrast | Difference in win rate | 95% paired bootstrap interval | Interpretation |
|---|---:|---|---|
| P1 minus P0, all levels | **+1.85 pp** | [0.65, 3.05] pp | Modest overall gain from explicit constraints |
| P2 minus P1, k=1 | **-8.80 pp** | [-12.20, -5.40] pp | Verification hurts simple queries |
| P2 minus P1, k=10 | **+8.60 pp** | [4.80, 12.40] pp | Verification helps complex queries |

At k=7 P2 exceeds P1 by **3.4 pp**; at k=4 they tie. Intervals for these two particular contrasts were not quoted in the accessible README, so none are claimed here.

### 3.1 FINAL output cost and evaluation-loop time

| Prompt | Output tokens across 2,000 pairs | Logged evaluation-loop time | Description |
|---|---:|---:|---|
| P0 | Not directly quoted in accessible final summary | Not directly quoted in accessible final summary | Per-run logs may contain values |
| **P1** | **10,019** | **298.89 s** | Low-output prompt |
| **P2** | **308,405** | **768.41 s** | Long checklist prompt |
| **P2/P1 ratio** | **30.78x** | **2.57x** | Ratio of totals, not individual-request latency |

**Caution:** These are evaluation-loop wall times, **not** E2E per-request latency. They exclude model initialization; the runtime environment and batching can affect the ratio. The exact P0 final totals were not stated in the accessible README and are intentionally not inferred from token budgets.

Sources: [final branch README](https://github.com/bochaoyin/genai-final-project/blob/hanwenyang092/final-experiments/README.md); results referenced therein: `results/final_task1_base`, `results/final_task1_analysis`.

## 4. FINAL: fresh FT-1 MultiConIR pairwise SFT

The original FT-1 checkpoint was **not** reused for the final protected evaluation. A new adapter was trained after reserving final source groups, checking exact document overlap against evaluation data, and screening exact train/validation overlap.

### 4.1 Fresh FT-1 training configuration and results

| Item | Recorded value |
|---|---|
| Base model | Qwen2.5-7B-Instruct |
| Training source | MultiConIR pairwise |
| Training examples | **2,352** |
| Validation examples | **131** |
| Epochs | **1** |
| Optimizer steps | **147** |
| Training/validation time | **2,192.47 s** |
| GPU | **NVIDIA RTX 5090 Laptop GPU** |
| Evaluation | Original frozen **P1** prompt on all 2,000 final pairs |

The original experiment used LoRA rank 16 / alpha 32 / LR 1e-4 / effective batch 16; the fresh run used a corresponding one-epoch LoRA recipe, but the publicly summarized final training result does not itself enumerate every effective hyperparameter. Verify fresh `config.json`/checkpoint metadata before claiming exact identical settings.

### 4.2 Fresh FT-1 on the same 2,000 final examples

| k | Frozen Qwen + P1 | Fresh MultiConIR FT-1 + P1 | FT-1 gain |
|---:|---:|---:|---:|
| 1 | 84.4% | **97.6%** | +13.2 pp |
| 4 | 79.6% | **88.6%** | +9.0 pp |
| 7 | 75.0% | **81.6%** | +6.6 pp |
| 10 | 62.8% | **69.6%** | +6.8 pp |
| **Overall** | **75.45%** | **84.35%** | **+8.90 pp** |

- **Correct:** 1,687 / 2,000.
- **95% paired bootstrap CI for FT-1 − frozen P1:** **[7.05, 10.85] pp**.
- This is a direct same-test-set comparison; the two versions use different model weights but the same P1 prompt and test pairs.
- The historical midpoint **97.2%** and new final **84.35%** come from different datasets, pairing choices, and training splits. Their numerical difference **must not** be attributed entirely to leakage.
- Source-group disjointness plus exact-document checks strengthen validity, but do not eliminate every possible semantic near-duplicate; the study does not yet include matched-size FollowIR fine-tuning on this final test set.

Source: [final branch README](https://github.com/bochaoyin/genai-final-project/blob/hanwenyang092/final-experiments/README.md), `results/final_task1_ft1`, `results/final_task1_analysis_complete`.

## 5. FINAL: dedicated latency benchmark (Hanwen's branch)

**Verified actual result file:** [`results/final_task1_latency_135/latency.csv`](https://github.com/bochaoyin/genai-final-project/blob/hanwenyang092/final-experiments/results/final_task1_latency_135/latency.csv).  
**Verified measurement script:** [`scripts/benchmark_complexity_latency.py`](https://github.com/bochaoyin/genai-final-project/blob/hanwenyang092/final-experiments/scripts/benchmark_complexity_latency.py).

Each row below is **500 requests**. The reported E2E and TTFT are mean **per-request** values derived from vLLM metrics. `Total wall` is the total *measured-batch* wall time for a cell, **not** sum of per-request latencies. `Req/s` is 500 divided by that wall time. `Output tokens` is the number of generated tokens across that cell.

| k | Prompt | Requests | Mean E2E (s) | Mean TTFT (s) | Total wall (s) | Requests/s | Output tokens |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | P0 | 500 | 8.458 | 5.009 | 71.123 | 7.030 | 2,500 |
| 1 | P1 | 500 | 9.222 | 5.467 | 78.672 | 6.356 | 2,519 |
| 1 | P2 | 500 | 15.940 | 6.331 | 192.194 | 2.602 | 49,888 |
| 3 | P0 | 500 | 8.874 | 5.250 | 74.939 | 6.672 | 2,500 |
| 3 | P1 | 500 | 9.581 | 5.684 | 81.695 | 6.120 | 2,500 |
| 3 | P2 | 500 | 16.759 | 6.442 | 168.024 | 2.976 | 53,805 |
| 5 | P0 | 500 | 9.198 | 5.450 | 77.956 | 6.414 | 2,500 |
| 5 | P1 | 500 | 9.862 | 5.864 | 84.416 | 5.923 | 2,500 |
| 5 | P2 | 500 | 18.575 | 6.579 | 177.859 | 2.811 | 66,188 |

### 5.1 What the latency measurements show

- **P2 produces much longer outputs** at all three measured complexity levels: **49,888 / 53,805 / 66,188** total tokens, versus roughly **2,500** for P0/P1.
- **Mean E2E rises with query complexity** in these measurements: P2 **15.94 → 16.76 → 18.57 s** for k=1/3/5; P1 **9.22 → 9.58 → 9.86 s**.
- **TTFT also increases modestly**: P2 **6.33 → 6.44 → 6.58 s**; P1 **5.47 → 5.68 → 5.86 s**.
- At **k=5**, P2 mean E2E (**18.575 s**) is approximately **1.88x** P1 (**9.862 s**), while P2 generates **26.48x** as many output tokens. The wall-time/throughput ratios differ from the per-request E2E ratios because requests are batched and processed concurrently.
- P2 measured throughput is **2.60–2.98 requests/s**, versus P1 **5.92–6.36 requests/s**.

### 5.2 Measurement configuration / comparability notes

The benchmark implementation records `vllm:e2e_request_latency_seconds` and `vllm:time_to_first_token_seconds`; it also counts generated tokens and measures completed batch wall times. It uses deterministic generation, BF16, **batch size up to 64**, a **16-request warm-up per cell**, and **prefix caching disabled**. Model initialization, input preparation/tokenization, and warm-up are excluded from timed batch totals. Measurements can be affected by GPU, backend, batch size, and concurrency; these are **batched serving measurements**, not isolated one-request timings.

**Important:** Latency k=1/3/5 and final accuracy k=1/4/7/10 are separate runs. Do not claim that the k=3/5 latency table is the per-request latency of the k=4/7/10 accuracy experiment.

## 6. FINAL: position-bias / reversed-order check

**Verified raw file:** [`results/final_task1_analysis_swap/position_bias.csv`](https://github.com/bochaoyin/genai-final-project/blob/hanwenyang092/final-experiments/results/final_task1_analysis_swap/position_bias.csv).

`Same document` means the model selected the **same underlying document** after swapping which one appears as A or B, only among pairs where both outputs are valid. `Original wins` and `swapped wins` count correct selections among all 50 evaluated pairs per row. These are not the same quantity as consistency.

| Prompt | k | Checked pairs | Both valid | Same document | Original wins | Swapped wins |
|---|---:|---:|---:|---:|---:|---:|
| P0 | 1 | 50 | 50 | 39 | 45 | 44 |
| P0 | 4 | 50 | 50 | 30 | 34 | 42 |
| P0 | 7 | 50 | 50 | 22 | 35 | 37 |
| P0 | 10 | 50 | 50 | 10 | 30 | 30 |
| P1 | 1 | 50 | 50 | 39 | 44 | 45 |
| P1 | 4 | 50 | 50 | 29 | 37 | 42 |
| P1 | 7 | 50 | 50 | 22 | 37 | 35 |
| P1 | 10 | 50 | 50 | 12 | 32 | 30 |
| P2 | 1 | 50 | 47 | 31 | 40 | 41 |
| P2 | 4 | 50 | 48 | 30 | 38 | 42 |
| P2 | 7 | 50 | 49 | 30 | 39 | 39 |
| P2 | 10 | 50 | 50 | 23 | 32 | 39 |

**Aggregate consistency:**

| Prompt | Both-valid denominator | Same-document count | Same-document consistency |
|---|---:|---:|---:|
| P0 | 200 | 101 | **50.5%** |
| P1 | 200 | 102 | **51.0%** |
| P2 | 194 | 114 | **58.76% ≈ 58.8%** |

The low consistency scores indicate **strong candidate-position sensitivity**; do not confuse document-choice consistency with win rate. Results may vary across complexity levels and are based on a 200-pair subsample rather than the entire final evaluation.

## 7. FINAL: BM25 published literature replication

**Verified file:** [`results/final_bm25/summary.json`](https://github.com/bochaoyin/genai-final-project/blob/hanwenyang092/final-experiments/results/final_bm25/summary.json).  
**Protocol:** Released MultiConIR Task 1 `Query{k}` / `Positive` / `HN{k}` comparison; a win requires positive BM25 score to be **strictly greater** than negative score. The published Table 2 is reproduced using macro-averaging across five domains.

| k | Published Table 2 (%) | Reproduced (%) | Difference (approx. pp) |
|---:|---:|---:|---:|
| 1 | 28.59 | 28.59 | -0.0015 |
| 2 | 34.00 | 34.00 | -0.0031 |
| 3 | 33.14 | 33.14 | +0.0031 |
| 4 | 36.53 | 36.53 | -0.0023 |
| 5 | 37.38 | 37.38 | +0.0046 |
| 6 | 37.95 | 37.95 | -0.0048 |
| 7 | 38.08 | **38.12** | **+0.0430** |
| 8 | 38.41 | 38.41 | -0.0043 |
| 9 | 38.86 | 38.86 | -0.0048 |
| 10 | 39.87 | 39.87 | -0.0015 |

- All **23,070** official comparisons were processed (2,307 per complexity level, distributed across domains).
- Nine reproduced values agree with the publication to two decimals.
- `k=7` differs by about **0.04 pp**, very small but explicitly reported.
- Logged BM25 scoring elapsed time: **8.03 s** (CPU replication run), **not** directly comparable to GPU generative inference latency.
- These BM25 scores should not be plotted as if they had the same 500-pair denominator as each cell of the final LLM evaluation.

## 8. MIDPOINT (historical): complete 500-pair diagnostic results

> All results in this section refer to the **original** 500 Query10/Positive/HN1 pairs, **not** the new final 2,000 pairs. Preserve them for experimental history and SFT analysis; they do not supersede the final generalization evaluation.

### 8.1 All 13 evaluation outcomes

**Pairwise win rate (%):**

| Model | P0 | P1 | P2 | Independent Yes/No scoring |
|---|---:|---:|---:|---:|
| Base Qwen | 68.2 | **72.0** | 70.0 | **87.4** *(added final control, same diagnostic set)* |
| FT-1 MultiConIR Pairwise | 96.8 | **97.2** | 86.8 | — |
| FT-2 FollowIR Pairwise | 71.6 | **75.2** | 67.8 | — |
| V1 FollowIR Binary | 66.6 | 69.8 | 62.6 | **89.6** |

The original *13 outcomes* are 3 base prompting + 9 adapter prompting + 1 V1 binary scoring. The **87.4% base binary-scoring control** is an additional, later run on the same diagnostic pairs, not part of the original 13.

**Accuracy changes versus base prompt (pp):**

| Adapter | ΔP0 | ΔP1 | ΔP2 |
|---|---:|---:|---:|
| FT-1 MultiConIR Pairwise | +28.6 | +25.2 | +16.8 |
| FT-2 FollowIR Pairwise | +3.4 | +3.2 | -2.2 |
| V1 FollowIR Binary with A/B generation | -1.6 | -2.2 | -7.4 |

### 8.2 Diagnostic per-domain win rates (each domain = 100 pairs)

| Model / method | Books | Movies | People | Medical | Legal | Overall |
|---|---:|---:|---:|---:|---:|---:|
| Base + P0 | 56 | 79 | 63 | 70 | 73 | 68.2 |
| Base + P1 | 62 | 83 | 66 | 74 | 75 | 72.0 |
| Base + P2 | 56 | 82 | 69 | 79 | 64 | 70.0 |
| FT-1 + P0 | 96 | 96 | 98 | 98 | 96 | 96.8 |
| FT-1 + P1 | 98 | 96 | 98 | 97 | 97 | 97.2 |
| FT-1 + P2 | 83 | 90 | 87 | 92 | 82 | 86.8 |
| FT-2 + P0 | 60 | 81 | 66 | 73 | 78 | 71.6 |
| FT-2 + P1 | 64 | 84 | 72 | 77 | 79 | 75.2 |
| FT-2 + P2 | 55 | 79 | 66 | 74 | 65 | 67.8 |
| V1 + P0 | 53 | 79 | 63 | 68 | 70 | 66.6 |
| V1 + P1 | 58 | 83 | 67 | 71 | 70 | 69.8 |
| V1 + P2 | 50 | 74 | 62 | 69 | 58 | 62.6 |
| V1 + binary scoring | **89** | **90** | **89** | **92** | **88** | **89.6** |

### 8.3 Original 3 LoRA training runs

| Run | Supervision | Train | Validation | Optimizer steps | Last training loss | Validation loss | Training time |
|---|---|---:|---:|---:|---:|---:|---:|
| FT-1 MultiConIR Pairwise | A/B `Final Answer` | 3,252 | 181 | 204 | 0.000535 | 0.010172 | 1,137.44 s |
| FT-2 FollowIR Pairwise | Same-query binary-labeled document pairs → A/B | 886 | **49** | 56 | ~9.93e-8 | 0.010373 | 192.01 s |
| V1 FollowIR Binary | Individual document `Yes`/`No` | 1,598 | 178 | 100 | 0.000392 | 0.013905 | 336.53 s |

Shared original LoRA recipe: rank **16**, alpha **32**, learning rate **1e-4**, effective batch **16** (microbatch 1 × gradient accumulation 16), BF16, **one epoch**, seed **42**. The adapters were trained independently from the same base. Trainable parameters: **40,370,176 / 7,655,986,688 = 0.5273%**. Losses are on supervised assistant completion tokens, **not** retrieval accuracy.

Original FT-1's 3,252 training examples came from 1,626 source pairs augmented in both A/B orders. FT-2 generated 886 augmented examples from 443 training pairs; V1 uses individual binary-labeled documents.

### 8.4 Original inference efficiency: ALL 13 runs

| Model | Method | Correct/500 | Invalid generated outputs | Output tokens | Evaluation-loop time (s) |
|---|---|---:|---:|---:|---:|
| Base | P0 | 341 | 0 | 2,500 | 23.53 |
| Base | P1 | 360 | 0 | 2,500 | 23.90 |
| Base | P2 | 350 | 13 | 113,968 | 132.45 |
| FT-1 MultiConIR | P0 | 484 | 0 | 2,500 | 27.41 |
| FT-1 MultiConIR | P1 | 486 | 0 | 2,500 | 27.47 |
| FT-1 MultiConIR | P2 | 434 | 11 | 116,443 | 166.02 |
| FT-2 FollowIR | P0 | 358 | 0 | 2,500 | 27.42 |
| FT-2 FollowIR | P1 | 376 | 0 | 2,500 | 27.46 |
| FT-2 FollowIR | P2 | 339 | 14 | 112,387 | 153.35 |
| V1 FollowIR Binary | P0 | 333 | 0 | 2,500 | 27.74 |
| V1 FollowIR Binary | P1 | 349 | 0 | 2,500 | 27.66 |
| V1 FollowIR Binary | P2 | 313 | 4 | 111,769 | 151.37 |
| V1 FollowIR Binary | Independent score | 448 | 0 (11 score ties) | N/A; logits, not generated answer | 68.05 |

Old base-model P2/P1 token ratio: **113,968 / 2,500 ≈ 45.6x**; time ratio **132.45 / 23.90 ≈ 5.54x**. These numbers apply only to the **old diagnostic run**, not to the final 2,000-pair run or dedicated latency benchmark. Loop times exclude model loading and should not be reported as per-request latency.

### 8.5 Binary scoring control, correctly interpreted

Binary relevance score per query/document:

\[s(q,d)=\ell_{\mathrm{Yes}}(q,d)-\ell_{\mathrm{No}}(q,d).\]

Both candidates are scored independently using first-token Yes/No logits; choose the higher score; ties are incorrect. Each 500-pair run requires 1,000 candidate-document scoring judgments.

| Same diagnostic dataset | Win rate | Correct/500 | Notes |
|---|---:|---:|---|
| Frozen Qwen + independent Yes/No scoring | **87.4%** | **437** | New same-formulation base control |
| FollowIR Binary LoRA + independent scoring | **89.6%** | **448** | 11 ties (incorrect) |
| FollowIR Binary LoRA + P1 A/B generation | **69.8%** | **349** | Different inference format |

Important distinctions:
- **Binary SFT gain with fixed scoring format:** **+2.2 pp** versus unadapted Qwen; no matched confidence interval was provided, so no significance claim.
- **Inference-formulation change with fixed binary adapter:** **+19.8 pp** for scoring vs P1 generation, but comparing two inference methods is not proof of why they differ.
- These 500-pair comparisons cannot be treated as final 2,000-pair results.

## 9. Research conclusions and interpretation

### 9.1 Final supported conclusions

**A. The appropriate prompting strategy depends on constraint count.** For k=1, P0/P1 short answers do better; for k=7 and k=10, detailed P2 verification yields better accuracy. This motivates *complexity-aware routing* between concise prompts and explicit verification, but routing itself has **not** been evaluated and should be framed as future work rather than a completed result.

**B. More output tokens can buy conditional accuracy, not universal improvement.** P2 is the overall accuracy leader among frozen prompts in the final set (76.25%), but P1 is substantially cheaper in output tokens and loop time. The dedicated k=1/3/5 latency run independently confirms elevated mean E2E and reduced throughput for P2.

**C. Task-specific pairwise SFT generalizes better than suggested by midpoint caveats alone.** Source-protected fresh FT-1 reaches 84.35% (+8.90 pp vs frozen P1). The older 97.2% is historical diagnostic performance and not the headline final hold-out claim.

**D. Binary scoring is strong even without binary fine-tuning.** Frozen scoring at 87.4% narrows the additional demonstrated effect of the FollowIR binary adapter to 2.2 pp on the diagnostic subset.

**E. Order effects and experimental protocol matter.** A/B order-swap consistency is low, emphasizing fixed assignment for controlled comparisons and the value of reporting both orders where practical. BM25 replication supports the correctness of the benchmark protocol implementation.

### 9.2 Limitations / not-yet-established claims

- Fresh FT-1 was only tested with **P1** in the final 2,000-pair report; final P0/P2 FT-1 values are not reported here.
- Original FT-2 FollowIR pairwise and V1 binary LoRA results are from the **500-pair diagnostic** set. A matched-size, protected 2,000-pair FollowIR comparison is not yet documented.
- Exact-text source screening is not a full semantic near-duplicate audit. Strong causal interpretations of the old 97.2% versus new 84.35% difference are unwarranted.
- P2's final accuracy advantage at high complexity must be considered alongside increased latency and tokens. A selective/computation-budget-matched routing strategy remains a proposed experiment.
- Original diagnostic summary's blanket statement “P2 consistently underperforms P1” is **outdated if used as the overall final conclusion**. It describes only the original diagnostic variants.
- All latency means are **batched** vLLM request measurements, not single-request user-facing service-level latency; they exclude initialization and warm-up.
- The 23,070-comparison BM25 macro average is on a different denominator than the matched 2,000-pair LLM evaluation; comparison requires matched evaluation pairs if claiming absolute algorithmic superiority.

## 10. Suggested presentation tables and charts

For the final report/poster, prioritize: (1) 4×3 final **accuracy-vs-constraint-count** line plot; (2) fresh FT-1 vs frozen P1 across k; (3) a **quality vs cost** visual comparing P1 and P2 with output tokens and loop time; (4) dedicated k=1/3/5 **E2E / TTFT / throughput** latency table; (5) compact BM25 replication and order-swap consistency; (6) a smaller **historical diagnostic** table including three LoRA variants and the binary scoring base control. Clearly label every chart with the correct split and pair counts.

## 11. Source index and reproducibility

### Verified public branch/source paths

- [Branch README](https://github.com/bochaoyin/genai-final-project/blob/hanwenyang092/final-experiments/README.md) — final prompting, fresh FT-1, aggregate tokens/times/CIs, and historical diagnostic logs.
- [Dedicated latency CSV](https://github.com/bochaoyin/genai-final-project/blob/hanwenyang092/final-experiments/results/final_task1_latency_135/latency.csv) — **all nine** latency/TTFT/throughput/output-token rows above.
- [Dedicated latency script](https://github.com/bochaoyin/genai-final-project/blob/hanwenyang092/final-experiments/scripts/benchmark_complexity_latency.py) — how vLLM metrics and batch wall time are recorded.
- [BM25 summary JSON](https://github.com/bochaoyin/genai-final-project/blob/hanwenyang092/final-experiments/results/final_bm25/summary.json) — published versus reproduced values for k=1..10, by-domain results and logged CPU scoring time.
- [Position bias CSV](https://github.com/bochaoyin/genai-final-project/blob/hanwenyang092/final-experiments/results/final_task1_analysis_swap/position_bias.csv) — full 12 rows plus aggregate consistency.

### Additional run outputs documented by README

- `results/final_task1_base/` — frozen P0/P1/P2 final matched-complexity evaluation.
- `results/final_task1_analysis/` — paired bootstrap analysis.
- `results/final_task1_ft1/` — fresh FT-1 final P1 evaluation.
- `results/final_task1_analysis_complete/` — paired base versus fresh FT-1 analysis.
- `results/final_base_binary_500/summary.json` — 87.4% frozen scoring on historical diagnostic pairs.
- Historical: `results/p0_query10_500`, `results/p1_query10_500`, `results/p2_query10_500`, adapter eval outputs and diagnostic scoring.

The exact contents of every directory listed in the README were **not independently audited** for this consolidated document. Where primary CSV/JSON values were publicly accessible they were cross-checked; elsewhere the reported README/log summaries were used. Do not fill missing run metrics with assumptions.

### Reproduction pointers

The branch README provides commands to pin/download upstream Task 1 data, FollowIR data and Qwen weights, prepare protected source groups, reproduce BM25, run `eval_complexity.py`, train fresh `train_ft1_lora.py`, and execute the dedicated `benchmark_complexity_latency.py`. Important procedure: **do not reuse the original FT-1 adapter for the protected final evaluation**; reserve source groups before training and audit overlap.

---

**Short final conclusion:** The final 2,000-pair analysis overturns the simplistic midpoint narrative that checklist prompting always hurts: P2 is most useful for hard multi-constraint queries, but carries a substantial token and latency cost. A fresh source-protected MultiConIR adapter improves P1 by 8.90 pp, while a frozen-model binary-scoring control shows that most of the earlier 89.6% binary-scoring result cannot be attributed to binary SFT alone. The original diagnostic and dedicated latency studies remain complementary, not interchangeable.
