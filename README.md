# Constraint-Aware Prompting for Multi-Condition Information Retrieval

**Generative AI Final Project** | **Model:** Qwen2.5-7B-Instruct | **Evaluation:** MultiConIR Task 1 (10-condition queries)

This project studies how **prompt design**, **supervised fine-tuning (SFT) with LoRA**, and **relevance-scoring formulations** affect an instruction-tuned language model's ability to choose a relevant document when a query contains many simultaneous constraints. We compare three prompting strategies (P0/P1/P2), two pairwise LoRA training corpora (MultiConIR and FollowIR), and a FollowIR-based binary relevance variation.

> **Scope:** This is a **pairwise reranking/classification study**, not an end-to-end retrieval system. The two candidate documents are supplied to the model; the study measures whether it selects the positive over a designated hard negative. Results are from a fixed **500-pair diagnostic subset**, not the complete official benchmark.

## Highlights

- **Best observed A/B selection:** **97.2%** win rate (486/500) with **MultiConIR Pairwise LoRA + P1**.
- **Best FollowIR-based approach:** **89.6%** (448/500) with **Binary LoRA + independent relevance scoring**; 11 exact ties were scored as incorrect.
- **Prompt-only baseline:** P1 improves the frozen Qwen model from **68.2% (P0)** to **72.0%**, while P2 reaches **70.0%** at substantially greater generation cost.
- **Training/inference alignment matters:** FollowIR Binary LoRA achieves **89.6%** with relevance scoring but only **69.8%** using the P1 A/B-generation prompt.

## 1. Task and data

We evaluate **MultiConIR Task 1 — Complexity Robustness** on five domains:

| Domain | Test pairs |
|---|---:|
| Books | 100 |
| Movies | 100 |
| People | 100 |
| Medical Case | 100 |
| Legal Document | 100 |
| **Total** | **500** |

Each evaluation example contains:

- `Query10`: the query with ten conditions;
- `Positive`: a document designated as relevant;
- `HN1`: the designated hard negative, used for the experiments reported here.

We use **the first 100 source rows per domain** in `data/p0_pairs.jsonl`. Candidate positions A/B are randomized reproducibly with **seed 42** and held constant across P0/P1/P2 and adapter evaluations. The gold label is hidden from the model.

For A/B generation, **strict pairwise Win Rate** is

\[
\mathrm{WinRate}=\frac{\#\text{correct A/B selections}}{500}.
\]

Malformed, ambiguous, or missing final answers count as incorrect. The binary-score evaluator likewise counts ties as incorrect.

## 2. Prompting strategies (no fine-tuning)

All three strategies receive the same query and candidate pair; only the instructions differ:

| Strategy | Main idea | Required response |
|---|---|---|
| **P0 — Minimal** | Select the better-matching document with minimal guidance | `Final Answer: A/B` |
| **P1 — Explicit Constraints** | Emphasize **every** constraint; do not rely on overall topical similarity | `Final Answer: A/B` |
| **P2 — Verification** | Enumerate constraints, mark each document `Satisfied` / `Violated` / `Unknown`, then choose | Checklist + `Final Answer: A/B` |

P0/P1 use a **24-token** output limit; P2 uses **512 tokens**. Generation is deterministic (`temperature=0`). The original prompt implementations are in `scripts/p0_multiconir.py`, `scripts/p1_multiconir.py`, and `scripts/p2_multiconir.py`.

### Prompt-only baseline results

| Domain | P0 Minimal | P1 Explicit | P2 Verification |
|---|---:|---:|---:|
| Books | 56% | 62% | 56% |
| Movies | 79% | 83% | 82% |
| People | 63% | 66% | 69% |
| Medical Case | 70% | 74% | 79% |
| Legal Document | 73% | 75% | 64% |
| **Overall** | **68.2% (341/500)** | **72.0% (360/500)** | **70.0% (350/500)** |

**Interpretation:** Explicit instructions in P1 add **+3.8 percentage points (pp)** over P0 without increasing output-token usage. P2's longer verification text does not improve aggregate accuracy over P1.

## 3. Supervised fine-tuning variations

All fine-tuning runs start from the **same original Qwen2.5-7B-Instruct base model** and train an **independent LoRA adapter** (no sequential FT-1 → FT-2 adaptation).

| Experiment | Training source | Supervision | Train examples | Validation examples | Epochs | Adapter |
|---|---|---|---:|---:|---:|---|
| **FT-1: MultiConIR Pairwise** | MultiConIR Task 1 | Query + A/B documents → `Final Answer: A/B` | 3,252 | 181 | 1 | `checkpoints/ft1_multiconir_lora/` |
| **FT-2: FollowIR Pairwise** | FollowIR train | Same-query, same-instruction relevant/irrelevant document pairs → A/B | 886 | 49 | 1 | `checkpoints/ft2_followir_lora/` |
| **V1: FollowIR Binary** | FollowIR train | Query + instruction + **one** document → `Yes/No` | 1,598 | 178 | 1 | `checkpoints/ft2_binary_lora/` |

For FT-1, the 3,252 training examples arise from **1,626 source pairs augmented in both A/B orders**. The FT-2 Pairwise preprocessing found **492 query/instruction groups with both labels**; 443 pairs were assigned to training and expanded to 886 A/B-augmented examples. Groups without both labels were not force-paired. V1 instead uses the source's single-document binary labels, including samples unavailable for pairwise construction.

### Shared LoRA configuration

| Parameter | Value |
|---|---|
| Base | `Qwen2.5-7B-Instruct` |
| LoRA rank / alpha | `16 / 32` |
| Trainable parameters | 40,370,176 (**0.5273%** of 7,655,986,688 total) |
| Learning rate | `1e-4` |
| Micro-batch / gradient accumulation | `1 / 16` (effective batch **16**) |
| Precision | BF16 |
| Epochs / seed | `1 / 42` |
| Completion supervision | Assistant answer tokens only; user prompt masked from CE loss |
| Truncation | No silent truncation; length check before training |

### Training outcomes

| Experiment | Optimizer steps | Last logged training loss | Validation loss | Training time |
|---|---:|---:|---:|---:|
| FT-1 MultiConIR Pairwise | 204 | 0.000535 | 0.010172 | 1,137.44 s |
| FT-2 FollowIR Pairwise | 56 | ~9.93 × 10⁻⁸ | 0.010373 | 192.01 s |
| V1 FollowIR Binary | 100 | 0.000392 | 0.013905 | 336.53 s |

**Important:** These are completion-token losses, not retrieval accuracy. A near-zero answer-token loss does **not** guarantee generalization or better ranking.

## 4. Main results: all versions

### A/B generation comparison

Every cell below uses the same **500 MultiConIR pairs** and the original P0/P1/P2 prompt templates.

| Model / fine-tuning | P0 Minimal | P1 Explicit | P2 Verification |
|---|---:|---:|---:|
| **Base Qwen** (no SFT) | 68.2% | 72.0% | 70.0% |
| **FT-1 MultiConIR Pairwise LoRA** | **96.8%** | **97.2%** | **86.8%** |
| **FT-2 FollowIR Pairwise LoRA** | 71.6% | 75.2% | 67.8% |
| **V1 FollowIR Binary LoRA** (A/B prompts) | 66.6% | 69.8% | 62.6% |

#### Improvements over unadapted Qwen (percentage points)

| Model | Δ P0 | Δ P1 | Δ P2 |
|---|---:|---:|---:|
| FT-1 MultiConIR Pairwise | **+28.6** | **+25.2** | **+16.8** |
| FT-2 FollowIR Pairwise | +3.4 | +3.2 | −2.2 |
| V1 FollowIR Binary (A/B generation) | −1.6 | −2.2 | −7.4 |

### Different inference formulation: binary relevance scoring

V1's native inference procedure scores each document **independently** using the **first-token Yes-vs-No log-odds**, then selects the document with the higher relevance score. Thus, 500 A/B pairs require **1,000 single-document judgments**. Equal scores are ties and count as incorrect.

| Method | Correct | Strict Win Rate | Ties |
|---|---:|---:|---:|
| **V1 FollowIR Binary LoRA + relevance scoring** | **448/500** | **89.6%** | **11** |

This is the **strongest observed FollowIR-based result**, but is **not a one-variable comparison** against FT-2 + P1 (75.2%): both the supervision target and inference/scoring formulation differ. No base-model binary-scoring control has been reported yet.

### Per-domain results for all versions

All entries are Win Rate (%); each domain has 100 pairs.

| Model / Method | Books | Movies | People | Medical | Legal | Overall |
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
| **V1 + binary scoring** | **89** | **90** | **89** | **92** | **88** | **89.6** |

### Output cost and run time

These are **logged inference-loop durations**, excluding model-loading overhead; they should not be interpreted as standardized end-to-end latency measurements.

| Model | Method | Correct / 500 | Invalid | Output tokens | Evaluation time |
|---|---|---:|---:|---:|---:|
| Base Qwen | P0 | 341 | 0 | 2,500 | 23.53 s |
| Base Qwen | P1 | 360 | 0 | 2,500 | 23.90 s |
| Base Qwen | P2 | 350 | 13 | 113,968 | 132.45 s |
| FT-1 | P0 | 484 | 0 | 2,500 | 27.41 s |
| FT-1 | P1 | 486 | 0 | 2,500 | 27.47 s |
| FT-1 | P2 | 434 | 11 | 116,443 | 166.02 s |
| FT-2 | P0 | 358 | 0 | 2,500 | 27.42 s |
| FT-2 | P1 | 376 | 0 | 2,500 | 27.46 s |
| FT-2 | P2 | 339 | 14 | 112,387 | 153.35 s |
| V1 | P0 | 333 | 0 | 2,500 | 27.74 s |
| V1 | P1 | 349 | 0 | 2,500 | 27.66 s |
| V1 | P2 | 313 | 4 | 111,769 | 151.37 s |
| V1 | Binary relevance scoring | 448 | 11 ties* | N/A (logit scoring) | 68.05 s |

\* Ties are **not** malformed generation outputs; they are counted as incorrect by the binary ranker. P2 generally produces tens of times more output tokens than P0/P1, without achieving the highest win rate.

## 5. Key findings

1. **Prompt design helps without retraining.** P1 is the best unadapted-model prompt (**72.0%**), **+3.8 pp** over P0. P2's explicit checklist is more expensive but less accurate in aggregate.
2. **In-domain pairwise SFT scores highest on this diagnostic set.** FT-1 + P1 reaches **97.2%**, compared with **72.0%** for base + P1. Because of possible data overlap and the reused evaluation subset, this does **not** yet establish 97.2% performance on independently unseen queries/documents.
3. **FollowIR pairwise SFT transfers only modestly.** FT-2 + P1 reaches **75.2%**, only **+3.2 pp** over base + P1, despite a very low completion-token training loss.
4. **Inference format is critical for binary supervision.** V1 yields **89.6%** under first-token Yes/No scoring, but just **69.8%** with the P1 A/B generation prompt. This supports investigating objective–inference alignment, **not** a causal claim that binary SFT alone is better.
5. **The detailed-verification prompt P2 consistently underperforms P1** for all four model versions and incurs considerably more output tokens; the tested SFT targets did not explicitly train checklist generation.

## 6. Reproducing the experiments

### Dependencies

A CUDA-capable system with sufficient GPU memory is needed for the Qwen2.5-7B-Instruct training/inference runs. The experiments were performed on `supermario1` with an NVIDIA A100 80GB GPU, Python 3.12, PyTorch/CUDA, Transformers, PEFT, and **vLLM 0.11.1** for generation. Reproducing the logs exactly may require pinning the full package environment; this README is not a lockfile.

> Download the base model and datasets separately. **Do not commit model weights or large checkpoints to Git.** The commands below assume that the paths in the project exist.

### Repository layout

```text
scripts/
  p0_multiconir.py              # Original P0 baseline; pair preparation/inspection
  p1_multiconir.py              # Explicit-constraint baseline
  p2_multiconir.py              # Verification baseline
  prepare_ft1.py               # MultiConIR pairwise SFT data preparation
  train_ft1_lora.py            # Pairwise LoRA trainer (FT-1 and FT-2)
  prepare_ft2_followir.py      # FollowIR same-query A/B pair construction
  eval_multiconir_lora.py      # Unified P0/P1/P2 LoRA evaluation
  prepare_ft2_binary.py        # FollowIR Yes/No data preparation
  train_ft2_binary_lora.py     # Binary LoRA trainer
  eval_ft2_binary.py           # Yes/No log-odds document scoring

data/                           # Local datasets/derived splits; often gitignored
models/                         # Local Qwen model weights; gitignored
checkpoints/                    # LoRA adapters; gitignored
results/                        # Prediction logs and evaluation summaries
MultiConIR/                      # Upstream dataset repository / data
```

Some script names and output folders above refer to the experiment paths and may need to be copied into this repository if not already present. The supplied logs are the source of the documented numbers.

### Build the 500-pair diagnostic evaluation set

Prepare `data/p0_pairs.jsonl` from MultiConIR Task 1 with explicit source fields `Query10`, `Positive`, and `HN1`. See `scripts/p0_multiconir.py --help` for its `--build` command and per-domain `--append` behavior. Use **100 rows per domain** and **seed 42** at evaluation.

### Prompt-only P0/P1/P2

```bash
python scripts/p0_multiconir.py --run \
  --pairs data/p0_pairs.jsonl --model models/Qwen2.5-7B-Instruct \
  --outdir results/p0_query10_500 --per-domain 100 --seed 42 \
  --batch-size 16 --max-model-len 8192 --max-tokens 24 \
  --gpu-memory-utilization 0.75

python scripts/p1_multiconir.py \
  --pairs data/p0_pairs.jsonl --model models/Qwen2.5-7B-Instruct \
  --outdir results/p1_query10_500 --per-domain 100 --seed 42 \
  --batch-size 16 --max-model-len 8192 --max-tokens 24 \
  --gpu-memory-utilization 0.75

python scripts/p2_multiconir.py \
  --pairs data/p0_pairs.jsonl --model models/Qwen2.5-7B-Instruct \
  --outdir results/p2_query10_500 --per-domain 100 --seed 42 \
  --batch-size 16 --max-model-len 8192 --max-tokens 512 \
  --gpu-memory-utilization 0.75
```

### FT-1: MultiConIR Pairwise LoRA

```bash
python scripts/prepare_ft1.py \
  --data-dir MultiConIR/datasets/Task1 --output-dir data/ft1 \
  --heldout-per-domain 100 --val-ratio 0.1 --seed 42

python -u scripts/train_ft1_lora.py \
  --model models/Qwen2.5-7B-Instruct --data-dir data/ft1 \
  --output-dir checkpoints/ft1_multiconir_lora \
  --epochs 1 --lr 1e-4 --batch-size 1 --grad-accum 16 \
  --max-length 4096 --seed 42
```

### FT-2: FollowIR Pairwise LoRA

```bash
mkdir -p data/followir
curl -fL --retry 3 \
  https://huggingface.co/datasets/jhu-clsp/FollowIR-train/resolve/main/train.jsonl \
  -o data/followir/train.jsonl

python scripts/prepare_ft2_followir.py \
  --source data/followir/train.jsonl --output-dir data/ft2_followir \
  --protected-pairs data/p0_pairs.jsonl --val-ratio 0.1 --seed 42

python -u scripts/train_ft1_lora.py \
  --model models/Qwen2.5-7B-Instruct --data-dir data/ft2_followir \
  --output-dir checkpoints/ft2_followir_lora \
  --epochs 1 --lr 1e-4 --batch-size 1 --grad-accum 16 \
  --max-length 4096 --seed 42
```

### V1: FollowIR Binary Relevance LoRA

```bash
python scripts/prepare_ft2_binary.py \
  --source data/followir/train.jsonl --output-dir data/ft2_binary \
  --protected-pairs data/p0_pairs.jsonl --val-ratio 0.1 --seed 42

python -u scripts/train_ft2_binary_lora.py \
  --model models/Qwen2.5-7B-Instruct --data-dir data/ft2_binary \
  --output-dir checkpoints/ft2_binary_lora \
  --epochs 1 --lr 1e-4 --batch-size 1 --grad-accum 16 \
  --max-length 4096 --seed 42
```

### Evaluate any A/B LoRA version with P0/P1/P2

```bash
# Choose an adapter:
ADAPTER=checkpoints/ft1_multiconir_lora
# ADAPTER=checkpoints/ft2_followir_lora
# ADAPTER=checkpoints/ft2_binary_lora

python -u scripts/eval_multiconir_lora.py \
  --model models/Qwen2.5-7B-Instruct \
  --lora "$ADAPTER" --pairs data/p0_pairs.jsonl \
  --prompts p0 p1 p2 --out-root results/your_unique_run_name \
  --batch-size 16 --seed 42 \
  --max-model-len 8192 --gpu-memory-utilization 0.75
```

**Use a unique `--out-root` for each adapter** so later runs do not overwrite existing predictions and summaries.

### Evaluate V1 using independent binary relevance scores

```bash
python -u scripts/eval_ft2_binary.py \
  --model models/Qwen2.5-7B-Instruct \
  --lora checkpoints/ft2_binary_lora \
  --pairs data/p0_pairs.jsonl \
  --outdir results/ft2_binary_score_500 \
  --per-domain 100 --batch-size 2 \
  --max-model-len 8192 --seed 42
```

## 7. Caveats and future work

- **Evaluation subset selection:** The 500 pairs are the first 100 rows of each of five domains, not a random official test split. They were reused across experimental iterations and are best treated as a **diagnostic set**.
- **Data leakage / near-duplicates:** FT-1's very high accuracy calls for an independent audit of source-document overlap across training and evaluation (including both positive and negative documents). V1 preprocessing reported zero exact normalized-text overlap, but semantic/near-duplicate overlap was **not** ruled out.
- **Different training budgets:** FT-1, FT-2, and V1 trained on **3,252 / 886 / 1,598 examples** respectively, so dataset/objective effects are not isolated.
- **Different evaluation APIs:** V1 binary scoring uses first-token Yes/No log-odds; A/B generation compares generated final answers. To isolate scoring effects, add a base-model scoring baseline and matched-format controls. First-token log-odds are **not calibrated relevance probabilities**.
- **Prompt length and failure cases:** Investigate P2 invalid generations, binary-scoring ties, A/B position bias, and performance as query condition count varies.
- **Stronger evaluation:** Run multi-seed, matched-data-size studies; use untouched test queries/documents; report paired statistical uncertainty and document-overlap audits.

## 8. References and attribution

- **MultiConIR:** Official benchmark/data repository included under `MultiConIR/` in the working project; see its own README and citation requirements.
- **FollowIR:** [jhu-clsp/FollowIR-train](https://huggingface.co/datasets/jhu-clsp/FollowIR-train).
- **Qwen:** [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct).

All results reported here come from the project's **November 14, 2026 experiment logs**. Do not present these diagnostic subset results as full official MultiConIR benchmark scores.
