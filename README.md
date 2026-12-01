# Constraint-Aware Prompting for Multi-Condition Information Retrieval

**Generative AI Final Project** | **Model:** Qwen2.5-7B-Instruct | **Evaluation:** MultiConIR Task 1 (10-condition queries)

This project studies how **prompt design**, **supervised fine-tuning (SFT) with LoRA**, and **relevance-scoring formulations** affect an instruction-tuned language model's ability to choose a relevant document when a query contains many simultaneous constraints. We compare three prompting strategies (P0/P1/P2), two pairwise LoRA training corpora (MultiConIR and FollowIR), and a FollowIR-based binary relevance variation.

The model selects the positive from two supplied candidates. Sections 1–5 describe the 500-pair midpoint diagnostic results. The final experiment uses 2,000 pairs from 500 new source groups with the released Task 1 pairing.

## Final frozen-model results

| Conditions | P0 | P1 | P2 | Pairs per prompt |
|---:|---:|---:|---:|---:|
| 1 | 84.6% | 84.4% | 75.6% | 500 |
| 4 | 77.6% | 79.6% | 79.6% | 500 |
| 7 | 71.2% | 75.0% | 78.4% | 500 |
| 10 | 61.0% | 62.8% | 71.4% | 500 |
| **Overall** | **73.60%** | **75.45%** | **76.25%** | **2,000** |

Across all matched pairs, P1 gained 1.85 percentage points over P0 (95% paired bootstrap interval 0.65 to 3.05). P2 gained 8.60 points over P1 at k=10 (4.80 to 12.40) and lost 8.80 points at k=1 (−12.20 to −5.40). P2 used 308,405 output tokens versus 10,019 for P1. The evaluation loops took 768.41 and 298.89 seconds, respectively. See `results/final_task1_base` for per-domain summaries and per-pair predictions and `results/final_task1_analysis` for paired intervals.

The CPU BM25 replication covers all 23,070 official Task 1 comparisons. It matches the published Table 2 to two decimals at nine levels. At k=7 we obtained 38.12% versus the published 38.08%. See `results/final_bm25/summary.json` for all ten comparisons.

Reversing candidate order on 200 selected pairs per prompt produced the same document choice on 50.5% of jointly valid pairs for P0, 51.0% for P1, and 58.8% for P2. See `results/final_task1_analysis_swap/position_bias.csv`. On the separate midpoint diagnostic pairs, frozen Qwen reached 87.4% with the same independent Yes/No scoring rule as the binary adapter's 89.6%. See `results/final_base_binary_500/summary.json`.

The fresh MultiConIR FT-1 adapter trained for one epoch on 2,352 examples with 131 validation examples and 147 optimizer steps. Training and validation took 2,192.47 seconds on the RTX 5090 Laptop GPU. With P1 on the same 2,000 final pairs, it reached **84.35%** (1,687/2,000), a gain of **8.90 percentage points** over frozen P1 (95% paired bootstrap interval 7.05 to 10.85). Win rates at k=1, 4, 7, and 10 were 97.6%, 88.6%, 81.6%, and 69.6%. The run is in `results/final_task1_ft1`. The combined paired analysis is in `results/final_task1_analysis_complete`.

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

This is the strongest observed FollowIR-based result. The comparison with FT-2 + P1 (75.2%) changes both the supervision target and the inference formulation. The final frozen-model control applies the same binary scoring rule and reaches 87.4% on these 500 pairs.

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

### Final experiment protocol

The original experiments below used `Query10/Positive/HN1` from the first 100 rows per domain. The released Task 1 scorer uses `Query{k}/Positive/HN{k}`. The final evaluation follows the released pairing, freezes the original P0/P1/P2 prompts, and uses 100 different source groups per domain across k = 1, 4, 7, and 10. Use the same candidate order for all three prompts and across levels within a source group. An order-swap run reverses every pair while keeping the prompts fixed. The original FT-1 training pool includes rows now reserved for final evaluation, so the final FT-1 checkpoint requires a new fit.

1. On Windows with an RTX 5090, create a Python 3.12 environment, install the CUDA 12.8 wheel, and verify a GPU computation. A separate system CUDA Toolkit is unnecessary for this PyTorch wheel.

   ```powershell
   python -m uv --cache-dir .cache/uv venv --python 3.12 .venv
   python -m uv --cache-dir .cache/uv pip install --python .venv/Scripts/python.exe torch==2.8.0 --index https://download.pytorch.org/whl/cu128
   python -m uv --cache-dir .cache/uv pip install --python .venv/Scripts/python.exe -r requirements-final.txt
   .venv/Scripts/python.exe -c "import torch; x=torch.ones((128,128),device='cuda',dtype=torch.bfloat16); print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(), (x@x)[0,0].item())"
   ```

2. Download the original data and the pinned weights. From the repo root, run the following in the activated project environment. The model download is about 15.2 GB.

   ```bash
   git clone https://github.com/EIT-NLP/MultiConIR.git MultiConIR
   git -C MultiConIR checkout 9884fb3e1e5c06c9e026aa0042a679412dad1425
   hf download jhu-clsp/FollowIR-train train.jsonl --repo-type dataset --revision 5451923 --local-dir data/followir
   hf download Qwen/Qwen2.5-7B-Instruct --revision a09a35458c702b33eeacc393d103063234e8bc28 --local-dir models/Qwen2.5-7B-Instruct
   ```

3. Run CPU replication and prepare the final data and FT-1 training split. The BM25 wrapper calls the released scorer with the original CSVs and compares the domain-average strict win rate with the published Table 2. The final data manifest includes source-file hashes and group IDs. The training split excludes the final groups, screens for exact document overlap with the diagnostic and final examples, and screens for exact train/validation document overlap.

   ```bash
   python scripts/replicate_bm25.py --outdir results/final_bm25
   python scripts/prepare_complexity.py --split diagnostic --per-domain 5 --outdir data/smoke_task1
   python scripts/prepare_complexity.py --split heldout --outdir data/final_task1
   python scripts/prepare_ft1.py --protected-groups data/final_task1/groups.jsonl --output-dir data/ft1_task1
   python scripts/audit_ft1_overlap.py --out results/final_task1_overlap.json
   ```

4. Run the prompt comparison. From Ubuntu WSL2, check `/usr/lib/wsl/lib/nvidia-smi`. Create a separate environment with `uv venv --python 3.12 ~/.venvs/genai-final`, activate it, and install `vllm==0.11.1` with `uv pip install --torch-backend cu128 vllm==0.11.1 transformers==4.57.6 accelerate==1.11.0 peft==0.18.0`. The tested WSL2 setup also used `build-essential` and `python3-dev` for GPU-kernel compilation. Copy the completed model to the Linux filesystem for faster loading and point `--model` to that copy. On native Windows, the Transformers backend uses the same local model, tokenizer, and prompt templates. Throughput and predictions can vary by backend, so use the same backend for every cell of a comparison. Run the smoke set first with batch size 16 and a GPU memory fraction of 0.85. Adjust batch size downward if available GPU memory is lower.

   ```bash
   python -u scripts/eval_complexity.py --backend vllm --batch-size 64 --gpu-memory-utilization 0.85 \
     --pairs data/final_task1/pairs.jsonl --outdir results/final_task1_base
   python -u scripts/eval_complexity.py --backend vllm --batch-size 64 --gpu-memory-utilization 0.85 \
     --pairs data/final_task1/pairs.jsonl --outdir results/final_task1_base_swap --groups-per-domain 10 --swap
   python scripts/analyze_complexity.py --run results/final_task1_base \
     --swap-run results/final_task1_base_swap --outdir results/final_task1_analysis
   ```

   To continue an interrupted evaluation, use the same arguments and output directory with `--resume`. The runner validates the saved configuration and skips completed pairs. The analysis computes 95% paired bootstrap intervals by resampling source groups within each domain.

   For the k=1, 3, and 5 latency benchmark, generate the indexed pairs and run the timing script in the same vLLM environment.

   ```bash
   python scripts/prepare_complexity.py --split heldout --levels 1 3 5 --outdir data/latency_task1_135
   python scripts/benchmark_complexity_latency.py --pairs data/latency_task1_135/pairs.jsonl \
     --outdir results/final_task1_latency_135
   ```

   `latency.csv` reports mean per-request completion latency, mean time to first token, and the total wall time for each 500-request run. The timing uses batches of up to 64, with prefix caching disabled. Model initialization, prompt tokenization, and warm-up are excluded.

5. Train FT-1 from the original Qwen base and evaluate the new checkpoint. The `train_ft1_lora.py` script trains only the answer tokens with LoRA. Start with this adapter before repeating the existing FollowIR recipes. For FollowIR final runs, pass `--also-protect-pairs data/final_task1/pairs.jsonl` to both FollowIR preprocessing commands. The default `--protected-pairs data/p0_pairs.jsonl` continues to protect the diagnostic pairs.

   ```bash
   python -u scripts/train_ft1_lora.py --data-dir data/ft1_task1 \
     --output-dir checkpoints/ft1_task1 --epochs 1 --batch-size 1 --grad-accum 16 --max-length 4096
   python -u scripts/eval_complexity.py --backend vllm --batch-size 64 --gpu-memory-utilization 0.85 \
     --pairs data/final_task1/pairs.jsonl --lora checkpoints/ft1_task1 \
     --prompts p1 --outdir results/final_task1_ft1
   python scripts/analyze_complexity.py --run results/final_task1_base \
     --swap-run results/final_task1_base_swap --adapter-run results/final_task1_ft1 \
     --outdir results/final_task1_analysis_complete
   ```

   For the same-format binary control on the original diagnostic pairs, run `scripts/eval_ft2_binary.py` once with `--base` and once with `--lora checkpoints/ft2_binary_lora`. Give each run a unique `--outdir` and keep all other evaluation arguments fixed.

6. Use the exact pairs, win rates, intervals, invalid counts, and timing in the poster and executive summary. The course poster uses the provided 3×3 layout with a three-panel header and a legible Human Work and AI Use disclosure. The final 5–6 page summary uses the course LaTeX template and includes a code overview with line references, related work, actual compute, and a research log. Submit a code-only archive separately, excluding datasets, checkpoints, and model weights.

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
