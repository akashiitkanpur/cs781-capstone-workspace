> **Submitted code for Phase 7: run `R2_mha_lorma_v1`**, the best Codabench test score of this phase (Micro-F1@7 0.3036).
> Notebook: `R2_mha_lorma_v1.ipynb`. Saved config and metrics: `runs/R2_mha_lorma_v1/`. No weights or checkpoints are included.
> The model code it loads at run time is in `code/phase1/src/` (Phase-1 checkpoints, not included).
> Code and runs for **all** submissions: https://github.com/akashiitkanpur/cs781-capstone

# Phase 7 — Prior Case Retrieval (PCR)

**Task.** Given a query case and its split's candidate pool, return the **7 most relevant prior cases**, best first. `prediction.json` = `{query_id: [7 candidate ids]}`.
**Codabench metrics.** Micro-F1@7 (primary), Micro-Precision@7, Micro-Recall@7.

## Contents
- `notebooks/<run>.ipynb` — one per run. The code is identical; only `RUN_ID` in cell 3 differs.
  - R2, R3 and R4 keep their original Colab outputs.
  - R1 is a re-created copy with outputs cleared; its logs are in `runs/`.
- `runs/<run>/`:
  - `config.json`, `history.json`;
  - `zero_shot.json` (Phase-1 encoder before training);
  - `dev_report.json` (all ranking modes), `dev_analysis.png`, `training_curve.png`, `results_row.json`.
  - `runs/ENS_*` are ensembles that were **not** submitted. `R1_…_quick` is a pipeline check.
- `audit.json`, `bm25_baseline.json`, `data_overview.png` — data audit and BM25 baseline.

## Data
| Split | Queries | Candidate pool | Gold per query (mean / median / max) | Median words (query / candidate) | Best possible F1@7 |
|---|---|---|---|---|---|
| train | 827 | 4,320 | 6.4 / 4 / 52 | 4,508 / 3,633 | 0.639 |
| dev | 118 | 1,023 | 8.2 / 5 / 92 | 4,620 / 4,036 | 0.618 |
| test | 237 | 1,727 | — | 4,653 / 3,947 | — |

The BM25 baseline scores F1@7 = 0.171 on dev (MRR 0.499, R@100 0.450).

## Method (bi-encoder)
1. **Encoding.** Case text (first 32k characters) → Phase-1 tokens → up to 8 chunks of 512 tokens spread over the case (3 during training).
2. **Chunk vectors.** Each chunk goes through the Phase-1 encoder (bidirectional, padding-masked), is mean-pooled, and is projected 576 → 256 and L2-normalised.
3. **Case vector.** The mean of the chunk vectors, giving one unit vector per case.
4. **Training.** InfoNCE contrastive loss (τ = 0.05). The gold prior case must beat **3 BM25 hard negatives** (from the top-30 BM25 list) plus all **in-batch negatives**. Batch is 4 queries, 2,400 pairs per epoch.
   - R4 mines its negatives with the R1 teacher.
   - R4's KD loss is `α·InfoNCE + (1−α)·T²·KL(teacher scores ‖ student scores) + β·(1 − cos(student vec, teacher vec))`, with T = 2, α = 0.5, β = 1.
5. **Ranking modes compared on dev.**
   - `doc`: case-vector cosine.
   - `maxsim`: chunk-level late interaction.
   - Either of the above fused with BM25 (score fusion α = 0.9).

   The best dev mode is submitted. A dense-only file is also written, and several of those were submitted as well.
6. **Adaptation techniques.**
   - **Full** fine-tuning.
   - **LoRMA+** (rank 16, α 32, attention + FFN).
   - **Partial**: top 4 blocks.
   - **KD**: a 5-of-10-layer prefix-LM student taught by R1.

## Runs

| Run | Phase-1 backbone | Technique | Trainable | Dev F1@7: chosen mode (dense) | Codabench F1@7: fused / dense-only |
|---|---|---|---|---|---|
| R1 | prefix-LM (GQA) | full FT (KD teacher) | 54.42M (100%) | 0.319 maxsim+BM25 (0.298) | 0.2982 / 0.2569 |
| **R2** | **MHA decoder** | **LoRMA+** | 2.05M (3.4%) | 0.319 maxsim+BM25 (0.275) | **0.3036** ✔ / 0.2747 (first upload returned no score; re-uploaded) |
| R3 | MLA decoder | partial (top 4) | 15.05M (26.7%) | 0.296 maxsim+BM25 (0.262) | 0.2746 / 0.2215 |
| R4 | prefix-LM, 5 of 10 layers | KD from R1 | 36.72M (100%) | 0.324 doc+BM25 (0.305) | 0.2917 / 0.2616 |

## How to reproduce
Set `RUN_ID` (R1–R4) in cell 3 and choose **Run all** on a T4. Train R1 before R4. Outputs go to `MyDrive/cs781_phase7/`.
