> **Submitted code for Phase 4: run `F1_mha_full_v1`**, the best Codabench test score of this phase (Macro-F1 0.7431).
> Notebook: `F1_mha_full_v1.ipynb`. Saved config and metrics: `runs/F1_mha_full_v1/`. No weights or checkpoints are included.
> The model code it loads at run time is in `code/phase1/src/` (Phase-1 checkpoints, not included).
> Code and runs for **all** submissions: https://github.com/akashiitkanpur/cs781-capstone

# Phase 4 — Court Judgment Prediction (CJPE)

**Task.** Read a whole case and predict the outcome as 0 or 1. Explanations are not scored.
**Codabench metrics.** Macro-F1 (primary), Precision, Recall.

## Contents
- `notebooks/<run>.ipynb` — one per submission.
  - E1–E4 are the original Colab notebooks with outputs.
  - **F1** (the best submission) is the same code with `RUN_ID = "F1"`. Its Colab output was overwritten by the next run, so outputs are cleared; its metrics are in `runs/F1_mha_full_v1/` and `results.csv`.
- `runs/<run>/` — `config.json`, `threshold.json` (decision threshold tuned on dev), `dev_predictions.json`, `confusion_dev.png`.
- `results.csv` — one row per run.

## Method (hierarchical long-document classifier)
1. **Trimming and tokenizing.**
   - Very long cases are trimmed *before* tokenizing to the first 10k + last 50k characters, because the outcome reasoning sits at the end.
   - After tokenizing, the first 2,048 and last 6,144 tokens are kept.
2. **Chunk representation.** The **last 4 × 510 tokens** of a case become 4 windows, each `<s> … </s>`.
3. **Window encoder.** A Phase-1 model with bidirectional, padding-masked attention, mean-pooled into a window vector. The enc–dec model uses its encoder only.
4. **Case vector.** Learned **attention pooling** over the window vectors, with score `wᵀ tanh(W·h)`, followed by a linear head with 2 logits. The pooling weights are saved for analysis.
5. **Loss and threshold.** Class-weighted cross-entropy with weights ∝ 1/√count. The decision threshold on P(1) is tuned on dev.
6. **Adaptation techniques.**
   - **Full** fine-tuning.
   - **Adapters**: Houlsby bottleneck of 64 after attention and after the FFN.
   - **LoRMA+**: rank 8, α = 16, on attention.
   - **Partial**: only the top 2 blocks + final norm train.
   - **KD**: a 5-layer prefix-LM student trained against the F1 teacher (T = 2, α = 0.5).
7. **Optimisation.**
   - AdamW: backbone LR 3e-5, adapters 5e-4, head 1e-3. Weight decay 0.01, 6% warm-up, clipping at 1.0.
   - Up to 3–4 epochs with early stopping on dev Macro-F1 (patience 2).
   - Checkpoints every 300 batches, plus mid-epoch resume.

## Runs

| Run | Phase-1 backbone | Technique | Trainable | Dev Macro-F1 (tuned thr.) | Codabench Macro-F1 |
|---|---|---|---|---|---|
| **F1** | **MHA decoder** | **full FT** (KD teacher) | 59.03M (100%) | **0.733** (0.740 @ 0.38) | **0.7431** ✔ |
| E1 | MLA decoder | Houlsby adapters | 1.82M (3.1%) | 0.674 (0.680 @ 0.51) | 0.6838 |
| E2 | MHA decoder | LoRMA+ | 0.70M (1.2%) | 0.714 (0.726 @ 0.32) | 0.7227 |
| E3 | enc–dec encoder | partial (top 2 layers) | 8.30M (19.3%) | 0.357 (0.567 @ 0.36) | 0.5674 |
| E4 | prefix-LM, 5 layers | KD from F1 | 36.91M (100%) | 0.682 (0.699 @ 0.40) | 0.7112 |

## How to reproduce
Set `RUN_ID` in cell 2 and choose **Run all** on a T4. F1 must be trained before E4. Outputs go to `MyDrive/cs781_phase4/`.
