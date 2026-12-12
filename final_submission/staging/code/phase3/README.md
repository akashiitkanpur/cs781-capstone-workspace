> **Submitted code for Phase 3: run `E2_mha_lorma_v1`**, the best Codabench test score of this phase (Macro-F1 0.4460).
> Notebook: `E2_mha_lorma_v1.ipynb`. Saved config and metrics: `runs/E2_mha_lorma_v1/`. No weights or checkpoints are included.
> The model code it loads at run time is in `code/phase1/src/` (Phase-1 checkpoints, not included).
> Code and runs for **all** submissions: https://github.com/akashiitkanpur/cs781-capstone

# Phase 3 — Rhetorical Role Prediction (RR)

**Task.** Label every sentence of a judgment with one of 13 rhetorical roles. The data covers two domains: Corporate Law (CL) and IT.
**Codabench metrics.** Macro-F1 (primary), Macro-Precision, Macro-Recall.

## Contents
- `notebooks/<run>.ipynb` — the original Colab notebook of each of the 5 submissions, outputs included. The code is identical across runs; only `RUN_ID` in cell 2 differs.
- `runs/<run>/` — `config.json`, `dev_predictions.json`, `confusion_dev.png`.
- `results.csv` — dev metrics (overall, CL, IT), parameter counts, time, memory.

## Method
1. **Sentence-in-context input.** Each sentence is encoded with a slice of its neighbours: `<s> [end of sentence i-1] </s> [sentence i] </s> [start of sentence i+1] </s>`. The current sentence gets up to 128 tokens and each neighbour 48. Only the tokens of sentence *i* are mean-pooled.
2. **Backbone.**
   - The Phase-1 model's attention is re-implemented with a padding mask and made bidirectional. It reuses the original weight modules, so adapters plug in unchanged.
   - For the enc–dec model, only the 6-layer encoder is used.
3. **Head.** Mean-pooled sentence vector + relative position feature → dropout 0.1 → linear (13).
4. **Loss.** Cross-entropy with class weights ∝ 1/√count (mean 1).
5. **Adaptation techniques.** All PEFT variants start equal to Phase 1 (`B = 0`, `l = 1`).
   - **Full** fine-tuning.
   - **LoRA**.
   - **LoRMA+**.
   - **IA³**: learned scaling of keys, values and the FFN up-projection.
   - **KD**: a 5-of-10-layer prefix-LM student trained against cached F1 teacher logits, with `α·CE + (1−α)·T²·KL`, T = 2, α = 0.5.
6. **Training.**
   - CL and IT are trained jointly.
   - AdamW: backbone LR 5e-5, adapters 5e-4, head 1e-3. Weight decay 0.01, 6% warm-up, clipping at 1.0. LoRA/LoRMA+ use rank 8 and α = 16.
   - Up to 10 epochs, early stopping on dev Macro-F1 (patience 3). A checkpoint is saved every epoch.

## Runs

| Run | Phase-1 backbone | Technique | Trainable | Dev Macro-F1 (CL / IT) | Codabench Macro-F1 |
|---|---|---|---|---|---|
| F1 | MHA decoder | full FT (KD teacher) | 58.71M (100%) | 0.368 (0.284 / 0.403) | 0.4080 |
| E1 | MLA decoder | LoRA | 0.33M (0.59%) | 0.426 (0.298 / 0.455) | 0.3767 |
| **E2** | **MHA decoder** | **LoRMA+** | 0.38M (0.65%) | **0.436** (0.348 / 0.499) | **0.4460** ✔ |
| E3 | enc–dec encoder | IA³ | 0.03M (0.07%) | 0.291 (0.234 / 0.319) | 0.3403 |
| E4 | prefix-LM, 5 of 10 layers | KD from F1 | 36.59M (100%) | 0.417 (0.316 / 0.454) | 0.4129 |

## How to reproduce
Open the run's notebook in Colab (T4) and choose **Run all**. Train F1 before E4. Outputs go to `MyDrive/cs781_phase3/`.
