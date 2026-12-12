> **Submitted code for Phase 2: run `S4_mha_lorma_v1`**, the best Codabench test score of this phase (Strict Macro-F1 0.4997).
> Notebook: `S4_mha_lorma_v1.ipynb`. Saved config and metrics: `runs/S4_mha_lorma_v1/`. No weights or checkpoints are included.
> The model code it loads at run time is in `code/phase1/src/` (Phase-1 checkpoints, not included).
> Code and runs for **all** submissions: https://github.com/akashiitkanpur/cs781-capstone

# Phase 2 — Legal Named Entity Recognition (L-NER)

**Task.** Find every entity in a full judgment as exact character spans `[start, end, label]`. There are 12 types: APP, RESP, A.COUNSEL, R.COUNSEL, JUDGE, WIT, AUTH, COURT, STAT, PREC, DATE, CASENO.
**Codabench metrics.** *Strict* Macro-F1 (primary; a span counts only if both offsets and the label are exact), Strict Macro-Precision, Strict Macro-Recall.

## Contents
- `notebooks/<run>.ipynb` — one notebook per submission. Only the `RUN_ID` line in cell 3 differs between runs.
  - `S5` and `S6` keep their original Colab outputs.
  - `S1`–`S4` are re-created copies with outputs cleared; their logs are in `runs/`.
- `runs/<run>/` — `config.json`, `history.json` (per-epoch loss and dev F1), `dev_report.json` (per-label strict P/R/F1), `decode.json` (decoding/post-processing sweep), `run_summary.json`, `training_curves.png`.
- `results.csv` — one row per run.

## Data (from the audit cell)
- **Size.** 70 training documents (fold1 + fold2) and 35 test documents (fold3), averaging ~5.3k words each, with 8,393 gold spans.
- **Offsets.** `text[start:end] == entity_text` holds for 100% of spans.
- **Overlap.** No spans overlap or nest, so flat BIO tagging is lossless (25 tags).
- **Label imbalance.** DATE is 18.8% of spans, STAT 15.0%, PREC 14.1%, COURT/AUTH 12% each; A.COUNSEL, R.COUNSEL and WIT are about 2.2% each.
- **Span length.** PREC spans are long: 6.6 words on average and up to 31.
- **Dev split.** 15% of training *documents* are held out as dev, chosen so every label has at least 5 dev spans.

## Method
1. **Offset-exact tokenization.** The Phase-1 byte-level BPE is re-run with a byte→character map (`encode_with_offsets`), so every token has an exact character span. A round-trip check runs on all documents. Gold spans become BIO tags per token, and predicted tags are mapped back to character offsets.
2. **Backbone.** A Phase-1 checkpoint with its causal mask removed, so attention is **bidirectional**. The prefix-LM and the encoder are already bidirectional.
3. **Windows.** Each document is cut into 512-token windows. At inference the stride is 256 and overlapping logits are averaged. Training windows that contain rare labels are sampled 2× more often.
4. **Head.** Linear 576 → 25. The bias starts at log tag frequencies.
5. **Loss.** Cross-entropy with class weights ∝ 1/√frequency (clipped to 0.2–5, mean 1) and an O-tag weight of 0.5.
6. **Decoding.** BIO-constrained Viterbi over the emissions. Optional post-processing chosen on dev:
   - *harmonize*: one label per surface string within a document;
   - *propagate*: tag other exact whole-word occurrences of predicted names.
7. **Adaptation techniques.**
   - **Full** fine-tuning.
   - **LoRA** (`W0 + s·BA`) on the attention projections.
   - **LoRMA+** (`(I + s·BA)·W0`, multiplicative) on the attention projections, rank 8.
   - **KD**: the 6-layer encoder of the enc–dec model, trained on gold tags plus the S1 teacher's soft emissions with T = 2 and α = 0.5.
8. **Optimisation.**
   - AdamW with separate learning rates: backbone 1e-4, adapters 5e-4, head 1e-3. Weight decay 0.01, 10% warm-up, gradient clipping at 1.0, batch 8.
   - Up to 20 epochs (30 for LoRA/LoRMA+), with early stopping on dev strict macro-F1 (patience 5, or 8 for LoRA/LoRMA+).
   - A checkpoint is saved every epoch and training is resumable.

## Runs

| Run | Phase-1 backbone | Technique | Trainable params | Dev strict F1 | Codabench strict F1 |
|---|---|---|---|---|---|
| S1 | prefix-LM (GQA) | full FT (KD teacher) | 54.29M (100%) | 48.97 | 0.4552 |
| S2 | prefix-LM (GQA) | LoRMA+ | 0.26M (0.48%) | 48.71 | 0.4566 |
| S3 | prefix-LM (GQA) | LoRA + harmonize/propagate | 0.23M (0.42%) | 48.44 | 0.4653 |
| **S4** | **MHA decoder** | **LoRMA+** | 0.38M (0.65%) | **50.07** | **0.4997** ✔ |
| S5 | MLA decoder | LoRMA+ | 0.43M (0.76%) | 44.05 | 0.4333 |
| S6 | enc–dec encoder | KD from S1 | 42.78M (100%) | 34.10 | 0.3325 |

S6 was uploaded twice; the two files were identical, so it is counted once.

## How to reproduce
1. Phase 1 must be finished first; its `model/` folders and `a1_bpe_32768.json` must be in `MyDrive/cs781_phase1/`.
2. Open any notebook and set `RUN_ID` (S1 … S6) in cell 3.
3. Choose **Run all**. S6 needs S1's `checkpoints/best.pt`.

The submission is written to `MyDrive/cs781_phase2/submissions/<run>.zip`.
