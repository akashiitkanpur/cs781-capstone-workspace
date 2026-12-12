> **Submitted code for Phase 5: run `E3_mla_partial_v1`**, the best Codabench test score of this phase (Macro-F1 0.3938).
> Notebook: `E3_mla_partial_v1.ipynb`. Saved config and metrics: `runs/E3_mla_partial_v1/`. No weights or checkpoints are included.
> The model code it loads at run time is in `code/phase1/src/` (Phase-1 checkpoints, not included).
> Code and runs for **all** submissions: https://github.com/akashiitkanpur/cs781-capstone

# Phase 5 — Legal Statute Identification (LSI)

**Task.** Given a legal document, predict the *set* of statute IDs that apply. This is multi-label over 100 statutes.
**Codabench metrics.** Macro-F1 (primary), Micro-F1, Subset accuracy.

## Contents
- `notebooks/<run>.ipynb` — one per submission. The code is identical; only `RUN_ID` in cell 3 differs.
  - E1 and E4 keep their original Colab outputs.
  - E2 and E3 are re-created copies with outputs cleared; their logs are in `runs/`.
- `runs/<run>/` — `config.json`, `history.json`, `thresholds.json` (per-statute thresholds), `dev_report.json`, `dev_per_label.csv`, `training_curve.png`, `results_row.json`.
  - `runs/ENS_*` are ensembles of E1–E4. They were built in cell 13 but **never submitted**.
- `audit.json`, `label_frequency.png` — data audit.
- `results.csv` — one row per run.

## Data
- 42,750 training, 10,181 dev and 13,019 test documents, with 100 statute labels.
- Label frequency in train ranges from 272 to 11,730 (median 679). 30 labels have fewer than 500 examples and are bucketed as "rare".
- Strong co-occurrence: for example, statutes 5 & 34 appear together 3,644 times and 12 & 13 appear together 3,511 times.

## Method
1. **Chunking.** The document (first 24k characters) is tokenized with the Phase-1 BPE and cut into 512-token chunks spread over the text. Training uses 4 chunks per document; inference uses up to 8.
2. **Encoding and pooling.** Each chunk goes through the Phase-1 encoder (bidirectional, padding-masked) and is mean-pooled over tokens. The document vector is the concatenation of the **mean and max over chunks**.
3. **Head.** Dropout 0.1, then a linear layer with **100 independent sigmoids**.
4. **Loss.** BCE with `pos_weight = sqrt(neg/pos)` per label, clipped to [1, 50].
5. **Thresholds.** Tuned **per statute** on dev, with a cross-fitted estimate also reported.
   - E2 additionally forces at least the top-1 label.
   - E4 uses one global threshold, because that won on dev.
6. **Adaptation techniques.**
   - **Full** fine-tuning.
   - **LoRMA+** (rank 8, α 16).
   - **Partial**: only the top 4 of 10 blocks train.
   - **KD**: the enc–dec encoder (6 layers) as student, with E1 as teacher, `α·BCE(gold) + (1−α)·T²·BCE(σ(student/T), σ(teacher/T))`, T = 2, α = 0.5.
7. **Optimisation.**
   - AdamW: backbone LR 5e-5 (E1, E2) or 1e-4 (E3, E4), adapters 5e-4, head 1e-3.
   - 6% warm-up, batch 8 documents.
   - Up to 5 epochs (8 for LoRMA+) with early stopping on dev Macro-F1.
   - Checkpoints every 200 steps, resumable.

## Runs

| Run | Phase-1 backbone | Technique | Trainable | Dev Macro / Micro-F1 | Codabench Macro / Micro / Subset |
|---|---|---|---|---|---|
| E1 | prefix-LM (GQA) | full FT (KD teacher) | 54.39M (100%) | 0.409 / 0.501 | 0.3890 / 0.4881 / 0.0460 |
| E2 | MHA decoder | LoRMA+ | 0.48M (0.82%) | 0.388 / 0.476 | 0.3694 / 0.4621 / 0.0292 |
| **E3** | **MLA decoder** | **partial (top 4 blocks)** | 15.01M (26.7%) | **0.411** / 0.502 | **0.3938** / 0.4866 / 0.0410 ✔ |
| E4 | enc–dec encoder | KD from E1 | 42.89M (100%) | 0.362 / 0.470 | 0.3575 / 0.4644 / 0.0295 |

## How to reproduce
Set `RUN_ID` (E1–E4) in cell 3 and choose **Run all** on a T4. Train E1 before E4. Outputs go to `MyDrive/cs781_phase5/`.
