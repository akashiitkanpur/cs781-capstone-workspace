> **Submitted code for Phase 6: run `S3_mla_houlsby_map_reduce_fast`**, the best Codabench test score of this phase (BERTScore F1 0.8430).
> Notebook: `S3_mla_houlsby_map_reduce_fast.ipynb`. Saved config and metrics: `runs/S3_mla_houlsby_map_reduce_fast/`. No weights or checkpoints are included.
> The model code it loads at run time is in `code/phase1/src/` (Phase-1 checkpoints, not included).
> Code and runs for **all** submissions: https://github.com/akashiitkanpur/cs781-capstone

# Phase 6 — Abstractive Legal Summarization

**Task.** Generate a concise abstractive summary of a full judgment.
**Codabench metrics.** BERTScore F1 (primary), ROUGE-1 F1, ROUGE-L F1.

Every model is a Phase-1 language model; no other LM is used for training or generation. `roberta-large` is loaded only by the `bert-score` package, as a *dev metric*, which is the same metric Codabench uses.

## Contents
- `notebooks/<run>.ipynb` — the original Colab notebook of each run, outputs included. The code is identical; only `RUN_ID` in cell 3 differs.
- `runs/<run>/` — `config.json`, `history.json`, `decode.json` (decoding sweep), `dev_report.json`, `dev_predictions.json` (dev summaries), `training_curves.png`, `run_summary.json`.
- `comparison.png`, `results.csv` — all runs side by side.

## Method
1. **Model as summarizer.**
   - Decoder-only models (MHA, MLA, prefix-LM) read `<s> document \n\nSUMMARY:\n summary`, and the loss is computed on the summary tokens only.
   - In the prefix-LM, the document part is read bidirectionally.
   - The enc–dec model encodes the document and decodes the summary.
2. **Long-document strategies.** Input budget is 1024 tokens.
   - `select`: importance-based selection. Sentences are ranked by TF-IDF similarity to the document centroid, with MMR re-ranking and legal cue words. The best ones are kept up to the budget, in original order.
   - `hier_mem` (enc–dec only): up to 4 sentence-aligned 512-token chunks with 1-sentence overlap, each encoded separately; the decoder cross-attends to all of them.
   - `map_reduce`: each chunk is summarized on its own. The training target for a chunk is the reference sentences most similar to it. The chunk summaries are then joined and de-duplicated.
3. **Adaptation techniques.**
   - **Full** fine-tuning.
   - **LoRMA+** (rank 16).
   - **LoRA** (rank 16).
   - **Houlsby adapters** (bottleneck 48).
   - **KD**: a prefix-LM student with token-level KL against the T0 enc–dec teacher (the tokenizer is shared), T = 2, α = 0.5.
4. **Training.**
   - AdamW: backbone LR 1e-4, adapters 5e-4. 10% warm-up, label smoothing 0.05, clipping at 1.0.
   - The deadline "fast" settings: 1,000 freshly sampled training examples per epoch, up to 8 epochs, patience 2.
   - Dev loss is computed every epoch. Every 2 epochs, real summaries are generated for 12 dev documents and scored with the competition metrics.
5. **Decoding.** Beam size (1 or 3), no-repeat 3-gram and a length scale (0.7 or 1.0) are chosen on dev.

## Runs (dev = 50 held-out training documents)

| Run | Phase-1 backbone | Technique | Strategy | Trainable | Dev BERT-F1 / R-1 / R-L | Codabench BERT-F1 / R-1 / R-L |
|---|---|---|---|---|---|---|
| S1 (quick) | enc–dec | LoRMA+ | hier_mem | 1.33M | pipeline check, 1 epoch | 0.7992 / 0.0511 / 0.0403 |
| S1 | enc–dec | LoRMA+ | hier_mem | 1.33M (1.75%) | 0.818 / 0.370 / 0.201 | 0.8181 / 0.3617 / 0.1969 |
| S2 | MHA decoder | LoRA | select | 0.55M (0.93%) | 0.838 / 0.445 / 0.217 | 0.8406 / 0.4448 / 0.2191 |
| **S3** | **MLA decoder** | **Houlsby adapters** | **map_reduce** | 1.13M (1.97%) | **0.843** / 0.420 / 0.228 | **0.8430** / 0.4154 / 0.2181 ✔ |
| T0 | enc–dec | full FT (KD teacher) | hier_mem | 74.63M (100%) | 0.821 / 0.376 / 0.203 | 0.8198 / 0.3712 / 0.2004 |
| S4 | prefix-LM (GQA) | KD from T0 | select | 54.28M (100%) | 0.841 / 0.427 / 0.220 | 0.8415 / 0.4309 / 0.2154 |

## How to reproduce
Set `RUN_ID` in cell 3 and choose **Run all** on a T4. Train T0 before S4. `QUICK_TEST = True` checks the pipeline in a few minutes. Outputs go to `MyDrive/cs781_phase6/`.
