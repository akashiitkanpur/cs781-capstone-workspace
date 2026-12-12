> **Submitted code for Phase 1: run `decoder_mha_v1`**, the best Codabench test score of this phase (BERTScore F1 0.8355).
> Notebook: `CS781_Phase1_decoder_mha_v1.ipynb`. Saved config and metrics: `runs/decoder_mha_v1/`. No weights or checkpoints are included.
> Phases 2-7 load the Phase-1 model code in `code/phase1/src/` and the tokenizer in `code/phase1/tokenizer/`.
> Code and runs for **all** submissions: https://github.com/akashiitkanpur/cs781-capstone

# Phase 1 — Legal Language Model Pretraining

**Task.** For each test example, read a 512-word legal prompt and generate a 128-word continuation. The model must be our own design with 50M–300M parameters, trained from scratch on the official corpus only.
**Codabench metrics.** BERTScore F1 (primary), ROUGE-L F1, BLEU-4.

## Contents

| Path | What it is |
|---|---|
| `src/a1_tokenizer.py` | Our byte-level BPE tokenizer (GPT-2-style regex pre-tokenizer, 4 special tokens + 256 bytes + 32,508 merges = **32,768** vocab) |
| `tokenizer/a1_bpe_32768.json` | The trained merges, shared by all phases |
| `src/legal_decoder.py` | Decoder-only Transformer with multi-head attention (MHA) and a KV cache |
| `src/legal_decoder_mla.py` | Decoder-only Transformer with multi-head latent attention (MLA, low-rank KV latent + decoupled RoPE) |
| `src/legal_prefix_lm.py` | Prefix-LM: bidirectional attention over the prompt, causal over the continuation; grouped-query attention (9 query / 3 KV heads) |
| `src/legal_encdec.py` | Encoder–decoder: 6-layer bidirectional encoder + 6-layer causal decoder with cross-attention |
| `notebooks/CS781_Phase1_<run>.ipynb` | Full training + evaluation + generation notebook for each run (outputs kept) |
| `runs/<run>/` | `config.json`, `loss_history.json`, `eval_results.json` (val loss / perplexity per source), `dev_decoding_results.json` (decoding sweep), loss plot, `model_info/model_info.json` |

## Architecture (common to all four runs)

- Pre-norm blocks with **RMSNorm**, **rotary position embeddings (RoPE)**, and a **SwiGLU** FFN (hidden 1536).
- Token embedding tied to the output layer.
- `d_model = 576`, 9 heads of 64 dims each, context length 1024, dropout 0.
- Decoder-style models use 10 layers.

| Run | Attention | Parameters | Val loss | Val PPL | PPL by source (SC / HC / Trib / Acts) |
|---|---|---|---|---|---|
| `decoder_mha_v1` | causal MHA | 58,699,584 | 2.485 | **12.00** | 24.1 / 4.9 / 13.0 / 13.3 |
| `decoder_mla_v1` | causal MLA (KV latent 128, RoPE dim 32) | 56,120,384 | 2.568 | 13.03 | 26.5 / 5.2 / 13.9 / 15.0 |
| `prefix_lm_gqa_v1` | prefix-LM, GQA 9q/3kv | 54,275,904 | 2.642 | 14.04 | 28.6 / 5.6 / 15.4 / 15.6 |
| `encdec_v1` | 6 enc + 6 dec, MHA + cross-attn | 74,631,168 | 2.863 | 17.51 | 35.0 / 6.5 / 19.5 / 21.7 |

The parameter counts are computed in the notebook (`sum(p.numel())`) and saved to `model_info.json`. All four sit inside the 50M–300M bound.

## Data and training

- **Data mix.** 200M training tokens drawn from the four official sources:
  - Supreme Court: 60M (30%)
  - High Courts: 80M (40%)
  - Tribunals: 45M (22.5%)
  - Acts: 15M (7.5%)

  We held out 0.5M validation tokens and 100 dev prompt/reference pairs per source (54 for Acts).
- **Tokenizer.** BPE trained on a ~50M-character sample of the training text. On the test prompts it averages 1.205 tokens per word, and the longest prompt is 975 tokens.
- **Objective.** Next-token cross-entropy on 1024-token packed blocks, one epoch: 195,312 blocks, 6,103 optimizer steps.
- **Optimizer.** AdamW with β = (0.9, 0.95), weight decay 0.1, peak LR 5e-4, 5% linear warm-up then cosine decay to 5e-5, and gradient clipping at 1.0.
- **Batch.** 8 blocks × 4 accumulation steps = 32,768 tokens per step.
- **Precision and checkpointing.** fp16 autocast with a GradScaler on the T4. Validation runs about 20 times per run, and the best-val-loss checkpoint is the one kept.

## Decoding (chosen on dev, highest dev BERTScore)

Generation is KV-cached. The prompt is truncated from the left to 768 tokens, and the output is cut to exactly 128 words. Dev BERTScore F1 for each decoding config:

| Run | greedy | greedy, rep 1.15, no-repeat 4-gram | greedy, rep 1.3, no-repeat 3-gram | sample T=0.7, p=0.9, rep 1.1 | sample T=1.0, p=0.95 |
|---|---|---|---|---|---|
| decoder_mha_v1 | 0.8144 | **0.8401** ✔ | 0.8391 | 0.8373 | 0.8294 |
| decoder_mla_v1 | 0.8139 | 0.8384 | 0.8373 | **0.8388** ✔ | 0.8264 |
| prefix_lm_gqa_v1 | 0.8073 | 0.8344 | **0.8357** ✔ | 0.8345 | 0.8226 |
| encdec_v1 | 0.7945 | 0.8186 | **0.8205** ✔ | 0.8188 | 0.8138 |

## Codabench results

| Run | BERTScore F1 | ROUGE-L | BLEU-4 |
|---|---|---|---|
| **decoder_mha_v1** (best, on leaderboard) | **0.8355** | 0.1885 | 0.0482 |
| prefix_lm_gqa_v1 | 0.8328 | 0.1703 | 0.0381 |
| decoder_mla_v1 | 0.8326 | 0.1843 | 0.0462 |
| encdec_v1 | 0.8231 | 0.1550 | 0.0204 |

## How to reproduce

1. Open `notebooks/CS781_Phase1_<run>.ipynb` in Colab on a T4 GPU and add the Colab secret `HF`.
2. Run all cells in order: tokenizer, data, blocks, model, training, perplexity, decoding sweep, test generation, then `submission.zip`.
3. `QUICK_TEST = True` in section 3 runs the whole pipeline on 1M tokens per source in a few minutes.

Outputs go to `MyDrive/cs781_phase1/<RUN_NAME>/`. `model/` there holds `model.pt`, the tokenizer and the model code, which Phases 2–7 load. The weights are not in this repository.
