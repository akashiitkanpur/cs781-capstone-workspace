---
license: other
language:
- en
library_name: transformers
pipeline_tag: text-classification
tags:
- legal
- indian-law
- statute-identification
- multi-label-classification
- custom_code
---

# Indian Legal LM 58M: Statute Identification

Given the text of an Indian legal case, predicts the **set of statutes** that apply. It is a multi-label
classifier over the 100 statute IDs of the competition data (IDs 0–99, as used in the dataset).

It starts from the project's Phase 1 **multi-head latent attention (MLA)** language model, a sibling of
[`indian-legal-lm-58m`](https://huggingface.co/akashiitkanpur/indian-legal-lm-58m) (which is the
multi-head attention variant) pretrained on the same legal text, and fine-tunes its top 4 blocks. It was Phase 5 (LSI) of the CS781 capstone at IIT Kanpur, and this
model was the team's best submission.

| | |
|---|---|
| Official test | Macro-F1 **0.3938**, Micro-F1 0.4866, subset accuracy 0.0410; rank 45 of 129 |
| Dev (10,181 cases) | Macro-F1 0.411 (0.396 with cross-fitted thresholds), Micro-F1 0.502 |
| Parameters | 56.2M, of which 15.0M (the top 4 blocks, final norm and head) were trained |

Subset accuracy counts a case as right only if its whole predicted set equals the gold set.

## Usage

The model needs `trust_remote_code=True`: it uses multi-head latent attention and reads text
**bidirectionally** (every token sees the whole chunk).

```python
from transformers import AutoModel, AutoTokenizer

repo = "akashiitkanpur/indian-legal-lm-58m-statute-identification"
tokenizer = AutoTokenizer.from_pretrained(repo)
model = AutoModel.from_pretrained(repo, trust_remote_code=True)

case = open("case.txt", encoding="utf-8").read()
print(model.predict(case, tokenizer))                      # e.g. [5, 34]
print(model.predict(case, tokenizer, return_probs=True))   # {"statutes": [...], "probs": {0: 0.01, ...}}
```

`model.predict` takes one text or a list of texts and returns the sorted statute IDs for each. A statute
is predicted when its probability reaches its own threshold, tuned on dev (`config.thresholds`). Use
`return_probs=True` to rank statutes or apply your own thresholds.

## How it works

1. **Shorten.** Texts longer than 24,000 characters keep their first 16,000 and last 8,000 characters.
2. **Chunk.** The text is tokenised and cut into 512-token chunks. Up to 8 chunks, evenly spread and
   including the first and last, are read.
3. **Encode.** The 10-layer MLA backbone (RMSNorm, decoupled RoPE, SwiGLU, 576 hidden, key/value latent
   of 128) reads each chunk with bidirectional attention, and each chunk is mean-pooled.
4. **Pool and classify.** The chunk vectors are combined by **mean and max**, and a linear head gives an
   independent probability for each of the 100 statutes.

## Training

| | |
|---|---|
| Data | Phase 5 LSI training set from the CS781 competition: 42,750 cases. The official dev split (10,181 cases) was used for model selection and threshold tuning. |
| Method | Partial fine-tuning: the embeddings and lower 6 blocks stayed frozen; the top 4 blocks, final norm and head were trained |
| Training input | 4 random chunks per case each epoch (8 evenly spread at inference) |
| Loss | Binary cross-entropy with `pos_weight = sqrt(neg/pos)` per statute, clipped to [1, 50] |
| Optimiser | AdamW, learning rate 1e-4 backbone / 1e-3 head, weight decay 0.01, 6% warmup, gradient clip 1.0, batch 8 cases |
| Epochs | 5; this checkpoint is from epoch 5 (best dev Macro-F1) |
| Thresholds | One per statute, tuned on dev for F1. Statutes with fewer than 3 dev positives use the best global threshold (0.525). |
| Hardware | One Colab Tesla T4, mixed precision, about 84 minutes |

## Verification

This repo was checked against the original training run, on 1,000 dev cases spread evenly over the
10,181 (the whole dev set takes hours on CPU):

- **Tokens.** Shortening and tokenising give the same token ids as the training cache for every case.
- **Probabilities.** They match the run's saved dev probabilities to within 0.002 (mean difference
  0.00005). Only 1 of the 100,000 statute decisions differs.
- **Scores.** On this sample, Macro-F1 is 0.4082 for both and Micro-F1 is 0.5106 vs 0.5107.

## Limitations

- **Rare statutes are weaker.** On dev, the mean F1 is 0.51 for frequent statutes, 0.40 for medium and
  0.32 for rare ones (fewer than 500 training examples).
- **Whole sets are rarely exact.** Only about 4% of cases get exactly the right set of statutes.
- **Only part of each case is read.** At most 8 × 512 tokens from at most 24,000 characters.
- **Fixed label set.** It knows only the 100 statute IDs of the competition data.
- **Not legal advice.**

## Licence

These weights are shared with the permission of Exploration Lab, whose [CS-781 Capstone dataset](https://huggingface.co/datasets/Exploration-Lab/CS-781-Capstone) they were trained on. No open-source licence has been chosen yet: for uses beyond research and teaching, or before redistributing the weights, please ask the author first through the Community tab.

## Links

- Sibling base model (MHA variant): https://huggingface.co/akashiitkanpur/indian-legal-lm-58m
- Training code (Phase 5 notebook): https://github.com/akashiitkanpur/cs781-capstone/tree/main/phase5_statute_identification
- Training data: [`Exploration-Lab/CS-781-Capstone`](https://huggingface.co/datasets/Exploration-Lab/CS-781-Capstone) (gated)
