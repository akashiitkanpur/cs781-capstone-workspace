---
license: other
language:
- en
library_name: transformers
pipeline_tag: token-classification
base_model: akashiitkanpur/indian-legal-lm-58m
tags:
- legal
- indian-law
- ner
- custom_code
---

# Indian Legal LM 58M: Legal Named Entity Recognition

Finds legal named entities in the full text of Indian court judgments and returns them as exact
**character spans**. There are 12 entity types:

| Label | Entity | Label | Entity |
|---|---|---|---|
| `APP` | appellant / petitioner | `AUTH` | authority (police, government body, …) |
| `RESP` | respondent | `COURT` | court |
| `A.COUNSEL` | appellant's counsel | `STAT` | statute / provision |
| `R.COUNSEL` | respondent's counsel | `PREC` | precedent (cited case) |
| `JUDGE` | judge | `DATE` | date |
| `WIT` | witness | `CASENO` | case number |

It is [`indian-legal-lm-58m`](https://huggingface.co/akashiitkanpur/indian-legal-lm-58m) adapted with
LoRMA+ and a token-classification head. It was Phase 2 (L-NER) of the CS781 capstone at IIT Kanpur, and
this model was the team's best submission.

| | |
|---|---|
| Official test strict Macro-F1 | **0.4997** (precision 0.4967, recall 0.5204), rank 80 of 131 |
| Dev strict Macro-F1 | 0.5007 (10 held-out documents) |
| Parameters | 58.7M. The 0.38M trained LoRMA+ parameters are merged into the weights, so inference costs the same as the base model. |

"Strict" means a predicted span counts only if its start, end and label all match the gold span exactly.

## Usage

The model needs `trust_remote_code=True` because the backbone reads text **bidirectionally** (every token
sees the whole window). Standard Llama-style models can't do that.

```python
from transformers import AutoModel, AutoTokenizer

repo = "akashiitkanpur/indian-legal-lm-58m-ner"
tokenizer = AutoTokenizer.from_pretrained(repo)
model = AutoModel.from_pretrained(repo, trust_remote_code=True)

text = open("judgment.txt", encoding="utf-8").read()
for ent in model.predict(text, tokenizer):
    print(ent)
# {'start': 111, 'end': 134, 'label': 'JUDGE', 'text': '...'}
```

`model.predict` takes one text or a list of texts and returns, for each text, a list of spans:
`text[start:end] == span["text"]`, with `end` exclusive. Documents of any length work; a typical judgment
(about 7,000 tokens) takes a few seconds on CPU.

**Use this repo's tokenizer.** It is the base model's tokenizer with one change: every punctuation mark
is its own pre-token. The base tokenizer keeps runs like `.[` or `),` together, and then an entity that
ends at the `.` could not end on a token boundary.

## How it works

1. **Tokens with character spans.** The text is tokenised, and each token is mapped back to the exact
   characters it covers through its bytes.
2. **Windows.** The document is read in 512-token windows every 256 tokens, and the last window ends at
   the document end. Each token takes its scores from the window where it sits farthest from an edge, so
   it has the most context on both sides.
3. **Encode and tag.** The 10-layer backbone (RMSNorm, RoPE, SwiGLU, multi-head attention, 576 hidden)
   reads each window with bidirectional attention. A linear head gives a score for each of 25 BIO tags
   (`O` plus `B-`/`I-` for each label).
4. **Decode.** BIO-constrained Viterbi over the whole document picks the best legal tag sequence (no
   `I-X` after `O` or after another label). Tag runs become character spans, trimmed of whitespace.

## Training

| | |
|---|---|
| Data | Phase 2 L-NER training set from the CS781 competition: 70 judgments (folds 1 and 2), 8,393 gold spans. 10 documents (15%) were held out as dev, chosen so every label has at least 5 dev spans. |
| Method | LoRMA+ (multiplicative low-rank adaptation, `W = (I + s·B·A)·W0`), rank 8, α 8, on the attention projections. The backbone was frozen, and the head was trained in full. |
| Training windows | Random 512-token windows each epoch. Windows that contain a rare label (counsel, witness) were drawn twice as often. |
| Loss | Cross-entropy with class weights ∝ 1/√frequency and weight 0.5 on `O` |
| Optimiser | AdamW, learning rate 5e-4 adapters / 1e-3 head, weight decay 0.01, 10% warmup, gradient clip 1.0, batch 8 windows |
| Epochs | Early stopping on dev strict Macro-F1 (patience 8). It ran 21 epochs, and this checkpoint is from epoch 13. |
| Hardware | One Colab GPU, mixed precision, about 9 minutes |

## Verification

This repo was checked against the original training run:

- **Tokens.** Token ids and character offsets match the training cache exactly, for all 105 training and
  test documents.
- **Dev spans.** On the 10 dev documents, this packaged model predicts the same 1,127 spans as the run's
  saved dev predictions, and the strict Macro-F1 is the same.

## Limitations

- **Half the entities are missed or have a wrong boundary.** Strict F1 is about 0.50. Check the output
  before relying on it.
- **Uneven labels.** Dev strict F1 varies a lot by type: DATE 0.90, COURT 0.81, STAT and R.COUNSEL 0.70,
  JUDGE 0.67, A.COUNSEL 0.61, CASENO 0.59, PREC 0.39, WIT 0.22, RESP 0.21, AUTH 0.17 and APP only 0.03.
  Party names (appellant vs respondent) are mostly missed or confused.
- **Narrow training data.** It was trained on only 70 Indian judgments in English. Other courts, other
  countries and OCR-noisy text are untested.
- **No nesting.** Spans are flat: an entity inside another entity is not returned.
- **Not legal advice.**

## Licence

These weights are shared with the permission of Exploration Lab, whose [CS-781 Capstone dataset](https://huggingface.co/datasets/Exploration-Lab/CS-781-Capstone) they were trained on. No open-source licence has been chosen yet: for uses beyond research and teaching, or before redistributing the weights, please ask the author first through the Community tab.

## Links

- Base model: https://huggingface.co/akashiitkanpur/indian-legal-lm-58m
- Training code (Phase 2 notebook): https://github.com/akashiitkanpur/cs781-capstone/tree/main/phase2_ner
- Training data: [`Exploration-Lab/CS-781-Capstone`](https://huggingface.co/datasets/Exploration-Lab/CS-781-Capstone) (gated)
