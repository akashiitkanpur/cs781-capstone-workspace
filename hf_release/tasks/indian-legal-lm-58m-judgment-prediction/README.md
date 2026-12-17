---
license: other
language:
- en
library_name: transformers
pipeline_tag: text-classification
base_model: akashiitkanpur/indian-legal-lm-58m
tags:
- legal
- indian-law
- judgment-prediction
- custom_code
---

# Indian Legal LM 58M: Court Judgment Prediction

Predicts whether an Indian Supreme Court appeal was **accepted** or **rejected** from the text of the
judgment (with the final decision removed). It is
[`indian-legal-lm-58m`](https://huggingface.co/akashiitkanpur/indian-legal-lm-58m) fully fine-tuned with
a hierarchical reader for long cases. It was Phase 4 (CJPE) of the CS781 capstone at IIT Kanpur, and this
model was the team's best submission.

| | |
|---|---|
| Official test Macro-F1 | **0.7431** (precision 0.7272, recall 0.7835), rank 54 of 130 |
| Dev Macro-F1 | 0.7330 at threshold 0.5, **0.7403** at the tuned threshold 0.38 |
| Parameters | 59.0M (58.7M backbone + 0.33M pooling and head) |

## Usage

The model needs `trust_remote_code=True` because the backbone reads text **bidirectionally** (every token
sees the whole window). Standard Llama-style models can't do that.

```python
from transformers import AutoModel, AutoTokenizer

repo = "akashiitkanpur/indian-legal-lm-58m-judgment-prediction"
tokenizer = AutoTokenizer.from_pretrained(repo)
model = AutoModel.from_pretrained(repo, trust_remote_code=True)

judgment = open("case.txt", encoding="utf-8").read()       # full judgment text, decision removed
print(model.predict(judgment, tokenizer))
# {'label': 'accepted', 'label_id': 1, 'prob_accepted': 0.83}
```

`model.predict` takes one text or a list of texts. It runs the same preprocessing as in training and
applies the tuned threshold; pass `threshold=0.5` to override it. Long judgments take a few seconds each on
CPU.

## How it works

1. **Trim the case.** Cases longer than 60,000 characters keep their first 10,000 and last 50,000
   characters. After tokenisation, cases longer than 8,192 tokens keep their first 2,048 and last 6,144
   tokens.
2. **Cut into windows.** The model reads the **last 4 windows** of 510 tokens, each wrapped as
   `<s> … </s>`. Outcomes are usually argued near the end of a judgment.
3. **Encode.** The 10-layer backbone (RMSNorm, RoPE, SwiGLU, multi-head attention, 576 hidden) encodes
   each window with bidirectional attention, and the window is mean-pooled over its tokens.
4. **Pool and classify.** A learned attention pooling (Linear → tanh → Linear) weights the windows, and a
   linear head gives P(accepted). The label is `accepted` when P ≥ 0.38. That threshold maximised dev
   Macro-F1.

## Training

| | |
|---|---|
| Data | Phase 4 CJPE training set from the CS781 competition (Indian Supreme Court cases, ILDC-style), de-duplicated by case id |
| Method | Full fine-tuning of all 59M parameters, starting from the Phase 1 MHA decoder |
| Epochs | 3 (best dev Macro-F1 after epoch 2; this checkpoint) |
| Optimiser | AdamW, learning rate 3e-5 backbone / 1e-3 head, weight decay 0.01, 6% warmup then linear decay, gradient clip 1.0 |
| Batch | 16 cases (8 × 2 accumulation) |
| Loss | Cross-entropy with square-root inverse-frequency class weights |
| Hardware | One Colab Tesla T4, fp16 mixed precision, about 96 minutes |

Labels follow the ILDC convention: 1 = appeal accepted (fully or partly), 0 = rejected. The competition
data only gives 0/1.

## Verification

This repo was checked against the original training run. On all 2,511 dev cases, the probabilities from
this packaged model match the run's saved dev predictions, and the dev Macro-F1 is the same. The original
ran in fp16 on a T4 and this check ran in fp32 on CPU, so probabilities differ only in the 4th decimal.

## Limitations

- **Not legal advice.** About one case in four is misclassified, so never use it to predict or decide a
  real case.
- **Indian Supreme Court only.** It was trained only on Indian Supreme Court judgments, in English, with
  the decision removed. It has not been tested on High Court or tribunal orders, or on other countries.
- **It only reads the end of a case.** Anything before the last ~2,000 tokens is ignored.
- **Bias.** The model reflects patterns, including biases, in past Supreme Court outcomes.
- **No explanations.** The competition also asked for explanations, which were not scored, and this model
  produces none.

## Licence

These weights are shared with the permission of Exploration Lab, whose [CS-781 Capstone dataset](https://huggingface.co/datasets/Exploration-Lab/CS-781-Capstone) they were trained on. No open-source licence has been chosen yet: for uses beyond research and teaching, or before redistributing the weights, please ask the author first through the Community tab.

## Links

- Base model: https://huggingface.co/akashiitkanpur/indian-legal-lm-58m
- Training code (Phase 4 notebook): https://github.com/akashiitkanpur/cs781-capstone/tree/main/phase4_judgment_prediction
- Training data: [`Exploration-Lab/CS-781-Capstone`](https://huggingface.co/datasets/Exploration-Lab/CS-781-Capstone) (gated)
