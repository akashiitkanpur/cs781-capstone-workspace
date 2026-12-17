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
- rhetorical-roles
- custom_code
---

# Indian Legal LM 58M: Rhetorical Role Labelling

Labels every sentence of an Indian court judgment with its **rhetorical role**, such as Fact, Argument or
Ratio of the decision. There are 13 roles:

`Fact` · `Issue` · `ArgumentPetitioner` · `ArgumentRespondent` · `Statute` · `Dissent` ·
`PrecedentReliedUpon` · `PrecedentNotReliedUpon` · `PrecedentOverruled` · `RulingByLowerCourt` ·
`RatioOfTheDecision` · `RulingByPresentCourt` · `None`

It is [`indian-legal-lm-58m`](https://huggingface.co/akashiitkanpur/indian-legal-lm-58m) adapted with
LoRMA+ and a sentence-classification head. It was Phase 3 (RR) of the CS781 capstone at IIT Kanpur, and
this model was the team's best submission.

| | |
|---|---|
| Official test Macro-F1 | **0.4460** (precision 0.4703, recall 0.4779), rank 98 of 129 |
| Dev Macro-F1 | 0.436 (Corporate Law 0.348, IT 0.499) |
| Parameters | 58.7M. The 0.38M trained LoRMA+ parameters are merged into the weights. |

## Usage

The model needs `trust_remote_code=True` because the backbone reads text **bidirectionally** (every token
sees the whole input). Standard Llama-style models can't do that.

```python
from transformers import AutoModel, AutoTokenizer

repo = "akashiitkanpur/indian-legal-lm-58m-rhetorical-roles"
tokenizer = AutoTokenizer.from_pretrained(repo)
model = AutoModel.from_pretrained(repo, trust_remote_code=True)

sentences = [
    "The appellant was convicted under Section 302 of the Indian Penal Code.",
    "Learned counsel for the appellant submitted that the evidence was insufficient.",
    "We find no merit in this appeal, which is accordingly dismissed.",
]
print(model.predict(sentences, tokenizer))
# ['Fact', 'None', 'RulingByPresentCourt']   (one role per sentence; real documents give
#  the model far more context than these three lines)
```

`model.predict` takes one document (a list of sentences, in order) or a list of documents. Pass
`return_probs=True` to also get the probabilities of all 13 roles. Split the judgment into sentences
yourself; the model uses each sentence's neighbours and its position in the document, so give it the
whole document, not single sentences.

## How it works

1. **Sentence in context.** Each sentence is read with the end of the previous sentence and the start of
   the next one: `<s> [last 48 tokens of sentence i-1] </s> [sentence i, up to 128 tokens] </s> [first 48
   tokens of sentence i+1] </s>`.
2. **Encode.** The 10-layer backbone (RMSNorm, RoPE, SwiGLU, multi-head attention, 576 hidden) reads this
   input with bidirectional attention. Only the tokens of sentence *i* are mean-pooled.
3. **Position.** A learned embedding of the sentence's relative position in the document (10 buckets,
   start to end) is added.
4. **Classify.** A linear head gives one of the 13 roles.

## Training

| | |
|---|---|
| Data | Phase 3 RR training set from the CS781 competition: judgments from two domains, Corporate Law (CL) and IT, trained jointly. The official dev split was used for model selection. |
| Method | LoRMA+ (multiplicative low-rank adaptation, `W = (I + s·B·A)·W0`), rank 8, α 16, on the attention projections. The backbone was frozen, and the head and position embedding were trained in full. |
| Loss | Cross-entropy with class weights ∝ 1/√count |
| Optimiser | AdamW, learning rate 5e-4 adapters / 1e-3 head, weight decay 0.01, 6% warmup, gradient clip 1.0 |
| Epochs | Early stopping on dev Macro-F1 (patience 3). It ran 5 epochs, and this checkpoint is from epoch 2. |
| Hardware | One Colab Tesla T4, mixed precision, about 9 minutes |

## Verification

This repo was checked against the original training run, on all 2,142 dev sentences:

- **Tokens.** Token ids match the training cache for every sentence.
- **Labels.** 99.9% of the predicted labels are the same as the run's saved dev predictions, and dev
  Macro-F1 is 0.4363 vs 0.4359.

The small difference comes from precision: the original ran in fp16 on a T4, and this check ran in fp32
on CPU.

## Limitations

- **Uneven roles.** Macro-F1 is about 0.45. On dev, Statute (0.78), Fact (0.63), RulingByPresentCourt
  (0.60) and RatioOfTheDecision (0.57) work best. PrecedentNotReliedUpon (0.23) and None (0.19) are weak.
  Dissent and PrecedentOverruled do not occur in the dev set, so they are untested.
- **Two domains only.** It was trained on Corporate Law and IT judgments in English. Other areas of law
  are untested.
- **Sentence splitting is up to you.** Results depend on splitting sentences the way the training data
  did.
- **Not legal advice.**

## Licence

These weights are shared with the permission of Exploration Lab, whose [CS-781 Capstone dataset](https://huggingface.co/datasets/Exploration-Lab/CS-781-Capstone) they were trained on. No open-source licence has been chosen yet: for uses beyond research and teaching, or before redistributing the weights, please ask the author first through the Community tab.

## Links

- Base model: https://huggingface.co/akashiitkanpur/indian-legal-lm-58m
- Training code (Phase 3 notebook): https://github.com/akashiitkanpur/cs781-capstone/tree/main/phase3_rhetorical_roles
- Training data: [`Exploration-Lab/CS-781-Capstone`](https://huggingface.co/datasets/Exploration-Lab/CS-781-Capstone) (gated)
