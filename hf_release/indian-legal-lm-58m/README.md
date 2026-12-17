---
license: other
language:
- en
library_name: transformers
pipeline_tag: text-generation
tags:
- legal
- indian-law
- llama
- small-language-model
- from-scratch
---

# Indian Legal LM 58M

A 58.7M-parameter decoder-only language model, **pretrained from scratch** on 200M tokens of Indian
legal text (Supreme Court and High Court judgments, tribunal orders and Acts). It was built for the
CS781 capstone at IIT Kanpur (the *Legal Language Modelling Challenge*). The rules did not allow any
pretrained LM or outside text, so the model and tokenizer were both trained only on the official
competition data.

It is a standard Llama architecture, so it loads with plain `transformers` (no `trust_remote_code`).

## Quick start

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

repo = "akashiitkanpur/indian-legal-lm-58m"
tokenizer = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo)

prompt = "The appellant filed a writ petition under Article 226 of the Constitution, contending that"
inputs = tokenizer(prompt, return_tensors="pt")
out = model.generate(**inputs, max_new_tokens=120)   # greedy, repetition_penalty 1.15, no repeated 4-grams
print(tokenizer.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True))
```

The default generation settings (`generation_config.json`) are the ones that scored best on the
competition's dev set. The model was trained to **continue** legal text. It is not instruction-tuned
and will not follow instructions or answer questions.

## Model details

| | |
|---|---|
| Architecture | Llama-style decoder: pre-norm RMSNorm, RoPE (θ = 10,000), SwiGLU, tied input/output embeddings, no biases |
| Parameters | 58,699,584 |
| Layers × hidden × heads | 10 × 576 × 9 (head dim 64, full multi-head attention) |
| FFN hidden size | 1,536 |
| Context length | 1,024 tokens |
| Tokenizer | Byte-level BPE, 32,768 tokens, trained from scratch on the same legal corpus |
| Weights | float32, `model.safetensors` |

### Tokenizer

The tokenizer is a byte-level BPE (GPT-2-style pre-tokenization). Ids 0–3 are `<pad>`, `<unk>`,
`<s>` and `</s>`, and ids 4–259 are the 256 raw bytes. Every byte is in the vocabulary, so no text is
ever mapped to `<unk>`. Documents were separated by `</s>` during training and no `<s>` was added, so
the tokenizer adds no special tokens by default.

## Training

| | |
|---|---|
| Data | 200M tokens: Supreme Court 30%, High Courts 40%, Tribunals 22.5%, Acts 7.5% |
| Steps | 6,103 (1 epoch), 32,768 tokens per step (micro-batch 8 × 1,024 tokens × 4 accumulation steps) |
| Optimiser | AdamW, β = (0.9, 0.95), weight decay 0.1, gradient clip 1.0 |
| Learning rate | 5e-4 peak, 305 warmup steps, cosine decay to 5e-5 |
| Precision / hardware | fp16 mixed precision on one Colab Tesla T4 (16 GB) |

## Evaluation

Validation perplexity on 2M held-out tokens (500K per source):

| Overall | Supreme Court | High Courts | Tribunals | Acts |
|---|---|---|---|---|
| **12.00** | 24.14 | 4.95 | 12.99 | 13.33 |

Competition task (Phase 1): given a 512-word legal passage, generate the next ~128 words. Official
test-set scores: **BERTScore F1 0.8355**, ROUGE-L 0.1885, BLEU-4 0.0482. This ranked 29th of 141
entries.

It was the best of four 50–75M-parameter architectures trained under the same budget: multi-head
attention (this model) 12.00, multi-head latent attention 13.03, a GQA prefix-LM 14.04 and an
encoder–decoder 17.51 validation perplexity.

## Intended use and limitations

- **Suitable for:** research and teaching on small domain-specific LMs, as a backbone for fine-tuning
  on Indian legal NLP tasks (it was fine-tuned for NER, rhetorical roles, judgment prediction, statute
  identification, summarisation and case retrieval in the same project), and legal text continuation
  or autocomplete experiments.
- **Not legal advice.** At 58M parameters the model often produces fluent but **factually wrong**
  text. Examples include invented section numbers, case names, dates and holdings. Never rely on its
  output for any legal decision.
- **English and Indian law only.** It has seen almost no other languages or legal systems.
- **Bias.** It reproduces the language, assumptions and biases of the court documents it was trained
  on.
- **Short context.** It handles at most 1,024 tokens (prompt plus generated text).

## Conversion note

The model was trained with custom PyTorch code and converted to the Hugging Face Llama format by
renaming the weights and splitting the fused QKV projection. The conversion was checked against the
original code: identical token ids on 708 dev texts plus edge cases, identical logits (max abs
difference 0.0), identical validation loss and identical greedy generations.

## Licence

These weights are shared with the permission of Exploration Lab, whose [CS-781 Capstone dataset](https://huggingface.co/datasets/Exploration-Lab/CS-781-Capstone) they were trained on. No open-source licence has been chosen yet: for uses beyond research and teaching, or before redistributing the weights, please ask the author first through the Community tab.

## Links

- Try it in your browser (runs locally with transformers.js): https://huggingface.co/spaces/akashiitkanpur/indian-legal-lm-58m-demo
- Code for all seven phases (pretraining and fine-tuning): https://github.com/akashiitkanpur/cs781-capstone
- Training data: [`Exploration-Lab/CS-781-Capstone`](https://huggingface.co/datasets/Exploration-Lab/CS-781-Capstone) (gated)
