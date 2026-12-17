---
license: other
language:
- en
library_name: transformers
pipeline_tag: summarization
tags:
- legal
- indian-law
- summarization
- custom_code
---

# Indian Legal LM 58M: Judgment Summarisation

Writes an abstractive summary of a full Indian court judgment. It reads long judgments in a
**map-reduce** way: each part of the judgment is summarised on its own, and the parts are joined.

It is the project's Phase 1 **multi-head latent attention (MLA)** language model, a sibling of
[`indian-legal-lm-58m`](https://huggingface.co/akashiitkanpur/indian-legal-lm-58m) (which is the
multi-head attention variant), with small Houlsby adapter layers trained for summarisation. It was Phase
6 of the CS781 capstone at IIT Kanpur, and this model was the team's best submission.

| | |
|---|---|
| Official test | BERTScore F1 **0.8430**, ROUGE-1 0.4154, ROUGE-L 0.2181; rank 53 of 124 |
| Dev (50 held-out judgments) | BERTScore F1 0.843, ROUGE-1 0.420, ROUGE-L 0.228 |
| Parameters | 57.2M, of which 1.13M (the adapters and layer norms) were trained |

## Usage

The model needs `trust_remote_code=True` (it uses multi-head latent attention and its own map-reduce
decoding) and `scikit-learn` (for the sentence ranking).

```python
from transformers import AutoModel, AutoTokenizer

repo = "akashiitkanpur/indian-legal-lm-58m-summarization"
tokenizer = AutoTokenizer.from_pretrained(repo)
model = AutoModel.from_pretrained(repo, trust_remote_code=True)

judgment = open("judgment.txt", encoding="utf-8").read()
print(model.summarize(judgment, tokenizer))
```

`model.summarize` takes one text or a list of texts. Decoding uses the settings chosen on dev (beam 3,
no repeated 3-grams, length scale 0.7); override them with `beam=` and `len_scale=`. Summarising is slow
on CPU: a typical judgment takes 2–3 minutes (about 15 seconds on a T4 GPU). Move the model to a GPU
with `model.to("cuda")` if you have one.

## How it works

1. **Split and rank sentences.** The judgment is split into sentences with rules for legal abbreviations
   ("v.", "No.", "Sec."). Each sentence gets an importance score: TF-IDF similarity to the document
   centroid, a bonus for the opening and closing sentences and for legal cue words ("held", "dismissed",
   "section", …), with MMR so near-duplicates rank lower. The TF-IDF statistics come from the training
   judgments and ship as `tfidf.json`.
2. **Map.** The judgment is cut into sentence-aligned chunks of up to 768 tokens, overlapping by one
   sentence. A long judgment keeps at most 10 chunks: the first, the last, and those holding the most
   important sentences.
3. **Summarise each chunk.** The model reads `<s> chunk \n\nSUMMARY:\n` and writes that chunk's summary
   with beam search (beam 3, no repeated 3-grams). The length limit grows with the chunk's share of the
   judgment, up to 192 tokens per chunk.
4. **Reduce.** The chunk summaries are joined in document order. An unfinished last sentence and
   sentences that nearly repeat an earlier one are removed.

The backbone is the 10-layer MLA decoder (RMSNorm, decoupled RoPE, SwiGLU, 576 hidden, key/value latent
of 128, tied input and output embeddings). Each block has two Houlsby adapters (bottleneck 48), after
the attention and after the feed-forward layer.

## Training

| | |
|---|---|
| Data | Phase 6 summarisation training set from the CS781 competition. 10% of the judgments (703) were held out as dev; final dev scores use 50 of them. |
| Training targets | Each sentence of the reference summary is assigned to the chunk it is most similar to (TF-IDF), so every chunk gets its own target. 25% of chunks with an empty target are kept, to teach the model to stop at once on unimportant parts. |
| Method | Houlsby adapters (bottleneck 48) after attention and feed-forward in every block; the adapters and the blocks' layer norms were trained, everything else stayed frozen |
| Loss | Cross-entropy on the summary tokens only, label smoothing 0.05 |
| Optimiser | AdamW, learning rate 5e-4 adapters, weight decay 0.01, 10% warmup, gradient clip 1.0, batch 12 chunks (6 × 2 accumulation) |
| Epochs | 8 epochs of 1,000 freshly sampled training examples each. Every 2 epochs, summaries of 12 dev judgments were generated and scored; this checkpoint is from epoch 8 (best dev BERTScore, 0.842). |
| Decoding | Beam size, length scale and a second "reduce" summarisation pass were compared on dev; beam 3, length scale 0.7 and no second pass were chosen |
| Hardware | One Colab Tesla T4, mixed precision |

## Verification

This repo was checked against the original training run, on the 50 dev judgments used for the final
dev scores:

- **Input preparation.** Sentence splitting, tokens and sentence ranking are identical to the training
  cache for all 50 judgments (so `tfidf.json` reproduces the original ranking).
- **Summaries.** 29 of the 50 summaries are word-for-word identical to the run's saved dev summaries. The
  others differ in a few words (ROUGE-L 0.963 between the two sets): beam search picks a different
  near-tied word because the original ran in fp16 on a T4 and this check ran in fp32 on CPU.
- **Scores.** Against the reference summaries: ROUGE-1 0.4217 vs 0.4204 and ROUGE-L 0.2297 vs 0.2276
  (released vs original).

## Limitations

- **Summaries are shorter than the references.** On dev they average about 290 words against 670 in
  the references, and they cover about a fifth of the reference's content words.
- **Facts can be wrong.** About 17% of the numbers in dev summaries (dates, sections, amounts) do not
  appear in the source judgment. Always check names, dates, sections and outcomes against the judgment.
- **Mostly extractive in style.** About half of the summaries' word 3-grams are copied from the source.
- **Narrow training data.** It was trained on Indian judgments in English only.
- **Not legal advice.**

## Licence

These weights are shared with the permission of Exploration Lab, whose [CS-781 Capstone dataset](https://huggingface.co/datasets/Exploration-Lab/CS-781-Capstone) they were trained on. No open-source licence has been chosen yet: for uses beyond research and teaching, or before redistributing the weights, please ask the author first through the Community tab.

## Links

- Sibling base model (MHA variant): https://huggingface.co/akashiitkanpur/indian-legal-lm-58m
- Training code (Phase 6 notebook): https://github.com/akashiitkanpur/cs781-capstone/tree/main/phase6_summarization
- Training data: [`Exploration-Lab/CS-781-Capstone`](https://huggingface.co/datasets/Exploration-Lab/CS-781-Capstone) (gated)
