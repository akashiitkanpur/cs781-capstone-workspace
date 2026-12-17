---
license: other
language:
- en
library_name: transformers
pipeline_tag: sentence-similarity
base_model: akashiitkanpur/indian-legal-lm-58m
tags:
- legal
- indian-law
- retrieval
- prior-case-retrieval
- custom_code
---

# Indian Legal LM 58M: Prior Case Retrieval

Given an Indian court judgment (the query), finds the earlier cases it relies on from a pool of candidate
judgments. It is a **bi-encoder**: every case becomes a set of chunk vectors and one case vector, and
cases are ranked by similarity.

It is [`indian-legal-lm-58m`](https://huggingface.co/akashiitkanpur/indian-legal-lm-58m) adapted with
LoRMA+ and contrastive training. It was Phase 7 (PCR) of the CS781 capstone at IIT Kanpur, and this
model was the team's best submission.

| | |
|---|---|
| Official test Micro-F1@7 | **0.3036** with BM25 fusion (P@7 0.3098, R@7 0.2976), rank 71 of 96. Dense only: 0.2747. |
| Dev Micro-F1@7 | 0.319 maxsim + BM25, 0.288 maxsim, 0.275 case-vector cosine. BM25 alone scores 0.171. |
| Parameters | 58.8M: the backbone plus a 576 → 256 projection. The 2.05M trained LoRMA+ parameters are merged into the weights. |

F1@7 means the top 7 candidates of every query are compared with its gold prior cases, counted over all
queries together.

## Usage

The model needs `trust_remote_code=True` because the backbone reads text **bidirectionally** (every token
sees the whole chunk). Standard Llama-style models can't do that.

```python
from transformers import AutoModel, AutoTokenizer

repo = "akashiitkanpur/indian-legal-lm-58m-prior-case-retrieval"
tokenizer = AutoTokenizer.from_pretrained(repo)
model = AutoModel.from_pretrained(repo, trust_remote_code=True)

queries = [open("query.txt", encoding="utf-8").read()]                    # one case per string
pool = [open(f"cand_{i}.txt", encoding="utf-8").read() for i in range(100)]

q = model.encode(queries, tokenizer)        # {"doc": [N, 256], "chunks": [N, 8, 256], "chunk_mask": [N, 8]}
c = model.encode(pool, tokenizer)
scores = model.similarity(q, c, kind="maxsim")          # [n_queries, n_pool]
top7 = scores.topk(7, dim=1).indices
```

A case can be a string (sentences separated by newlines) or a list of sentences. Encode the pool once
and reuse it. Encoding takes 1–2 seconds per case on CPU, so a pool of thousands is best encoded on
a GPU.

There are two ways to score:

- `kind="maxsim"` (recommended): each query chunk takes its best-matching candidate chunk, and these are
  averaged.
- `kind="doc"`: cosine of the case vectors. It is faster but less accurate.

### BM25 fusion (as submitted)

The submitted system mixed the dense score with BM25 word matching. Both scores are standardised per
query, then combined as `0.9 · dense + 0.1 · BM25`:

```python
import numpy as np, scipy.sparse as sp
from sklearn.feature_extraction.text import CountVectorizer

def bm25(query_texts, cand_texts, k1=1.2, b=0.75):
    vec = CountVectorizer(lowercase=True, token_pattern=r"(?u)\b\w\w+\b", stop_words="english", max_df=0.9, dtype=np.float32)
    C = vec.fit_transform(cand_texts).tocsr(); Q = vec.transform(query_texts).tocsr()
    N = C.shape[0]; df = np.bincount(C.indices, minlength=C.shape[1])
    idf = np.log(1 + (N - df + 0.5) / (df + 0.5))
    dl = np.asarray(C.sum(1)).ravel(); rows = np.repeat(np.arange(N), np.diff(C.indptr)); tf = C.data
    W = sp.csr_matrix((tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl[rows] / dl.mean())) * idf[C.indices], C.indices, C.indptr), shape=C.shape)
    Q.data = np.log1p(Q.data)
    return (Q @ W.T).toarray()

fused = model.fuse(scores, bm25(queries, pool), alpha=model.config.fusion_alpha)   # alpha = 0.9
top7 = fused.topk(7, dim=1).indices
```

If a query case can also appear in its own pool, set its score to `-inf` before ranking.

## How it works

1. **Shorten.** Cases longer than 32,000 characters keep 8 evenly spaced blocks of whole sentences
   (start, middle and end).
2. **Chunk.** The case is tokenised and cut into 512-token chunks. Up to 8 chunks, evenly spread and
   including the first and last, are kept.
3. **Encode.** The 10-layer backbone (RMSNorm, RoPE, SwiGLU, multi-head attention, 576 hidden) reads each
   chunk with bidirectional attention. The chunk is mean-pooled, projected to 256 dimensions and
   normalised to unit length.
4. **Case vector.** The mean of the chunk vectors, normalised again.

## Training

| | |
|---|---|
| Data | Phase 7 PCR training set from the CS781 competition: 827 query cases and a pool of 4,320 candidates. The official dev split (118 queries, 1,023 candidates) was used for model selection. |
| Method | LoRMA+ (multiplicative low-rank adaptation, `W = (I + s·B·A)·W0`), rank 16, α 32, on the attention and feed-forward layers. The backbone was frozen, and the projection was trained in full. |
| Loss | InfoNCE (temperature 0.05). Each query's gold case had to beat 3 hard negatives from the BM25 top 30, plus all other cases in the batch. |
| Training input | 3 random chunks per case (8 at inference) |
| Optimiser | AdamW, learning rate 5e-4 adapters / 1e-3 projection, weight decay 0.01, 6% warmup, gradient clip 1.0, batch 4 queries, 2,400 pairs per epoch |
| Epochs | 6, and this checkpoint is from epoch 5 (best dev F1@7) |
| Hardware | One Colab Tesla T4, mixed precision, about 84 minutes |

The fusion weight 0.9 and the maxsim scoring were chosen on dev.

## Verification

This repo was checked against the original training run, on all 118 dev queries and 1,023 candidates:

- **Tokens.** For all 1,141 dev cases, shortening and tokenising give the same token ids as the
  training cache.
- **Scores.** Similarity scores match the run's saved dev score matrices to within 0.0005 (the saved
  scores are fp16).
- **Results.** Dev F1@7 is the same as the run's report: 0.3191 maxsim + BM25, 0.2879 maxsim and 0.2746
  case-vector cosine.

## Limitations

- **Most gold cases are not found.** F1@7 is about 0.30: of 7 suggestions, about 2 are gold cases.
  Treat the output as a starting list for a human to check, not as a complete citation list.
- **Only part of each case is read.** At most 8 × 512 tokens are read, from at most 32,000 characters.
- **Narrow training data.** It was trained on Indian judgments in English, with names partly masked
  (`<NAME>`, `<ORG>`). Other courts and countries are untested.
- **Not legal advice.**

## Licence

These weights are shared with the permission of Exploration Lab, whose [CS-781 Capstone dataset](https://huggingface.co/datasets/Exploration-Lab/CS-781-Capstone) they were trained on. No open-source licence has been chosen yet: for uses beyond research and teaching, or before redistributing the weights, please ask the author first through the Community tab.

## Links

- Base model: https://huggingface.co/akashiitkanpur/indian-legal-lm-58m
- Training code (Phase 7 notebook): https://github.com/akashiitkanpur/cs781-capstone/tree/main/phase7_prior_case_retrieval
- Training data: [`Exploration-Lab/CS-781-Capstone`](https://huggingface.co/datasets/Exploration-Lab/CS-781-Capstone) (gated)
