"""Case library for similar-case search (Phase 7 model + BM25, fused as in the submitted system).

build(): encode a pool of judgments once and save it to data/. search(): score a new judgment against it.
The library holds dataset text, so data/ is git-ignored.
"""
import gzip
import json
import os
import pickle
import time

import numpy as np
import scipy.sparse as sp
import torch
from sklearn.feature_extraction.text import CountVectorizer

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(HERE, "data")


def read_json(path, piece=1 << 24):
    """json.load in 16 MB reads (one large read() fails on Google Drive with Errno 22)."""
    parts = []
    with open(path, "rb") as f:
        while True:
            b = f.read(piece)
            if not b:
                break
            parts.append(b)
    return json.loads(b"".join(parts).decode("utf-8"))


class BM25:
    """BM25 exactly as in the Phase 7 model card (k1 1.2, b 0.75, log-scaled query counts)."""

    def __init__(self, texts, k1=1.2, b=0.75):
        self.vec = CountVectorizer(lowercase=True, token_pattern=r"(?u)\b\w\w+\b", stop_words="english",
                                   max_df=0.9, dtype=np.float32)
        C = self.vec.fit_transform(texts).tocsr()
        N = C.shape[0]
        df = np.bincount(C.indices, minlength=C.shape[1])
        idf = np.log(1 + (N - df + 0.5) / (df + 0.5))
        dl = np.asarray(C.sum(1)).ravel()
        rows = np.repeat(np.arange(N), np.diff(C.indptr))
        tf = C.data
        w = tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl[rows] / dl.mean())) * idf[C.indices]
        self.W = sp.csr_matrix((w, C.indices, C.indptr), shape=C.shape)

    def scores(self, queries):
        Q = self.vec.transform(queries).tocsr()
        Q.data = np.log1p(Q.data)
        return (Q @ self.W.T).toarray()


def pool_path(name, ext):
    return os.path.join(DATA, f"library_{name}.{ext}")


def build(hub, pool_json, name="dev", batch_size=8, log_every=50):
    """Encode every case in a Phase 7 candidate file ({id: {"text": [sentences]}}) and save the library."""
    os.makedirs(DATA, exist_ok=True)
    raw = read_json(pool_json)
    ids = list(raw)
    sents = [[s for s in raw[i]["text"] if str(s).strip()] for i in ids]
    model, tok = hub.get("retrieval")
    t0, chunks = time.time(), []
    for n, s in enumerate(sents):
        chunks.append(model.case_chunks(s, tok))
    print(f"[library] chunked {len(ids)} cases in {time.time() - t0:.0f}s", flush=True)
    enc = {"doc": [], "chunks": [], "chunk_mask": []}
    K = model.config.max_chunks
    for a in range(0, len(chunks), batch_size):
        e = model.encode_chunks(chunks[a:a + batch_size], batch_size)
        pad = K - e["chunks"].shape[1]
        enc["doc"].append(e["doc"])
        enc["chunks"].append(torch.nn.functional.pad(e["chunks"], (0, 0, 0, pad)))
        enc["chunk_mask"].append(torch.nn.functional.pad(e["chunk_mask"], (0, pad)))
        done = a + len(chunks[a:a + batch_size])
        if done // log_every != a // log_every or done == len(chunks):
            el = time.time() - t0
            print(f"[library] encoded {done}/{len(chunks)}  {el / 60:.1f} min, about "
                  f"{el / done * (len(chunks) - done) / 60:.0f} min left", flush=True)
    enc = {k: torch.cat(v) for k, v in enc.items()}
    enc["chunks"] = enc["chunks"].half()                                    # halves the file; scores change < 1e-3
    torch.save({"ids": ids, **enc}, pool_path(name, "pt"))
    texts = ["\n".join(s) for s in sents]
    with open(pool_path(name, "bm25.pkl"), "wb") as f:
        pickle.dump(BM25(texts), f)
    with gzip.open(pool_path(name, "texts.json.gz"), "wt", encoding="utf-8") as f:
        json.dump(dict(zip(ids, texts)), f)
    print(f"[library] saved {len(ids)} cases to {DATA} in {(time.time() - t0) / 60:.1f} min", flush=True)


class CaseLibrary:
    def __init__(self, name="dev"):
        if not os.path.exists(pool_path(name, "pt")):
            raise FileNotFoundError(f"No case library yet. Build it with: python build_library.py  ({pool_path(name, 'pt')})")
        d = torch.load(pool_path(name, "pt"))
        self.ids = d["ids"]
        self.enc = {"doc": d["doc"].float(), "chunks": d["chunks"].float(), "chunk_mask": d["chunk_mask"]}
        with open(pool_path(name, "bm25.pkl"), "rb") as f:
            self.bm25 = pickle.load(f)
        with gzip.open(pool_path(name, "texts.json.gz"), "rt", encoding="utf-8") as f:
            self.texts = json.load(f)

    def __len__(self):
        return len(self.ids)

    def search(self, hub, text, k=7, exclude=None):
        """Similar cases for one judgment -> [{"id", "score", "dense", "snippet"}], best first."""
        model, tok = hub.get("retrieval")
        q = model.encode([text], tok)
        dense = model.similarity(q, self.enc, kind="maxsim")
        lex = torch.as_tensor(self.bm25.scores([text]), dtype=torch.float32)
        fused = model.fuse(dense, lex, alpha=model.config.fusion_alpha)[0]
        if exclude:
            for j, cid in enumerate(self.ids):
                if cid in exclude:
                    fused[j] = float("-inf")
        top = fused.topk(min(k, len(self.ids))).indices.tolist()
        return [{"id": self.ids[j], "score": float(fused[j]), "dense": float(dense[0, j]),
                 "snippet": snippet(self.texts[self.ids[j]])} for j in top]

    def keyword_search(self, query, k=5):
        """Plain BM25 over the library for a short question (used by the chat for topic searches)."""
        s = self.bm25.scores([query])[0]
        top = np.argsort(-s)[:k]
        return [{"id": self.ids[j], "score": float(s[j]), "snippet": snippet(self.texts[self.ids[j]])}
                for j in top if s[j] > 0]


def snippet(text, n=400):
    """First substantive lines of a case (skips a short 'NAME, J.' header line)."""
    lines = [l.strip() for l in text.split("\n") if len(l.strip()) > 40]
    s = " ".join(lines)[:n]
    return s + ("..." if len(s) == n else "")
