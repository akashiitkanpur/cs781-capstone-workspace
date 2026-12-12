"""End-to-end check of the assistant on dev data it was not trained on.

Runs the assistant's own pipeline (text cleaning, model calls, case library) and compares with the same
models called directly on the raw dev text, and with the models' known dev scores.

    python evaluate.py              # outcome 100 cases, statutes 100 cases, all similar-case queries
    python evaluate.py --n 20       # quicker
"""
import argparse
import os
import time

import numpy as np
from sklearn.metrics import f1_score

from legal_assistant import pipeline as P
from legal_assistant.library import CaseLibrary, read_json
from legal_assistant.models import ModelHub

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXP = os.path.join(ROOT, "experiments")


def as_text(t):
    return "\n".join(map(str, t)) if isinstance(t, list) else str(t)


def spread(n_total, n):
    return np.linspace(0, n_total - 1, min(n, n_total)).round().astype(int)


def check_outcome(hub, n):
    raw = read_json(os.path.join(EXP, "cs781_phase4/data/Phase_4_CJPE/Train/dev.json"))
    seen, dev = set(), []
    for r in raw:
        if str(r["id"]) not in seen:
            seen.add(str(r["id"])); dev.append((as_text(r["text"]), int(r["label"])))
    pick = spread(len(dev), n)
    model, tok = hub.get("outcome")
    t0 = time.time()
    via_app = [P.run_all(dev[i][0], hub, steps=["outcome"])["outcome"]["label_id"] for i in pick]
    secs = time.time() - t0
    direct = [o["label_id"] for o in model.predict([dev[i][0] for i in pick], tok)]
    gold = [dev[i][1] for i in pick]
    f = lambda p: f1_score(gold, p, average="macro")
    agree = np.mean(np.array(via_app) == np.array(direct))
    print(f"[outcome] {len(pick)} dev cases, {secs / len(pick):.1f}s each | assistant macro-F1 {f(via_app):.4f}, "
          f"model on raw text {f(direct):.4f} | same decision {agree:.1%}")
    return agree


def check_statutes(hub, n):
    data = read_json(os.path.join(EXP, "cs781_phase5/data/Phase_5_LSI/Train/dev.json"))
    pick = spread(len(data), n)
    model, tok = hub.get("statutes")
    labels = [int(model.config.id2label[i]) for i in range(model.config.num_labels)]
    def onehot(ids):
        v = np.zeros(len(labels), int)
        for x in ids:
            if int(x) in labels:
                v[labels.index(int(x))] = 1
        return v
    t0 = time.time()
    via_app = [P.run_all(as_text(data[i]["text"]), hub, steps=["statutes"])["statutes"]["predicted"] for i in pick]
    secs = time.time() - t0
    direct = model.predict([as_text(data[i]["text"]) for i in pick], tok)
    G = np.stack([onehot(data[i]["labels"]) for i in pick])
    A, D = np.stack([onehot(p) for p in via_app]), np.stack([onehot(p) for p in direct])
    mi = lambda X: f1_score(G, X, average="micro", zero_division=0)
    same = np.mean([sorted(a) == sorted(d) for a, d in zip(via_app, direct)])
    print(f"[statutes] {len(pick)} dev cases, {secs / len(pick):.1f}s each | assistant micro-F1 {mi(A):.4f}, "
          f"model on raw text {mi(D):.4f} | identical statute lists {same:.1%}")
    return same


def check_similar(hub, n):
    lib = CaseLibrary("dev")
    q_raw = read_json(os.path.join(EXP, "cs781_phase7/data/Phase_7_PCR/Dev/dev.json"))
    g_key = next(k for k in ["relevant_candidates", "relevant", "relevant_cases", "gold", "labels", "citations"]
                 if k in next(iter(q_raw.values())))
    items = list(q_raw.items())
    items = [items[i] for i in spread(len(items), n)] if n else items
    tp = n_pred = n_gold = 0
    t0 = time.time()
    for qid, v in items:
        text = "\n".join(str(s) for s in v["text"] if str(s).strip())
        rep = P.run_all(text, hub, lib, steps=["similar"])
        got = {c["id"] for c in rep["similar"] if c["id"] != qid}
        if len(got) < 7:                                                     # query was in the pool: take one more
            got = {c["id"] for c in lib.search(hub, text, k=8, exclude={qid})}
        gold = set(map(str, v[g_key]))
        tp += len(got & gold); n_pred += len(got); n_gold += len(gold)
    p, r = tp / max(n_pred, 1), tp / max(n_gold, 1)
    f = 2 * p * r / max(p + r, 1e-9)
    print(f"[similar] {len(items)} dev queries vs the {len(lib)}-case library, {(time.time() - t0) / len(items):.1f}s each | "
          f"F1@7 {f:.4f} (P {p:.4f}, R {r:.4f}); the model's dev score with BM25 fusion was 0.319")
    return f


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100, help="cases per check (similar-case search: 0 = all queries)")
    ap.add_argument("--only", nargs="*", default=["outcome", "statutes", "similar"])
    a = ap.parse_args()
    hub = ModelHub()
    if "outcome" in a.only:
        check_outcome(hub, a.n)
    if "statutes" in a.only:
        check_statutes(hub, a.n)
    if "similar" in a.only:
        check_similar(hub, 0 if a.n >= 100 else a.n)
