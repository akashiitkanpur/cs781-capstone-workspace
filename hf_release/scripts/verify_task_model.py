"""Check a packaged task model against the original run's saved dev predictions.

Usage:
    python verify_task_model.py <phase> <repo_dir> [--limit N]
The original runs used fp16 autocast on a T4; this check runs fp32 on CPU, so tiny differences are expected.
"""

import argparse
import json
import os
import time

import numpy as np
import torch
from sklearn.metrics import precision_recall_fscore_support
from transformers import AutoModel, AutoTokenizer

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))


def load_json(p):
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


def macro(gold, pred):
    p, r, f, _ = precision_recall_fscore_support(gold, pred, average="macro", labels=[0, 1], zero_division=0)
    return f, p, r


def verify_p4(model, tok, limit):
    raw = load_json(os.path.join(ROOT, "experiments/cs781_phase4/data/Phase_4_CJPE/Train/dev.json"))
    seen, dev = set(), []
    for r in raw:                                     # same de-duplication as training (first id kept)
        if str(r["id"]) not in seen:
            seen.add(str(r["id"]))
            text = r["text"] if isinstance(r["text"], str) else "\n".join(r["text"])
            dev.append((text, int(r["label"])))
    ref = load_json(os.path.join(ROOT, "experiments/cs781_phase4/runs/F1_mha_full_v1/dev_predictions.json"))
    assert len(ref["gold"]) == len(dev) and ref["gold"] == [y for _, y in dev], "dev set order differs from the run"
    n = len(dev) if limit is None else limit
    t0 = time.time()
    out = model.predict([t for t, _ in dev[:n]], tok, batch_size=4)
    secs = time.time() - t0
    prob = np.array([o["prob_accepted"] for o in out])
    ref_prob = np.array(ref["prob1"][:n])
    gold = np.array(ref["gold"][:n])
    thr = model.config.decision_threshold
    diff = np.abs(prob - ref_prob)
    flips = int(((prob >= thr) != (ref_prob >= thr)).sum())
    print(f"[p4] {n} dev cases in {secs / 60:.1f} min | prob diff vs original: max {diff.max():.4f}, mean {diff.mean():.5f}"
          f" | decisions that flip at thr {thr}: {flips}")
    for name, p in (("original run", ref_prob), ("released model", prob)):
        f, pr, rc = macro(gold, (p >= thr).astype(int))
        print(f"     {name:15s} macro-F1 {f:.4f}  P {pr:.4f}  R {rc:.4f}")
    return flips <= max(1, n // 200) and diff.max() < 0.05


def strict_f1(gold_by_doc, pred_by_doc, labels):
    """Codabench L-NER rule: a span counts only if start, end and label all match; macro over labels."""
    import collections
    tp, fp, fn = collections.Counter(), collections.Counter(), collections.Counter()
    for d, gold in gold_by_doc.items():
        g = {(int(a[0]), int(a[1]), a[2]) for a in gold}
        p = {(int(a[0]), int(a[1]), a[2]) for a in pred_by_doc.get(d, [])}
        for x in g & p: tp[x[2]] += 1
        for x in p - g: fp[x[2]] += 1
        for x in g - p: fn[x[2]] += 1
    f1s = []
    for lab in labels:
        P = tp[lab] / (tp[lab] + fp[lab]) if tp[lab] + fp[lab] else 0.0
        R = tp[lab] / (tp[lab] + fn[lab]) if tp[lab] + fn[lab] else 0.0
        f1s.append(2 * P * R / (P + R) if P + R else 0.0)
    return float(np.mean(f1s))


def verify_p2(model, tok, limit):
    import pickle
    p2 = os.path.join(ROOT, "experiments/cs781_phase2")
    data = load_json(os.path.join(p2, "data/phase2_merged.json"))
    texts = {**data["train_texts"], **data["test_texts"]}
    # 1) token ids = the training cache (split_punct pre-tokenizer), for all train + test documents
    with open(os.path.join(p2, "cache/tokenized_1c7baa0242.pkl"), "rb") as fh:
        cache = pickle.load(fh)
    bad_ids = bad_off = 0
    for d, v in cache.items():
        ids, start, end, core = model.token_spans(texts[d], tok)
        bad_ids += list(ids) != v["ids"].tolist()
        bad_off += (start, end, core) != (v["tok_start"].tolist(), v["tok_end"].tolist(), v["tok_core"].tolist())
    print(f"[p2] tokenizer: {len(cache) - bad_ids}/{len(cache)} documents with identical ids, "
          f"{len(cache) - bad_off}/{len(cache)} with identical character offsets")
    # 2) dev spans vs the run's dev_predictions.json
    dev = load_json(os.path.join(p2, "cache/split.json"))["dev"][:limit]
    ref = load_json(os.path.join(p2, "runs/S4_mha_lorma_v1/dev_predictions.json"))
    t0 = time.time()
    out = model.predict([data["train_texts"][d] for d in dev], tok)
    pred = {d: [[o["start"], o["end"], o["label"]] for o in spans] for d, spans in zip(dev, out)}
    secs = time.time() - t0
    same = sum(len({tuple(x) for x in pred[d]} & {tuple(x[:3]) for x in ref[d]}) for d in dev)
    n_new, n_ref = sum(len(pred[d]) for d in dev), sum(len(ref[d]) for d in dev)
    gold = {d: [a[:3] for a in data["train_golds"][d]] for d in dev}
    labels = data["labels"]
    f_ref, f_new = strict_f1(gold, {d: [x[:3] for x in ref[d]] for d in dev}, labels), strict_f1(gold, pred, labels)
    print(f"[p2] {len(dev)} dev documents in {secs / 60:.1f} min | spans: released {n_new}, original {n_ref}, identical {same}")
    print(f"     strict macro-F1: original run {f_ref:.4f} | released model {f_new:.4f}")
    return bad_ids == 0 and bad_off == 0 and same >= 0.99 * max(n_new, n_ref) and abs(f_new - f_ref) < 0.005


def verify_p3(model, tok, limit):
    import pickle
    p3 = os.path.join(ROOT, "experiments/cs781_phase3")
    to_list = lambda d: [{"id": k, **v} if isinstance(v, dict) else {"id": k, "text": v} for k, v in d.items()] \
        if isinstance(d, dict) else d
    docs = [(dom, to_list(load_json(os.path.join(p3, f"data/Phase_3_RR/Train/{dom}_dev.json")))) for dom in ("CL", "IT")]
    with open(os.path.join(p3, "cache/tokenized.pkl"), "rb") as fh:
        cache = pickle.load(fh)
    bad = sum(sum(model_ids != list(c) for model_ids, c in zip([tok(s, add_special_tokens=False)["input_ids"] for s in d["text"]], cd))
              for dom, ds in docs for d, cd in zip(ds, cache[(dom, "dev")]))
    n_sent = sum(len(d["text"]) for _, ds in docs for d in ds)
    print(f"[p3] tokenizer: {n_sent - bad}/{n_sent} dev sentences with identical ids")
    ref = load_json(os.path.join(p3, "runs/E2_mha_lorma_v1/dev_predictions.json"))
    label2id = model.config.label2id
    flat = [d for _, ds in docs for d in ds][:limit]
    t0 = time.time()
    out = model.predict([d["text"] for d in flat], tok)
    secs = time.time() - t0
    pred = [label2id[l] for labs in out for l in labs]
    gold = [label2id[l] for d in flat for l in d["labels"]]
    n = len(pred)
    assert gold == ref["gold"][:n], "dev sentence order differs from the run"
    agree = float(np.mean(np.array(pred) == np.array(ref["pred"][:n])))
    f = lambda p: precision_recall_fscore_support(gold, p, average="macro", zero_division=0)[2]
    print(f"[p3] {n} dev sentences in {secs / 60:.1f} min | same label as the original run: {100 * agree:.2f}%")
    print(f"     macro-F1: original run {f(ref['pred'][:n]):.4f} | released model {f(pred):.4f}")
    return bad == 0 and agree >= 0.995


def verify_p7(model, tok, limit):
    p7 = os.path.join(ROOT, "experiments/cs781_phase7")
    run = os.path.join(p7, "runs/R2_mha_lorma_v1")
    sents = lambda t: [str(x) for x in t if str(x).strip()] if isinstance(t, list) else \
        [x for x in str(t).split("\n") if x.strip()]
    q_raw = load_json(os.path.join(p7, "data/Phase_7_PCR/Dev/dev.json"))
    c_raw = load_json(os.path.join(p7, "data/Phase_7_PCR/Dev/dev_candidates.json"))
    g_key = next(k for k in ["relevant_candidates", "relevant", "relevant_cases", "gold", "labels", "citations"]
                 if k in next(iter(q_raw.values())))
    Q = [{"id": k, "sents": sents(v["text"]), "gold": set(map(str, v[g_key]))} for k, v in q_raw.items()]
    C = [{"id": k, "sents": sents(v["text"])} for k, v in c_raw.items()]
    load = lambda n: (lambda z: [z["flat"][z["offsets"][i]:z["offsets"][i + 1]] for i in range(len(z["offsets"]) - 1)])(
        np.load(os.path.join(p7, f"cache/tokens_{n}.npz")))
    q_tok, c_tok = load("dev_q_53c7e6f0cb"), load("dev_c_dd764ce13c")
    assert len(q_tok) == len(Q) and len(c_tok) == len(C)
    # 1) tokenizer: shorten + encode = the training cache
    bad = sum(tok(model.shorten(x["sents"]), add_special_tokens=False)["input_ids"] != t.tolist()
              for x, t in zip(Q + C, q_tok + c_tok))
    print(f"[p7] tokenizer: {len(Q) + len(C) - bad}/{len(Q) + len(C)} dev cases with identical ids")
    # 2) scores vs the run's saved dev score matrices
    nq = len(Q) if limit is None else limit
    nc = len(C) if limit is None else min(len(C), 8 * limit)
    t0 = time.time()
    qe = model.encode_chunks([model.chunks_of_ids(t.astype(np.int64).tolist()) for t in q_tok[:nq]])
    ce = model.encode_chunks([model.chunks_of_ids(t.astype(np.int64).tolist()) for t in c_tok[:nc]])
    secs = time.time() - t0
    pool_idx = {x["id"]: j for j, x in enumerate(C)}
    def mask_self(S):
        S = S.copy()
        for i, x in enumerate(Q[:nq]):
            if x["id"] in pool_idx and pool_idx[x["id"]] < nc:
                S[i, pool_idx[x["id"]]] = -np.inf
        return S
    ok = True
    scores = {}
    for kind in ("doc", "maxsim"):
        S = mask_self(model.similarity(qe, ce, kind).numpy())
        ref = np.load(os.path.join(run, f"dev_scores_{kind}.npy")).astype(np.float32)[:nq, :nc]
        fin = np.isfinite(ref)
        diff = np.abs(S[fin] - ref[fin])
        print(f"[p7] {kind:6s} scores vs original (fp16): max diff {diff.max():.4f}, mean {diff.mean():.5f}")
        ok &= bool(diff.max() < 0.02) and bool((np.isfinite(S) == fin).all())
        scores[kind] = (S, ref)
    print(f"[p7] encoded {nq} queries + {nc} candidates in {secs / 60:.1f} min")
    if limit is None:
        gold = [{pool_idx[g] for g in x["gold"] if g in pool_idx} for x in Q]
        total = sum(len(x["gold"]) for x in Q)
        def f1_at7(S):
            top = np.argsort(-S, axis=1)[:, :7]
            hits = sum(len(set(t.tolist()) & g) for t, g in zip(top, gold))
            p, r = hits / (7 * len(Q)), hits / total
            return 2 * p * r / (p + r)
        bm25 = mask_self(np.load(os.path.join(p7, "cache/bm25_dev_81cc8b17e9.npy")))
        a = model.config.fusion_alpha
        rep = load_json(os.path.join(run, "dev_report.json"))
        for name, fn in (("doc", lambda S: S), ("maxsim", lambda S: S),
                         (f"maxsim+bm25 (alpha {a})", lambda S: model.fuse(S, bm25, a).numpy())):
            kind = name.split("+")[0].split()[0]
            S, ref = scores[kind]
            print(f"     F1@7 {name:22s} original {f1_at7(fn(ref)):.4f} | released {f1_at7(fn(S)):.4f}")
        print(f"     (dev_report.json: chosen {rep['chosen']['mode']} F1@7 {rep['dev_f1']:.4f})")
    return ok and bad == 0


def read_json(path):
    parts = []
    with open(path, "rb") as f:                       # pieces: one huge read() on Google Drive fails
        while True:
            b = f.read(1 << 24)
            if not b:
                break
            parts.append(b)
    return json.loads(b"".join(parts).decode("utf-8"))


def verify_p5(model, tok, limit):
    """Dev has 10,181 cases (hours on CPU): checks an evenly spread sample (default 1,000, --limit to change)."""
    p5 = os.path.join(ROOT, "experiments/cs781_phase5")
    run = os.path.join(p5, "runs/E3_mla_partial_v1")
    data = read_json(os.path.join(p5, "data/Phase_5_LSI/Train/dev.json"))
    if isinstance(data, dict):
        data = [{"id": k, **v} if isinstance(v, dict) else {"id": k, "text": v} for k, v in data.items()]
    t_k = next(k for k in ("text", "document", "doc") if k in data[0])
    l_k = next(k for k in ("labels", "label", "statutes", "statute_ids") if k in data[0])
    texts = ["\n".join(map(str, r[t_k])) if isinstance(r[t_k], list) else str(r[t_k]) for r in data]
    z = np.load(os.path.join(p5, "cache/tokens_dev_ba80d25355.npz"))
    flat, off = z["flat"], z["offsets"]
    cached = [flat[off[i]:off[i + 1]] for i in range(len(off) - 1)]
    ref = np.load(os.path.join(run, "dev_probs.npy"))
    assert len(texts) == len(cached) == len(ref)
    n = limit or 1000
    pick = np.linspace(0, len(texts) - 1, n).round().astype(int)
    bad = sum(tok(model.shorten(texts[i]), add_special_tokens=False)["input_ids"] != cached[i].tolist() for i in pick)
    print(f"[p5] tokenizer: {n - bad}/{n} sampled dev cases with identical ids")
    t0 = time.time()
    probs = model.predict_proba([model.case_chunks(texts[i], tok) for i in pick]).numpy()
    secs = time.time() - t0
    diff = np.abs(probs - ref[pick])
    cfg = model.config
    th = np.array([cfg.thresholds[cfg.id2label[j]] for j in range(cfg.num_labels)])
    def decide(p):
        pred = p >= th[None]
        if cfg.top1:
            empty = ~pred.any(1)
            pred[empty, p[empty].argmax(1)] = True
        return pred
    a, b = decide(probs), decide(ref[pick])
    col = {int(cfg.id2label[j]): j for j in range(cfg.num_labels)}
    y = np.zeros_like(a)
    for r, i in enumerate(pick):
        for l in data[i][l_k]:
            if int(l) in col:
                y[r, col[int(l)]] = True
    def f1(pred):
        tp, fp, fn = (pred & y).sum(0), (pred & ~y).sum(0), (~pred & y).sum(0)
        micro = 2 * tp.sum() / max(1, 2 * tp.sum() + fp.sum() + fn.sum())
        present = y.sum(0) > 0
        macro = (2 * tp / np.maximum(1, 2 * tp + fp + fn))[present].mean()
        return macro, micro
    print(f"[p5] {n} dev cases in {secs / 60:.1f} min | prob diff vs original: max {diff.max():.4f}, mean {diff.mean():.6f}"
          f" | statute decisions that flip: {int((a != b).sum())} of {a.size}")
    for name, p in (("original run", b), ("released model", a)):
        print(f"     {name:15s} macro-F1 {f1(p)[0]:.4f}  micro-F1 {f1(p)[1]:.4f}  (on this sample)")
    return bad == 0 and diff.max() < 0.05 and (a != b).sum() <= max(2, a.size // 10000)


def verify_p6(model, tok, limit):
    import pickle
    from rouge_score import rouge_scorer
    p6 = os.path.join(ROOT, "experiments/cs781_phase6")
    run = os.path.join(p6, "runs/S3_mla_houlsby_map_reduce_fast")
    raw = read_json(os.path.join(p6, "data/Phase_6_Summ/Train/train.json"))
    if isinstance(raw, dict):
        raw = [dict(v, id=k) if isinstance(v, dict) else dict(id=k, document=v) for k, v in raw.items()]
    as_text = lambda x: " ".join(map(str, x)) if isinstance(x, list) else ("" if x is None else str(x))
    docs = {str(r["id"]): as_text(next(r[k] for k in ("document", "text", "judgment", "doc") if k in r)) for r in raw}
    refs = {str(r["id"]): as_text(next((r[k] for k in ("summary", "reference", "abstract") if k in r), "")) for r in raw}
    ref_pred = load_json(os.path.join(run, "dev_predictions.json"))
    ids = list(ref_pred)[:limit]
    with open(os.path.join(p6, "cache/docs_c39e1ef402.pkl"), "rb") as f:
        cache, _ = pickle.load(f)
    # 1) sentence split + tokens + importance order = the training cache
    recs, bad_ids, bad_order = {}, 0, 0
    for d in ids:
        r = recs[d] = model.doc_record(docs[d], tok)
        c = cache[d]
        bad_ids += not (np.array_equal(r["ids"], c["ids"].astype(np.int64)) and np.array_equal(r["off"], c["off"]))
        bad_order += not np.array_equal(r["order"], c["order"])
    print(f"[p6] {len(ids) - bad_ids}/{len(ids)} dev documents with identical sentences and tokens, "
          f"{len(ids) - bad_order}/{len(ids)} with identical sentence ranking")
    # 2) summaries vs the run's dev_predictions.json
    t0 = time.time()
    out = {d: model.summarize_record(recs[d], tok) for d in ids}
    secs = time.time() - t0
    same = sum(out[d] == ref_pred[d] for d in ids)
    sc = rouge_scorer.RougeScorer(["rouge1", "rougeL"], use_stemmer=True)
    agree = np.mean([sc.score(ref_pred[d], out[d])["rougeL"].fmeasure for d in ids])
    m = lambda P: [np.mean([sc.score(refs[d], P[d])[k].fmeasure for d in ids]) for k in ("rouge1", "rougeL")]
    print(f"[p6] {len(ids)} dev summaries in {secs / 60:.1f} min | identical to the original: {same}/{len(ids)} | "
          f"ROUGE-L between released and original summaries: {agree:.3f}")
    for name, P in (("original run", ref_pred), ("released model", out)):
        r1, rl = m(P)
        print(f"     {name:15s} ROUGE-1 {r1:.4f}  ROUGE-L {rl:.4f}  (vs reference summaries)")
    return bad_ids == 0 and bad_order == 0 and same >= 0.5 * len(ids)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("phase")
    ap.add_argument("repo")
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    torch.set_num_threads(os.cpu_count())
    tok = AutoTokenizer.from_pretrained(a.repo)
    model = AutoModel.from_pretrained(a.repo, trust_remote_code=True, dtype=torch.float32).eval()
    ok = {"p2": verify_p2, "p3": verify_p3, "p4": verify_p4, "p5": verify_p5, "p6": verify_p6, "p7": verify_p7}[a.phase](model, tok, a.limit)
    print("PASS" if ok else "FAIL")
