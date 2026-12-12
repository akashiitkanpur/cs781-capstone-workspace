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


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("phase")
    ap.add_argument("repo")
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    torch.set_num_threads(os.cpu_count())
    tok = AutoTokenizer.from_pretrained(a.repo)
    model = AutoModel.from_pretrained(a.repo, trust_remote_code=True, dtype=torch.float32).eval()
    ok = {"p4": verify_p4}[a.phase](model, tok, a.limit)
    print("PASS" if ok else "FAIL")
