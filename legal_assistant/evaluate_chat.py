"""How accurate are the chat answers? Fixed questions on dev judgments, scored against facts stated in the
judgment itself (the final "Appeal allowed/dismissed." note, "delivered by <judge>", "<names> for the
appellant", the Act mentioned most often).

Also scores what the page shows without chat (outcome model, entity lists), for comparison.

    python evaluate_chat.py --n 25                      # phi4-mini (local)
    python evaluate_chat.py --n 25 --backend claude     # Claude (needs ANTHROPIC_API_KEY; costs money)
Answers are saved to data/chat_eval_<backend>.json (git-ignored: it holds dataset text) for reading.
"""
import argparse
import json
import os
import re
import time
from collections import Counter

import numpy as np

from legal_assistant import chat as C
from legal_assistant import pipeline as P
from legal_assistant.models import ModelHub

HERE = os.path.dirname(os.path.abspath(__file__))
STOP = {"The", "For", "And", "With", "Appeal", "Appeals", "Civil", "Criminal", "Petition", "Writ", "Court", "High",
        "Judgment", "Order", "Dated", "From", "Reference", "Special", "Leave", "Advocate", "General", "Solicitor",
        "Attorney", "India", "State", "Union", "Respondent", "Respondents", "Appellant", "Appellants", "Nos", "Shri",
        "Mrs", "Miss", "Tax", "Constitution", "January", "February", "March", "April", "June", "July",
        "August", "September", "October", "November", "December", "Form", "Revision", "Misc", "Income", "Supreme", "Bench", "Application", "Case", "Suit", "Under", "Article", "Section"}
ACT_WORDS = {"act", "code", "of", "the", "and", "india", "indian"}

QUESTIONS = {
    "outcome": "Was the appeal (or petition) allowed or dismissed in the end?",
    "judge": "Which judge delivered this judgment?",
    "counsel": "Who appeared as counsel for the appellant?",
    "statute": "Which Act is mainly discussed in this judgment?",
}


# ---------------------------------------------------------------------------- reference answers from the text
def gold_outcome(t):
    m = re.findall(r"\b(?:appeals?|petitions?)\b[^.]{0,60}?\b(allowed|dis\s?missed)\b", t[-500:], re.I)
    return m[-1].lower().replace(" ", "") if m else None


def gold_judge(t):
    m = re.search(r"delivered by\s*:?\s*([A-Z][A-Za-z\.\s]{1,40}?),?\s+(?:C\.\s?J|J)\b", t[:3000])
    if not m:
        return None
    words = [w for w in re.findall(r"[A-Za-z]{3,}", m.group(1)) if w.lower() not in {"the", "hon", "ble", "justice", "mr", "chief"}]
    return words[-1] if words else None


def gold_counsel(t):
    m = re.search(r"for the (?:appellants?|petitioners?)\b", t[:2500], re.I)
    if not m:
        return None
    seg = t[max(0, m.start() - 220):m.start()]
    cut = list(re.finditer(r"\d\)?\.?\s|\.\)\s|for the respondents?\.?\s", seg, re.I))
    if cut:
        seg = seg[cut[-1].end():]
    names = [w for w in re.findall(r"\b[A-Z][a-z]{3,}\b", seg) if w not in STOP]
    return sorted(set(names)) or None


def gold_statute(t):
    acts = re.findall(r"\b((?:[A-Z][a-z]+\s(?:of\s|and\s)?){1,6}(?:Act|Code))\b", t)
    acts = [re.sub(r"^(The|This|Under|Section|Sections|Of|In|And)\s", "", a) for a in acts]
    acts = [a for a in acts if len([w for w in a.lower().split() if w not in ACT_WORDS]) >= 1]
    if not acts:
        return None
    name, n = Counter(acts).most_common(1)[0]
    return name if n >= 2 else None


def act_words(name):
    return [w for w in name.lower().split() if w not in ACT_WORDS]


# ---------------------------------------------------------------------------- scoring an answer
def says_outcome(ans):
    m = re.search(r"\b(allow\w*|accept\w*|dismiss\w*|reject\w*)", ans, re.I)
    if not m:
        return None
    return "allowed" if m.group(1).lower().startswith(("allow", "accept")) else "dismissed"


def score(kind, gold, ans):
    a = ans.lower()
    if kind == "outcome":
        return says_outcome(ans) == gold
    if kind == "judge":
        return re.search(rf"\b{re.escape(gold.lower())}\b", a) is not None
    if kind == "counsel":
        return any(re.search(rf"\b{re.escape(g.lower())}\b", a) for g in gold)
    if kind == "statute":
        return all(w in a for w in act_words(gold))


def page_answer(kind, rep):
    """What the page shows without chat, as text."""
    ents = P.entities_by_type(rep, max_per_type=50)
    if kind == "outcome":
        return rep["outcome"]["label"].replace("accepted", "allowed").replace("rejected", "dismissed") if rep["outcome"] else ""
    if kind == "judge":
        return "; ".join(ents.get("JUDGE", []))
    if kind == "counsel":
        return "; ".join(ents.get("A.COUNSEL", []))
    if kind == "statute":
        return "; ".join(ents.get("STAT", []))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=25)
    ap.add_argument("--backend", default="phi4", choices=["phi4", "claude"])
    a = ap.parse_args()
    docs = json.load(open(os.path.join(HERE, "data", "p6_dev.json"), encoding="utf-8"))
    cands = []
    for d in docs:
        t = d["document"]
        if not 4000 <= len(t) <= 60000:
            continue
        g = {"outcome": gold_outcome(t), "judge": gold_judge(t), "counsel": gold_counsel(t), "statute": gold_statute(t)}
        if g["outcome"] and sum(v is not None for v in g.values()) >= 3:
            cands.append((d, g))
    pick = [cands[i] for i in np.linspace(0, len(cands) - 1, min(a.n, len(cands))).round().astype(int)]
    print(f"[chat-eval] {len(cands)} dev judgments have reference answers; using {len(pick)} spread over them", flush=True)
    hub = ModelHub()
    backend = C.ClaudeChat() if a.backend == "claude" else C.OllamaChat()
    rows, t0 = [], time.time()
    for k, (d, g) in enumerate(pick):
        rep = P.run_all(d["document"], hub, None, steps=["roles", "outcome", "statutes", "entities"])
        for kind, q in QUESTIONS.items():
            if g[kind] is None:
                continue
            t = time.time()
            ans = "".join(C.answer(backend, rep, [], q))
            rows.append({"doc": d["id"], "kind": kind, "gold": g[kind], "question": q, "answer": ans,
                         "chat_ok": bool(score(kind, g[kind], ans)), "secs": round(time.time() - t, 1),
                         "page": page_answer(kind, rep), "page_ok": bool(score(kind, g[kind], page_answer(kind, rep)))})
        done = rows[-len([v for v in g.values() if v is not None]):]
        print(f"  {k + 1}/{len(pick)} doc {d['id']}: " + ", ".join(f"{r['kind']} {'ok' if r['chat_ok'] else 'WRONG'}" for r in done) +
              f"  ({(time.time() - t0) / 60:.0f} min)", flush=True)
    out = os.path.join(HERE, "data", f"chat_eval_{a.backend}.json")
    json.dump(rows, open(out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"\n[chat-eval] {a.backend}: accuracy per question (chat vs what the page shows without chat)")
    for kind in QUESTIONS:
        r = [x for x in rows if x["kind"] == kind]
        if r:
            print(f"  {kind:8s} n={len(r):2d}  chat {np.mean([x['chat_ok'] for x in r]):.0%}  page {np.mean([x['page_ok'] for x in r]):.0%}"
                  f"  ({np.mean([x['secs'] for x in r]):.0f}s per answer)")
    print(f"  all      n={len(rows)}  chat {np.mean([x['chat_ok'] for x in rows]):.0%}  page {np.mean([x['page_ok'] for x in rows]):.0%}")
    print(f"answers saved to {out}")


if __name__ == "__main__":
    main()
