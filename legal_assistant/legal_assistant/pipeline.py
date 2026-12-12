"""Run the six task models on one judgment and collect the results in one report.

analyze() is a generator: it yields the report after every step, so a page can show the fast results
first and add the slow summary (about 2-3 minutes on a CPU) at the end.
"""
import re
import time
from collections import OrderedDict

ENTITY_NAMES = OrderedDict([
    ("JUDGE", "Judges"), ("COURT", "Courts"), ("APP", "Appellants / petitioners"), ("RESP", "Respondents"),
    ("A.COUNSEL", "Counsel for appellant"), ("R.COUNSEL", "Counsel for respondent"), ("WIT", "Witnesses"),
    ("AUTH", "Authorities"), ("STAT", "Statutes cited"), ("PREC", "Precedents cited"), ("CASENO", "Case numbers"),
    ("DATE", "Dates"),
])

ROLE_NAMES = OrderedDict([
    ("Fact", "Facts"), ("Issue", "Issues"), ("ArgumentPetitioner", "Arguments of petitioner"),
    ("ArgumentRespondent", "Arguments of respondent"), ("Statute", "Statute discussion"),
    ("PrecedentReliedUpon", "Precedents relied upon"), ("PrecedentNotReliedUpon", "Precedents not relied upon"),
    ("PrecedentOverruled", "Precedents overruled"), ("RulingByLowerCourt", "Ruling of lower court"),
    ("RatioOfTheDecision", "Reasoning (ratio)"), ("RulingByPresentCourt", "Ruling of this court"),
    ("Dissent", "Dissent"), ("None", "Other"),
])

STEPS = ["roles", "outcome", "statutes", "entities", "similar", "summary"]
STEP_TITLES = {"roles": "Structure", "outcome": "Outcome", "statutes": "Statutes", "entities": "Entities",
               "similar": "Similar cases", "summary": "Summary"}


def clean_text(text):
    """Only normalise line endings: the models were trained on raw judgment text, and changing the spacing
    changes their input tokens (in a check, collapsing spaces flipped 1 of 5 outcome predictions)."""
    return text.replace("\r\n", "\n").replace("\r", "\n").strip()


def new_report(text):
    return {"text": text, "sentences": [], "roles": [], "role_conf": [], "entities": [], "outcome": None,
            "statutes": None, "similar": None, "summary": None, "timings": {}, "errors": {}, "done": []}


def analyze(text, hub, library=None, steps=STEPS, similar_k=7):
    """Yield (step just finished, report) after each step. Errors in one step don't stop the others."""
    text = clean_text(text)
    rep = new_report(text)
    if not text:
        return
    split = hub.module().split_sentences
    rep["sentences"] = split(text) or [text]
    for step in steps:
        t = time.time()
        try:
            if step == "roles":
                model, tok = hub.get("roles")
                labels, probs = model.predict(rep["sentences"], tok, return_probs=True)
                rep["roles"], rep["role_conf"] = labels, probs.max(-1).values.tolist()
            elif step == "outcome":
                model, tok = hub.get("outcome")
                rep["outcome"] = model.predict(text, tok)
            elif step == "statutes":
                model, tok = hub.get("statutes")
                r = model.predict(text, tok, return_probs=True)
                top = sorted(r["probs"].items(), key=lambda kv: -kv[1])[:10]
                rep["statutes"] = {"predicted": r["statutes"], "top": top}
            elif step == "entities":
                model, tok = hub.get("ner")
                rep["entities"] = model.predict(text, tok)
            elif step == "similar":
                if library is None:
                    raise RuntimeError("the case library has not been built yet (run build_library.py)")
                rep["similar"] = library.search(hub, text, k=similar_k)
            elif step == "summary":
                model, tok = hub.get("summary")
                rep["summary"] = model.summarize(text, tok)
        except Exception as e:                                               # keep going; show the error on the page
            rep["errors"][step] = f"{type(e).__name__}: {e}"
        rep["timings"][step] = round(time.time() - t, 1)
        rep["done"].append(step)
        yield step, rep


def run_all(text, hub, library=None, steps=STEPS):
    rep = None
    for _, rep in analyze(text, hub, library, steps):
        pass
    return rep


# ---------------------------------------------------------------------------- views of a report
def entities_by_type(rep, max_per_type=12):
    out = OrderedDict()
    for lab in ENTITY_NAMES:
        seen = []
        for e in rep["entities"]:
            t = re.sub(r"\s+", " ", e["text"]).strip(" ,.;:")
            if e["label"] == lab and t and t.lower() not in [s.lower() for s in seen]:
                seen.append(t)
        if seen:
            out[lab] = seen[:max_per_type] + ([f"... and {len(seen) - max_per_type} more"] if len(seen) > max_per_type else [])
    return out


def sentences_by_role(rep):
    out = OrderedDict((k, []) for k in ROLE_NAMES)
    for i, (s, r) in enumerate(zip(rep["sentences"], rep["roles"])):
        out.setdefault(r, []).append((i, s))
    return OrderedDict((k, v) for k, v in out.items() if v)


def entity_segments(rep):
    """[(text, label or None)] covering the whole judgment, for highlighting."""
    text, segs, pos = rep["text"], [], 0
    for e in sorted(rep["entities"], key=lambda e: e["start"]):
        if e["start"] < pos:
            continue
        if e["start"] > pos:
            segs.append((text[pos:e["start"]], None))
        segs.append((text[e["start"]:e["end"]], ENTITY_NAMES.get(e["label"], e["label"])))
        pos = e["end"]
    if pos < len(text):
        segs.append((text[pos:], None))
    return segs


def role_segments(rep):
    return [(s + " ", ROLE_NAMES.get(r, r)) for s, r in zip(rep["sentences"], rep["roles"])]


def outcome_text(rep):
    o = rep["outcome"]
    if not o:
        return None
    p = o["prob_accepted"]
    verdict = "accepted (appeal / petition allowed)" if o["label"] == "accepted" else "rejected (appeal / petition dismissed)"
    conf = max(p, 1 - p)
    level = "high" if conf >= 0.8 else "moderate" if conf >= 0.65 else "low"
    return f"Predicted outcome: {verdict}. Probability the appeal is accepted: {p:.0%} ({level} confidence)."
