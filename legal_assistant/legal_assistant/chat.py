"""Chat about an analysed judgment, with a local model (phi4-mini via Ollama) or Claude (Anthropic API).

The chat model gets the report from the six task models plus judgment text:
- Claude: the whole judgment (it has a 1M-token context) in a cached system prompt.
- phi4-mini: the sentences most related to each question (a CPU reads long prompts slowly).
Questions about similar / earlier cases also run the case-library search.
"""
import os
import re
import shutil
import subprocess
import time

import numpy as np
import requests
from sklearn.feature_extraction.text import TfidfVectorizer

from .pipeline import ENTITY_NAMES, ROLE_NAMES, entities_by_type, outcome_text

INSTRUCTIONS = """You are a legal research assistant for Indian court judgments. You help the user understand ONE judgment.

How to answer:
- Answer from the judgment text given to you. Say where the answer comes from (for example "in the facts", "in the court's reasoning", "in the final order").
- If the judgment does not say something, say so plainly. Never invent facts, names, sections, dates or case citations.
- The "Automatic analysis" was produced by small task models and can be wrong. The outcome is a model prediction from the text; if the judgment's own final order states the result, trust the judgment and point out any disagreement.
- Statute IDs (like "#17") are anonymous labels from the training dataset, not section numbers. Prefer the statutes named in the text.
- Keep answers clear and reasonably short, in plain English. Use bullet points for lists.
- You are not a lawyer and this is not legal advice; mention that only if the user asks for advice on their own situation."""

SIMILAR_RX = re.compile(r"\b(similar|precedent|prior case|earlier case|other case|related case|comparable|like this|cases? (on|about|where|involving))\b", re.I)


# ---------------------------------------------------------------------------- context from a report
def analysis_text(rep, max_sents_per_role=3):
    lines = ["Automatic analysis (from the six task models):"]
    o = outcome_text(rep)
    if o:
        lines.append("- " + o)
    ents = entities_by_type(rep, max_per_type=8)
    for lab, vals in ents.items():
        lines.append(f"- {ENTITY_NAMES[lab]}: " + "; ".join(vals))
    st = rep.get("statutes")
    if st:
        top = ", ".join(f"#{i} ({p:.0%})" for i, p in st["top"][:5])
        lines.append(f"- Statute model, most likely anonymous statute IDs: {top}")
    if rep["roles"]:
        counts = {}
        for r in rep["roles"]:
            counts[r] = counts.get(r, 0) + 1
        lines.append("- Structure (sentences per part): " + ", ".join(
            f"{ROLE_NAMES.get(k, k)} {v}" for k, v in counts.items()))
        for role in ("Issue", "RulingByPresentCourt"):
            ss = [s for s, r in zip(rep["sentences"], rep["roles"]) if r == role][:max_sents_per_role]
            if ss:
                lines.append(f"- {ROLE_NAMES[role]} (sentences): " + " | ".join(s.strip()[:300] for s in ss))
    if rep.get("summary"):
        lines.append("- Model summary: " + rep["summary"])
    if rep.get("similar"):
        lines.append("- Most similar cases in the case library: " + "; ".join(
            f"case {c['id']}: {c['snippet'][:160]}" for c in rep["similar"][:5]))
    return "\n".join(lines)


def relevant_sentences(rep, question, budget_chars=5000, neighbours=1):
    """The judgment sentences closest to the question (TF-IDF), with their neighbours, in document order."""
    sents = rep["sentences"]
    if not sents:
        return ""
    if "_tfidf" not in rep:
        vec = TfidfVectorizer(lowercase=True, stop_words="english", sublinear_tf=True)
        try:
            rep["_tfidf"] = (vec, vec.fit_transform(sents))
        except ValueError:                                                   # no usable words
            rep["_tfidf"] = None
    if rep["_tfidf"] is None:
        order = list(range(len(sents)))
    else:
        vec, X = rep["_tfidf"]
        s = (X @ vec.transform([question]).T).toarray().ravel()
        order = list(np.argsort(-s)) if s.max() > 0 else []
        # questions about the result or facts with no word overlap: fall back to those parts of the judgment
        if not order and rep["roles"]:
            want = ("RulingByPresentCourt", "RatioOfTheDecision") if re.search(r"decid|result|outcome|held|order|verdict", question, re.I) else ("Fact",)
            order = [i for i, r in enumerate(rep["roles"]) if r in want]
        order += [i for i in range(len(sents)) if i not in set(order)]
    keep, used = set(), 0
    for i in order:
        for j in range(max(0, i - neighbours), min(len(sents), i + neighbours + 1)):
            if j not in keep and used + len(sents[j]) <= budget_chars:
                keep.add(j); used += len(sents[j])
        if used >= budget_chars * 0.9:
            break
    roles = rep["roles"] or ["?"] * len(sents)
    return "\n".join(f"[{j + 1}, {ROLE_NAMES.get(roles[j], roles[j])}] {sents[j].strip()}" for j in sorted(keep))


def full_judgment(rep):
    roles = rep["roles"] or ["?"] * len(rep["sentences"])
    return "\n".join(f"[{i + 1}, {ROLE_NAMES.get(r, r)}] {s.strip()}" for i, (s, r) in enumerate(zip(rep["sentences"], roles)))


def similar_cases_note(rep, question, hub, library):
    """Run the case-library search for questions about similar cases."""
    if library is None or not SIMILAR_RX.search(question):
        return ""
    if rep.get("similar") is None:
        rep["similar"] = library.search(hub, rep["text"], k=7)
    lines = ["Case-library search (the Phase 7 model compared this judgment with every library case):"]
    lines += [f"- case {c['id']} (score {c['score']:.2f}): {c['snippet'][:350]}" for c in rep["similar"][:5]]
    topic = re.sub(SIMILAR_RX, " ", question)
    hits = [h for h in library.keyword_search(topic, k=3) if h["id"] not in {c["id"] for c in rep["similar"][:5]}]
    if hits:
        lines.append("Library cases matching the words of the question:")
        lines += [f"- case {h['id']}: {h['snippet'][:350]}" for h in hits]
    lines.append("(Library case text has names replaced by placeholders such as <NAME> and <ORG>.)")
    return "\n".join(lines)


# ---------------------------------------------------------------------------- backends
class OllamaChat:
    name = "phi4-mini (local)"

    def __init__(self, model="phi4-mini", url="http://localhost:11434", num_ctx=8192):
        self.model, self.url, self.num_ctx = model, url, num_ctx

    def available(self):
        try:
            return requests.get(self.url + "/api/version", timeout=2).ok
        except requests.RequestException:
            return False

    def ensure_running(self, wait=30):
        if self.available():
            return
        exe = shutil.which("ollama") or os.path.join(os.environ.get("LOCALAPPDATA", ""), "Programs", "Ollama", "ollama.exe")
        if not os.path.exists(exe) and not shutil.which("ollama"):
            raise RuntimeError("Ollama is not installed. Install it from ollama.com, then run: ollama pull phi4-mini")
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        subprocess.Popen([exe, "serve"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=flags)
        for _ in range(wait * 2):
            time.sleep(0.5)
            if self.available():
                return
        raise RuntimeError("Could not start Ollama. Open the Ollama app, then try again.")

    def stream(self, system, messages):
        self.ensure_running()
        body = {"model": self.model, "stream": True, "messages": [{"role": "system", "content": system}] + messages,
                "options": {"num_ctx": self.num_ctx, "temperature": 0.2}, "keep_alive": "30m"}
        with requests.post(self.url + "/api/chat", json=body, stream=True, timeout=600) as r:
            if r.status_code == 404:
                raise RuntimeError(f"The model {self.model} is not downloaded. Run: ollama pull {self.model}")
            r.raise_for_status()
            import json
            for line in r.iter_lines():
                if not line:
                    continue
                d = json.loads(line)
                if d.get("error"):
                    raise RuntimeError(d["error"])
                piece = d.get("message", {}).get("content", "")
                if piece:
                    yield piece
                if d.get("done"):
                    break


class ClaudeChat:
    name = "Claude (Anthropic API)"

    def __init__(self, model="claude-opus-5-5", api_key=None, effort="medium"):
        self.model, self.api_key, self.effort = model, api_key, effort

    def stream(self, system, messages):
        import anthropic
        client = anthropic.Anthropic(api_key=self.api_key) if self.api_key else anthropic.Anthropic()
        try:
            with client.beta.messages.stream(
                model=self.model,
                max_tokens=16000,
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",                                         # if Claude declines, another model answers
                output_config={"effort": self.effort},
                system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
                messages=messages,
            ) as s:
                for text in s.text_stream:
                    yield text
                final = s.get_final_message()
            if final.stop_reason == "refusal":
                yield "\n\n(Claude declined to answer this question.)"
            elif final.stop_reason == "max_tokens":
                yield "\n\n(The answer was cut off at the length limit.)"
        except anthropic.AuthenticationError:
            raise RuntimeError("Claude: the API key was not accepted. Check it, or set ANTHROPIC_API_KEY.")
        except anthropic.PermissionDeniedError:
            raise RuntimeError("Claude: this API key cannot use this model.")
        except anthropic.RateLimitError:
            raise RuntimeError("Claude: rate limited. Wait a minute and try again.")
        except anthropic.APIStatusError as e:
            raise RuntimeError(f"Claude API error {e.status_code}: {e.message}")
        except anthropic.APIConnectionError:
            raise RuntimeError("Claude: could not reach the Anthropic API. Check the internet connection.")


def claude_credentials_present(api_key=None):
    return bool(api_key or os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")
                or os.path.isdir(os.path.expanduser("~/.config/anthropic")))


# ---------------------------------------------------------------------------- one chat turn
CLAUDE_MAX_CHARS = 2_000_000                                                  # about 500k tokens, well inside 1M


def answer(backend, rep, history, question, hub=None, library=None):
    """Stream an answer. history: [{"role": "user"|"assistant", "content": str}] of earlier turns."""
    lib_note = similar_cases_note(rep, question, hub, library)
    if isinstance(backend, ClaudeChat):
        judgment = full_judgment(rep)
        note = ""
        if len(judgment) > CLAUDE_MAX_CHARS:
            judgment = judgment[:CLAUDE_MAX_CHARS]
            note = "\n(The judgment is very long; only its first part is included.)"
        system = f"{INSTRUCTIONS}\n\n{analysis_text(rep)}\n\nThe judgment, one sentence per line as [number, part]:{note}\n{judgment}"
        user = question if not lib_note else f"{lib_note}\n\nQuestion: {question}"
        msgs = history + [{"role": "user", "content": user}]
    else:
        system = f"{INSTRUCTIONS}\n\n{analysis_text(rep)}"
        parts = [f"Judgment sentences related to the question, as [number, part]:\n{relevant_sentences(rep, question)}"]
        if lib_note:
            parts.append(lib_note)
        parts.append(f"Question: {question}")
        msgs = history[-6:] + [{"role": "user", "content": "\n\n".join(parts)}]
    yield from backend.stream(system, msgs)
