"""Legal assistant web page (runs locally): analyse an Indian court judgment with the six task models and chat about it.

    python app.py            then open http://127.0.0.1:7861
"""
import html
import json
import os
import re

import gradio as gr

from legal_assistant import chat as C
from legal_assistant import pipeline as P
from legal_assistant.library import CaseLibrary
from legal_assistant.models import ModelHub

HERE = os.path.dirname(os.path.abspath(__file__))
hub = ModelHub()
try:
    library = CaseLibrary("dev")
except FileNotFoundError as e:
    print("[app]", e)
    library = None

EXAMPLES = []
_ex = os.path.join(HERE, "data", "examples.json")
if os.path.exists(_ex):
    EXAMPLES = json.load(open(_ex, encoding="utf-8"))
EXAMPLE_NAMES = [f"Dev judgment {i + 1} ({len(e['text']) // 1000}k characters)" for i, e in enumerate(EXAMPLES)]

ROLE_COLORS = {"Facts": "#93c5fd", "Issues": "#fca5a5", "Arguments of petitioner": "#fde68a",
               "Arguments of respondent": "#fcd34d", "Statute discussion": "#c4b5fd",
               "Precedents relied upon": "#a7f3d0", "Precedents not relied upon": "#d1fae5",
               "Precedents overruled": "#6ee7b7", "Ruling of lower court": "#fbcfe8",
               "Reasoning (ratio)": "#bfdbfe", "Ruling of this court": "#f87171", "Dissent": "#fdba74", "Other": "#e5e7eb"}

DISCLAIMER = ("Everything here is produced by small research models (58M parameters) trained for a course project. "
              "They make mistakes. This is not legal advice.")


# ---------------------------------------------------------------------------- input
def read_upload(path):
    if not path:
        return ""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".pdf":
        from pypdf import PdfReader
        return "\n".join((p.extract_text() or "") for p in PdfReader(path).pages)
    if ext == ".docx":
        import docx
        return "\n".join(p.text for p in docx.Document(path).paragraphs)
    raw = open(path, "rb").read()
    for enc in ("utf-8", "cp1252", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def load_example(name):
    if name in EXAMPLE_NAMES:
        return EXAMPLES[EXAMPLE_NAMES.index(name)]["text"]
    return gr.update()


# ---------------------------------------------------------------------------- views
def overview_md(rep):
    if not rep:
        return "Paste or upload a judgment and press **Analyse**."
    out = []
    if rep["outcome"]:
        o = rep["outcome"]
        icon = "✅" if o["label"] == "accepted" else "❌"
        out.append(f"### {icon} Predicted outcome\n{P.outcome_text(rep)}")
    elif "outcome" in rep["errors"]:
        out.append(f"### Outcome\nError: {rep['errors']['outcome']}")
    if rep["summary"]:
        out.append(f"### Summary\n{rep['summary']}")
    elif "summary" in rep["errors"]:
        out.append(f"### Summary\nError: {rep['errors']['summary']}")
    elif "summary" not in rep["done"] and rep.get("_want_summary"):
        out.append("### Summary\n_Being written by the summary model (about 2–3 minutes on a CPU)..._")
    rul = [s for s, r in zip(rep["sentences"], rep["roles"]) if r == "RulingByPresentCourt"]
    if rul:
        out.append("### Ruling of this court (sentences found by the structure model)\n" +
                   "\n".join(f"- {s.strip()}" for s in rul[:5]))
    ents = P.entities_by_type(rep, max_per_type=8)
    if ents:
        rows = "\n".join(f"| {P.ENTITY_NAMES[k]} | {html.escape('; '.join(v))} |" for k, v in ents.items())
        out.append(f"### Key details (entity model)\n| | |\n|---|---|\n{rows}")
    st = rep["statutes"]
    if st:
        top = ", ".join(f"#{i} ({p:.0%})" for i, p in st["top"][:5])
        out.append("### Statutes\n"
                   f"- **Mentioned in the text:** {'; '.join(ents.get('STAT', [])) or 'none found'}\n"
                   f"- **Statute model (anonymous IDs from the dataset, no names available):** {top}")
    t = rep["timings"]
    if t:
        out.append("<small>Time per step: " + ", ".join(f"{P.STEP_TITLES[k]} {v:.0f}s" for k, v in t.items()) +
                   f". {len(rep['sentences'])} sentences.</small>")
    return "\n\n".join(out)


def structure_md(rep):
    if not rep or not rep["roles"]:
        return ""
    parts = []
    for role, items in P.sentences_by_role(rep).items():
        name = P.ROLE_NAMES.get(role, role)
        body = "\n".join(f"<p><b>[{i + 1}]</b> {html.escape(s.strip())}</p>" for i, s in items)
        parts.append(f"<details><summary><b>{name}</b> ({len(items)} sentences)</summary>{body}</details>")
    return "\n".join(parts)


def similar_rows(rep):
    if not rep or not rep["similar"]:
        return []
    return [[k + 1, c["id"], round(c["score"], 2), c["snippet"]] for k, c in enumerate(rep["similar"])]


def similar_note(rep):
    if not rep:
        return ""
    if "similar" in rep["errors"]:
        return f"Error: {rep['errors']['similar']}"
    if library is None:
        return "The case library has not been built yet. Run `python build_library.py` (about 30–40 minutes once)."
    return (f"Closest of the {len(library)} judgments in the case library (Phase 7 dev pool), found by the retrieval "
            "model mixed with word matching (BM25). Library text has names replaced by placeholders like &lt;NAME&gt;.")


def status_md(rep, running=None):
    if not rep:
        return ""
    done = ", ".join(f"✓ {P.STEP_TITLES[s]}" for s in rep["done"])
    tail = f" — now: **{P.STEP_TITLES[running]}**..." if running else " — done."
    return done + tail


def views(rep, running=None):
    return (rep, status_md(rep, running), overview_md(rep), P.entity_segments(rep) if rep and rep["entities"] else [],
            structure_md(rep), P.role_segments(rep) if rep and rep["roles"] else [], similar_rows(rep), similar_note(rep))


# ---------------------------------------------------------------------------- actions
def run_analysis(text, upload, want_summary):
    if upload:
        text = read_upload(upload)
    text = P.clean_text(text or "")
    if len(text) < 200:
        raise gr.Error("Please paste or upload a judgment (at least a few sentences).")
    steps = [s for s in P.STEPS if s != "summary" or want_summary]
    rep = None
    gen = P.analyze(text, hub, library, steps=steps)
    yield views(P.new_report(text) | {"done": []}, steps[0]) + ([],)
    for k, (step, rep) in enumerate(gen):
        rep["_want_summary"] = want_summary
        nxt = steps[k + 1] if k + 1 < len(steps) else None
        yield views(rep, nxt) + (gr.update(),)


def show_case(evt: gr.SelectData, rep):
    if not rep or not rep["similar"] or library is None:
        return ""
    row = evt.index[0] if isinstance(evt.index, (list, tuple)) else evt.index
    cid = rep["similar"][row]["id"]
    return f"Case {cid}\n\n" + library.texts[cid]


def chat_turn(question, history, rep, backend_name, api_key):
    question = (question or "").strip()
    if not question:
        yield history, ""
        return
    if not rep or not rep["sentences"]:
        yield history + [{"role": "user", "content": question},
                         {"role": "assistant", "content": "Please analyse a judgment first (Analyse button above)."}], ""
        return
    if backend_name.startswith("Claude"):
        key = (api_key or "").strip() or None
        if not C.claude_credentials_present(key):
            msg = ("Claude needs an Anthropic API key. Paste one in the API key box, or set ANTHROPIC_API_KEY "
                   "before starting the app. Or switch to phi4-mini (local, free).")
            yield history + [{"role": "user", "content": question}, {"role": "assistant", "content": msg}], ""
            return
        backend = C.ClaudeChat(api_key=key)
    else:
        backend = C.OllamaChat()
    past = [{"role": m["role"], "content": m["content"]} for m in history if isinstance(m.get("content"), str)]
    history = history + [{"role": "user", "content": question}, {"role": "assistant", "content": "_Thinking..._"}]
    yield history, ""
    out = ""
    try:
        for piece in C.answer(backend, rep, past, question, hub, library):
            out += piece
            history[-1] = {"role": "assistant", "content": out}
            yield history, ""
    except Exception as e:
        history[-1] = {"role": "assistant", "content": (out + "\n\n" if out else "") + f"⚠️ {e}"}
        yield history, ""


# ---------------------------------------------------------------------------- page
with gr.Blocks(title="Indian Legal Assistant") as demo:
    report = gr.State(None)
    gr.Markdown("# Indian Legal Assistant\nAnalyse a court judgment with six task models built on Indian Legal LM 58M, "
                f"then ask questions about it.\n\n<small>{DISCLAIMER}</small>")
    with gr.Row():
        with gr.Column(scale=3):
            text_in = gr.Textbox(label="Judgment text", lines=10, max_lines=16,
                                 placeholder="Paste the full text of a judgment here...")
        with gr.Column(scale=1):
            upload = gr.File(label="...or upload (.txt, .pdf, .docx)", file_types=[".txt", ".pdf", ".docx"], type="filepath")
            example = gr.Dropdown(EXAMPLE_NAMES, label="...or try an example", value=None)
            want_summary = gr.Checkbox(True, label="Write a summary (adds 2–3 minutes)")
            go = gr.Button("Analyse", variant="primary")
    status = gr.Markdown()
    with gr.Tabs():
        with gr.Tab("Overview"):
            overview = gr.Markdown(overview_md(None))
        with gr.Tab("Chat"):
            with gr.Row():
                backend = gr.Radio(["phi4-mini (local, free)", "Claude (Anthropic API)"], value="phi4-mini (local, free)",
                                   label="Chat model", scale=2)
                api_key = gr.Textbox(label="Anthropic API key (only for Claude; leave empty if ANTHROPIC_API_KEY is set)",
                                     type="password", scale=2)
            gr.Markdown("<small>phi4-mini runs on this PC: nothing leaves it, 10–60 seconds per answer. "
                        "Claude is faster and better, sends the judgment to Anthropic, and costs a few cents per question.</small>")
            chatbot = gr.Chatbot(height=460, label="Chat about this judgment")
            with gr.Row():
                question = gr.Textbox(placeholder="Ask about this judgment...", show_label=False, scale=5)
                send = gr.Button("Send", variant="primary", scale=1)
            with gr.Row():
                sugg = [gr.Button(q, size="sm") for q in ["What did the court decide, and why?", "What are the key facts?",
                                                           "What were the main arguments of each side?",
                                                           "Which earlier cases are similar to this one?"]]
                clear = gr.Button("Clear chat", size="sm")
        with gr.Tab("Entities"):
            entities = gr.HighlightedText(label="Entities found by the NER model", combine_adjacent=False)
        with gr.Tab("Structure"):
            gr.Markdown("Each sentence labelled by the rhetorical-role model. Open a part to read its sentences.")
            structure = gr.HTML()
            roles_hl = gr.HighlightedText(label="Whole judgment, coloured by part", color_map=ROLE_COLORS)
        with gr.Tab("Similar cases"):
            sim_note = gr.Markdown()
            sim_table = gr.Dataframe(headers=["Rank", "Case ID", "Score", "Beginning of the case"], interactive=False,
                                     wrap=True, column_widths=["6%", "12%", "8%", "74%"])
            case_text = gr.Textbox(label="Click a row to read that case", lines=14, max_lines=30)

    outputs = [report, status, overview, entities, structure, roles_hl, sim_table, sim_note, chatbot]
    example.change(load_example, example, text_in)
    go.click(run_analysis, [text_in, upload, want_summary], outputs)
    sim_table.select(show_case, report, case_text)
    send.click(chat_turn, [question, chatbot, report, backend, api_key], [chatbot, question])
    question.submit(chat_turn, [question, chatbot, report, backend, api_key], [chatbot, question])
    for b in sugg:
        b.click(lambda q: q, b, question).then(chat_turn, [question, chatbot, report, backend, api_key], [chatbot, question])
    clear.click(lambda: [], None, chatbot)

if __name__ == "__main__":
    hub.load_all()                                                           # load the six models before the first click
    demo.queue().launch(server_name="127.0.0.1", server_port=int(os.environ.get("PORT", 7861)), inbrowser=os.environ.get("OPEN_BROWSER") == "1")
