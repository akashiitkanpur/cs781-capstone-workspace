# Indian Legal Assistant

A local web app that analyses an Indian court judgment with the six task models built on
[Indian Legal LM 58M](https://huggingface.co/akashiitkanpur/indian-legal-lm-58m), then lets you chat about it.

| Section | Model (Hugging Face repo) | What it shows |
|---|---|---|
| Structure | `indian-legal-lm-58m-rhetorical-roles` (Phase 3) | Each sentence labelled Facts / Issues / Arguments / Reasoning / Ruling... |
| Outcome | `indian-legal-lm-58m-judgment-prediction` (Phase 4) | Predicted accepted / rejected, with probability |
| Statutes | `indian-legal-lm-58m-statute-identification` (Phase 5) | Likely statutes (anonymous dataset IDs) |
| Entities | `indian-legal-lm-58m-ner` (Phase 2) | Judges, parties, counsel, courts, statutes, precedents, dates... |
| Similar cases | `indian-legal-lm-58m-prior-case-retrieval` (Phase 7) | Closest judgments in a case library (dense + BM25) |
| Summary | `indian-legal-lm-58m-summarization` (Phase 6) | A short abstractive summary (2–3 minutes on a CPU) |
| Chat | phi4-mini via Ollama (local, free) **or** Claude (Anthropic API) | Answers questions using the judgment and the report |

The repos are private for now: you need to be logged in to Hugging Face as their owner (`hf auth login`).
Everything except Claude chat runs on your own computer.

## Setup

```powershell
pip install -r requirements.txt
python build_library.py      # once: encodes the 1,023-case dev pool for similar-case search (~30 min on CPU)
python app.py                # then open http://127.0.0.1:7861
```

After setup, you can instead double-click **`Start Legal Assistant.bat`**: it starts the app and opens the
page in your browser when the models are loaded. If the app is already running, it just opens the page.
Keep its window open while you use the app; close it to stop.

- The case library is built from the gated course dataset (`Exploration-Lab/CS-781-Capstone`), so it is
  saved in `data/`, which git ignores. `build_library.py` expects the Phase 7 data at
  `experiments/cs781_phase7/data/Phase_7_PCR/` (or pass `--pool path\to\candidates.json`).
- Chat with **phi4-mini**: install [Ollama](https://ollama.com) and run `ollama pull phi4-mini`. The app
  starts Ollama by itself if it is not running.
- Chat with **Claude**: set `ANTHROPIC_API_KEY` before starting the app, or paste a key in the Chat tab.
  The app uses `claude-opus-5-5` with server-side fallbacks on (if Claude declines, another model answers).
  The judgment text is sent to Anthropic, and each question costs a few cents.
- To load the task models from local folders instead of the Hub: set `LEGAL_LM_LOCAL` to the folder that
  holds the repo folders (e.g. `..\hf_release\tasks`).

## Files

| File | What it does |
|---|---|
| `app.py` | The Gradio page |
| `legal_assistant/models.py` | Loads the six models once (Hub or local) |
| `legal_assistant/pipeline.py` | Runs the models on a judgment step by step; views of the report |
| `legal_assistant/library.py` | Builds and searches the similar-case library (Phase 7 model + BM25 fusion) |
| `legal_assistant/chat.py` | Chat backends (Ollama, Claude) and the context they get |
| `build_library.py` | Builds the case library |
| `evaluate.py` | Checks the assistant end to end on dev judgments |

## Checked on dev data

`python evaluate.py` runs the assistant's own pipeline on dev data and compares it with the models called
directly (2026-12-12):

| Check | Result |
|---|---|
| Outcome, 100 dev cases | Same decision on 100/100; macro-F1 0.780 either way |
| Statutes, 100 dev cases | Same statute list on 100/100; micro-F1 0.548 either way |
| Similar cases, all 118 dev queries vs the 1,023-case library | F1@7 0.321 (the model's dev score with BM25 fusion: 0.319) |

`python evaluate_chat.py` asks the chat 4 factual questions on 25 dev judgments and scores the answers
against facts stated in each judgment (phi4-mini, 2026-12-12):

| Question | phi4-mini chat | Page without chat |
|---|---|---|
| Was the appeal allowed or dismissed? (25) | 100% | 96% (outcome model) |
| Which judge delivered the judgment? (25) | 100% | 60% (entity list) |
| Who was counsel for the appellant? (24) | 96% | 96% (entity list) |
| Which Act is mainly discussed? (11) | 64% by strict match; most misses were naming a closely related Act, or a weak reference answer | 100% (somewhere in the statute list) |

Answers took 11–18 seconds each. These are factual look-up questions; "why" questions that need reasoning
were not scored.

On a CPU, everything except the summary takes about 15–20 seconds per judgment; the summary adds 2–3 minutes.

## Limits

- Small models trained for a course project: they make mistakes, and this is not legal advice.
- The training data replaced names with placeholders in some tasks (statutes, case library), so: the
  statute model returns anonymous IDs (the dataset has no names for them), and library cases show
  `<NAME>` / `<ORG>` placeholders.
- phi4-mini sees only the sentences most related to each question; Claude sees the whole judgment.
