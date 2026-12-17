# Indian Legal LM: a legal language model from scratch, six legal NLP tasks, and an assistant

**Akash Kumar · CS781 capstone, IIT Kanpur (2026)**

I pretrained a **58.7M-parameter language model from scratch** on 200M tokens of Indian legal text,
adapted it to **six legal NLP tasks**, released all seven models in standard Hugging Face formats, and
built a **legal assistant** that runs the six task models on a judgment and lets you chat about it.

![Legal assistant: overview of an analysed judgment](docs/assistant_overview.jpg)
*The assistant's overview of a Supreme Court judgment: predicted outcome, summary, the court's ruling, key people.*

![Legal assistant: chat about the judgment](docs/assistant_chat.jpg)
*Asking a question about the same judgment (phi4-mini running locally).*

## At a glance

- **Pretraining from scratch:** own byte-level BPE tokenizer (32,768 tokens) and four architectures compared
  (multi-head attention, multi-head latent attention, prefix-LM with grouped-query attention, encoder–decoder).
  Single Colab T4 GPU, no pretrained weights, no outside data.
- **Six downstream tasks** on the course's Codabench leaderboard, each adapted from the Phase 1 model with
  a different technique: full fine-tuning, partial (top-k layer) fine-tuning, LoRA, **LoRMA+**
  (multiplicative low-rank), IA³, Houlsby adapters and knowledge distillation.
- **Release:** the base model in Llama format (works with plain `transformers`), the six task models with
  `trust_remote_code` heads, and model cards. Every release was checked against its original training run
  and reproduces its dev scores.
- **In-browser demo** of the base model (transformers.js, int8 ONNX), hosted as a static Hugging Face Space.
- **Legal assistant** (local web app): all six models on one judgment, plus chat with a local LLM
  (phi4-mini) or Claude. Checked end to end on dev data (below).

## Results

Official Codabench test scores (ranks recorded 8–9 Nov 2026):

| Phase | Task | Best model | Test score | Rank |
|---|---|---|---|---|
| 1 | Legal text generation (pretraining) | 58.7M decoder, MHA | BERTScore **0.836** | 29 / 141 |
| 2 | Named entity recognition (12 types) | MHA + LoRMA+ | Strict macro-F1 **0.500** | 80 / 131 |
| 3 | Rhetorical roles (13 per sentence) | MHA + LoRMA+ | Macro-F1 **0.446** | 98 / 129 |
| 4 | Judgment prediction (accepted / rejected) | MHA, full fine-tuning | Macro-F1 **0.743** | 54 / 130 |
| 5 | Statute identification (multi-label) | MLA, top-4 blocks fine-tuned | Macro-F1 **0.394** (micro 0.487) | 45 / 129 |
| 6 | Judgment summarisation | MLA + Houlsby adapters, map-reduce | BERTScore **0.843** (ROUGE-1 0.415) | 53 / 124 |
| 7 | Prior-case retrieval (top 7) | MHA + LoRMA+, MaxSim + BM25 | Micro-F1@7 **0.304** | 71 / 96 |

Phase 1 backbones (validation perplexity on 2M held-out tokens): MHA decoder **12.00** (58.7M params),
MLA decoder 13.03 (56.1M), prefix-LM with GQA 14.04 (54.3M), encoder–decoder 17.51 (74.6M).
Training data mix: Supreme Court 30%, High Courts 40%, Tribunals 22.5%, Acts 7.5%.

## Released models

Hugging Face account [`akashiitkanpur`](https://huggingface.co/akashiitkanpur), collection
**Indian Legal LM 58M**. All of them are public; each model card has a note on the terms of use.

| Repository | What it does |
|---|---|
| `indian-legal-lm-58m` | Base model (Phase 1), Llama format |
| `indian-legal-lm-58m-demo` (Space) | Base model in the browser: it continues legal text |
| `indian-legal-lm-58m-ner` | Phase 2: judges, parties, counsel, courts, statutes, precedents, dates, case numbers... |
| `indian-legal-lm-58m-rhetorical-roles` | Phase 3: facts, issues, arguments, ratio, ruling... per sentence |
| `indian-legal-lm-58m-judgment-prediction` | Phase 4: accepted / rejected, with probability |
| `indian-legal-lm-58m-statute-identification` | Phase 5: statutes a case relies on |
| `indian-legal-lm-58m-summarization` | Phase 6: abstractive summary of a full judgment |
| `indian-legal-lm-58m-prior-case-retrieval` | Phase 7: case embeddings for finding cited prior cases |

Packaging and verification code: [`hf_release/`](hf_release/) (see its [README](hf_release/README.md)).

## Legal assistant

[`legal_assistant/`](legal_assistant/) is a local Gradio app. Paste or upload a judgment (.txt, .pdf, .docx)
and it shows the predicted outcome, a summary, the court's ruling sentences, entities, the judgment's
structure, statutes and the most similar cases from a 1,023-case library, then answers questions about it.

```powershell
cd legal_assistant
pip install -r requirements.txt
python build_library.py   # once, ~30 min on CPU: the similar-case library (needs the course data)
python app.py             # open http://127.0.0.1:7861
```

On Windows, after setup, double-click `legal_assistant/Start Legal Assistant.bat` instead.

Checked on dev data it was not trained on:

| Check | Result |
|---|---|
| Outcome / statutes through the app vs the models called directly (100 cases each) | Identical on 100/100 |
| Similar-case search, 118 dev queries | F1@7 0.321 (the model's own dev score: 0.319) |
| Chat (phi4-mini), 85 factual questions on 25 judgments | **94%** correct: outcome 100%, judge 100%, counsel 96%, main Act 64% |

Details, setup for the chat models and limits: [legal_assistant/README.md](legal_assistant/README.md).

## Repository layout

```
CS781_Capstone/
├── legal_assistant/       The legal assistant app (Gradio) + its checks
├── hf_release/            Hugging Face release: base model (Llama format), tasks/ (6 task models),
│                          scripts/ (convert + verify), web/ (in-browser demo), space/
├── cs781-capstone/        Course code repo (submodule: github.com/akashiitkanpur/cs781-capstone)
│   └── phase1_pretraining … phase7_prior_case_retrieval
├── experiments/           Raw Colab working folders: notebooks, configs, histories, dev reports
│   └── cs781_phase1 … cs781_phase7
├── final_submission/      Submitted report (PDF + LaTeX source) and report_code ZIP
└── docs/                  Images for this README
```

> **Not in this repo:** model weights, checkpoints, the course data, caches and test-set predictions
> (about 25 GB); see [LEFT_OUT.md](LEFT_OUT.md). `cs781-capstone/` is a submodule, so clone with
> `git clone --recurse-submodules`. Course data:
> [Exploration-Lab/CS-781-Capstone](https://huggingface.co/datasets/Exploration-Lab/CS-781-Capstone) (gated).

### Re-running the notebooks in Colab

The notebooks were written for the old Drive location, e.g. `/content/drive/MyDrive/cs781_phase1`.
Change the base path to `/content/drive/MyDrive/CS781_Capstone/experiments/cs781_phaseN`.
`experiments/cs781_phase1/CS781_Phase1_decoder_mla_v1.ipynb` is the Phase 1 decoder (MLA) notebook.

## Acknowledgements and limits

Built for CS781 at IIT Kanpur on the course dataset from
[Exploration Lab](https://huggingface.co/Exploration-Lab). The models are small research models: they
make mistakes, and nothing here is legal advice.
