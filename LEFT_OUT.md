# What is not in this repository

This repo is the whole `CS781_Capstone` working folder from Google Drive, **minus about 25 GB** of files
that are too big for GitHub, or that come from the gated course dataset. Those files are still kept on the
owner's Google Drive, at the same paths. The rules are in [`.gitignore`](.gitignore).

| What was left out | Files | Size | Where | Why |
|---|---:|---:|---|---|
| Training checkpoints (`best_model.pt`, `best.pt`, `last.pt`, `snapshots/step_*.pt`) | 94 | 21.1 GB | `experiments/*/…/checkpoints/` | Too big (GitHub's limit is 100 MB per file) |
| Final Phase 1 model weights (`model.pt`) for `decoder_mha_v1`, `decoder_mla_v1`, `prefix_lm_gqa_v1`, `encdec_v1` | 4 | 975 MB | `experiments/cs781_phase1/<run>/model/` | Too big |
| Converted Hugging Face weights (`model.safetensors`) | 1 | 235 MB | `hf_release/indian-legal-lm-58m/` | Too big; it belongs on the Hugging Face Hub |
| 8-bit ONNX weights for the in-browser demo (`model_quantized.onnx`) | 1 | 79 MB | `hf_release/web/models/indian-legal-lm-58m/onnx/` | Large binary; it is served from the Hugging Face Space |
| Teacher logits for knowledge distillation (`teacher_train_logits.pt`) | 2 | 1 MB | `experiments/cs781_phase3/runs/E4_*`, `experiments/cs781_phase4/runs/E4_*` | Weights/arrays rule |
| Arrays: teacher logits, embeddings, BM25 indexes (`.npy`, `.npz`, `.pkl`) | 37 | 160 MB | `experiments/*/runs/*/`, `experiments/*/cache/` | Large; can be rebuilt by the notebooks |
| Course data: train/dev/test JSON for Phases 2–7 | 102 | 1.9 GB | `experiments/cs781_phaseN/data/` | Gated dataset [`Exploration-Lab/CS-781-Capstone`](https://huggingface.co/datasets/Exploration-Lab/CS-781-Capstone); download it there |
| Tokenised Phase 1 pretraining data | 12 | 405 MB | `experiments/cs781_phase1/data_cache/` | Built from the course data |
| Feature and Hugging Face caches | 33 | 644 MB | `experiments/cs781_phaseN/cache/` | Built from the course data; the notebooks rebuild them |
| Test-set predictions and Codabench uploads (`prediction.json`, `test_predictions*.json`, `test_partial.json`, `submission.zip`, `submissions/*.zip`) | 124 | 19 MB | `experiments/*` | Test-set outputs from the competition |
| Python bytecode and Drive files (`__pycache__/`, `*.pyc`, `desktop.ini`) | 9+ | <1 MB | everywhere | Clutter |

Everything else is included: notebooks, model code, tokenizers, configs, training histories, dev reports
and plots, `results.csv` files, the final report (PDF and LaTeX source) and the submitted `report_code` ZIP.

`cs781-capstone/` is a git **submodule**: it points to the separate code repo
[akashiitkanpur/cs781-capstone](https://github.com/akashiitkanpur/cs781-capstone), which is left unchanged.
Clone with `git clone --recurse-submodules` to get it too.
