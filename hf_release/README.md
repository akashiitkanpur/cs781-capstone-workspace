# Hugging Face release

The Phase 1 MHA decoder (`decoder_mha_v1`, 58.7M parameters), released as a standard Llama model.

| What | Where |
|---|---|
| Model (private until the licence is settled) | https://huggingface.co/akashiitkanpur/indian-legal-lm-58m |
| In-browser demo (static Space) | https://huggingface.co/spaces/akashiitkanpur/indian-legal-lm-58m-demo |

## Folders

- `indian-legal-lm-58m/`: the model repo exactly as uploaded: `config.json`, `generation_config.json`,
  tokenizer files, model card (`README.md`) and `training_info.json`. The weights (`model.safetensors`,
  235 MB) are not in git; get them from the Hub.
- `web/`: the static Space: `index.html` runs the model in the browser with transformers.js. The 8-bit
  ONNX weights (`web/models/indian-legal-lm-58m/onnx/model_quantized.onnx`, 79 MB) are not in git; get
  them from the Space.
- `space/`: a Gradio version of the demo (`app.py`). It works locally (`python space/app.py`), but
  Hugging Face only hosts Gradio Spaces with a PRO subscription, so the static `web/` version is the one
  that is deployed.
- `scripts/`:
  - `convert_mha_to_llama.py`: converts `model.pt` and the custom BPE tokenizer to the Hugging Face Llama
    format.
  - `verify_conversion.py`: checks the conversion against the original code (token ids, logits,
    validation loss and greedy generation all match exactly).
  - `verify_onnx.py`: compares the ONNX exports with PyTorch.

## Task models (Phases 2–7)

Each phase's best run is packaged as its own Hub repo, loadable with `trust_remote_code=True`. The
backbone runs bidirectionally, so these are not standard Llama models. They all share
`tasks/common/modeling_legal_lm.py`, which is copied into each repo.

| Phase | Repo | Status |
|---|---|---|
| 4 Judgment prediction | [`indian-legal-lm-58m-judgment-prediction`](https://huggingface.co/akashiitkanpur/indian-legal-lm-58m-judgment-prediction) | Uploaded (private). Dev check: 2,511 cases, max probability difference 0.0012, Macro-F1 0.7403 = original |
| 2 Named entities | [`indian-legal-lm-58m-ner`](https://huggingface.co/akashiitkanpur/indian-legal-lm-58m-ner) | Uploaded (private). Tokens and offsets identical on all 105 documents; dev spans 1,127 / 1,127 identical, strict Macro-F1 0.5007 = original |
| 3 Rhetorical roles | [`indian-legal-lm-58m-rhetorical-roles`](https://huggingface.co/akashiitkanpur/indian-legal-lm-58m-rhetorical-roles) | Uploaded (private). Dev check: 2,142 sentences, 99.9% same label, Macro-F1 0.4363 vs 0.4359 |
| 7 Prior case retrieval | [`indian-legal-lm-58m-prior-case-retrieval`](https://huggingface.co/akashiitkanpur/indian-legal-lm-58m-prior-case-retrieval) | Uploaded (private). Tokens identical on all 1,141 dev cases; scores within 0.0005; dev F1@7 0.3191 (maxsim + BM25) = original |
| 5 Statute identification (MLA) | [`indian-legal-lm-58m-statute-identification`](https://huggingface.co/akashiitkanpur/indian-legal-lm-58m-statute-identification) | Uploaded (private). 1,000 dev cases: tokens identical, probability diff ≤ 0.002, 1 of 100,000 decisions differs, Macro-F1 0.4082 = original |
| 6 Summarisation (MLA) | [`indian-legal-lm-58m-summarization`](https://huggingface.co/akashiitkanpur/indian-legal-lm-58m-summarization) | Uploaded (private). 50 dev judgments: input preparation identical, 29/50 summaries identical (ROUGE-L 0.963 between the rest), ROUGE-1 0.4217 vs 0.4204 |

Phases 5 and 6 use the Phase 1 MLA decoder (multi-head latent attention), which has no Hub repo of its
own; its weights are inside these two repos. Phase 5 trained only the top 4 blocks. Phase 6 keeps its
Houlsby adapter layers (they cannot be merged) and ships `tfidf.json`, the sentence-ranking statistics
refitted on the training split.

Phases 2, 3 and 7 were trained with LoRMA+ adapters. `convert_task_model.py` folds them into the Phase 1
weights (`W = W0 + s·B·(A·W0)`), so the released models are plain backbones plus a small head.

```powershell
python scripts/convert_task_model.py p4 tasks/indian-legal-lm-58m-judgment-prediction
python scripts/verify_task_model.py p4 tasks/indian-legal-lm-58m-judgment-prediction
```

The same two commands work for `p2` (`tasks/indian-legal-lm-58m-ner`), `p3`
(`tasks/indian-legal-lm-58m-rhetorical-roles`), `p5` (`tasks/indian-legal-lm-58m-statute-identification`),
`p6` (`tasks/indian-legal-lm-58m-summarization`) and `p7` (`tasks/indian-legal-lm-58m-prior-case-retrieval`).
The `p6` check needs `rouge-score`.
Add `--limit N` to `verify_task_model.py` for a quick check.

## Rebuilding

```powershell
python scripts/convert_mha_to_llama.py ../experiments/cs781_phase1/decoder_mha_v1/model indian-legal-lm-58m
python scripts/verify_conversion.py ../experiments/cs781_phase1/decoder_mha_v1/model indian-legal-lm-58m ../experiments/cs781_phase1/data_cache/<key>
optimum-cli export onnx --model indian-legal-lm-58m --task text-generation-with-past onnx_out
```

Then quantise `onnx_out/model.onnx` with
`onnxruntime.quantization.quantize_dynamic(..., weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul", "Gather"], per_channel=True)`,
and run `python scripts/verify_onnx.py indian-legal-lm-58m onnx_out <data_cache>`.

| Version | Size | Validation perplexity (8 × 1,024 tokens) | Greedy output identical to PyTorch |
|---|---:|---:|---|
| PyTorch / safetensors fp32 | 235 MB | 8.36 | — |
| ONNX fp32 | 311 MB | 8.36 | 12 / 12 prompts |
| ONNX int8 per-channel (used in the demo) | 79 MB | 8.43 | 6 / 12 prompts |
