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
| 2 NER, 3 Rhetorical roles, 7 Prior case retrieval | — | Next |
| 5 Statute identification (MLA) | — | Planned |
| 6 Summarisation (MLA) | — | Planned |

```powershell
python scripts/convert_task_model.py p4 tasks/indian-legal-lm-58m-judgment-prediction
python scripts/verify_task_model.py p4 tasks/indian-legal-lm-58m-judgment-prediction
```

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
