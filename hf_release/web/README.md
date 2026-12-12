---
title: Indian Legal LM 58M
emoji: ⚖️
colorFrom: indigo
colorTo: gray
sdk: static
pinned: false
short_description: Indian legal text LM (58M) running fully in your browser
models:
- akashiitkanpur/indian-legal-lm-58m
---

In-browser demo for [`akashiitkanpur/indian-legal-lm-58m`](https://huggingface.co/akashiitkanpur/indian-legal-lm-58m),
a 58.7M-parameter Llama-style model pretrained from scratch on Indian legal text.

The model runs client-side with [transformers.js](https://huggingface.co/docs/transformers.js). The files in
`models/indian-legal-lm-58m/` are an 8-bit (per-channel dynamic int8) ONNX export of the model, about 79 MB.
On a validation sample its perplexity is 8.43, against 8.36 for the full-precision model.
