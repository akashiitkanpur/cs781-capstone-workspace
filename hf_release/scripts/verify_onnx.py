"""Compare the ONNX exports (fp32 and int8) with the PyTorch Llama model.

Usage:
    python verify_onnx.py <hf_dir> <onnx_dir> <data_cache_dir>
"""

import glob
import json
import math
import os
import sys

import numpy as np
import onnxruntime as ort
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

hf_dir, onnx_dir, cache_dir = sys.argv[1:4]
tok = AutoTokenizer.from_pretrained(hf_dir)
pt = AutoModelForCausalLM.from_pretrained(hf_dir, dtype=torch.float32).eval()
cfg = pt.config
L, H, D = cfg.num_hidden_layers, cfg.num_key_value_heads, cfg.head_dim


class OnnxLM:
    def __init__(self, path):
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.s = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
        self.names = {i.name for i in self.s.get_inputs()}

    def __call__(self, ids, past=None):
        B, T = ids.shape
        past_len = 0 if past is None else past[0].shape[2]
        feed = {"input_ids": ids.astype(np.int64),
                "attention_mask": np.ones((B, past_len + T), dtype=np.int64)}
        if "position_ids" in self.names:
            feed["position_ids"] = np.arange(past_len, past_len + T, dtype=np.int64)[None].repeat(B, 0)
        for i in range(L):
            for j, kv in enumerate(("key", "value")):
                feed[f"past_key_values.{i}.{kv}"] = (np.zeros((B, H, 0, D), np.float32) if past is None
                                                      else past[2 * i + j])
        out = self.s.run(None, feed)
        return out[0], out[1:]

    def greedy(self, ids, n):
        logits, past = self(ids)
        seq = []
        for _ in range(n):
            nxt = int(logits[0, -1].argmax())
            seq.append(nxt)
            logits, past = self(np.array([[nxt]]), past)
        return seq


def ce(logits, ids):
    lg = torch.from_numpy(logits[:, :-1]).float().reshape(-1, logits.shape[-1])
    return torch.nn.functional.cross_entropy(lg, torch.from_numpy(ids[:, 1:]).reshape(-1)).item()


prompts = []
for path in sorted(glob.glob(os.path.join(cache_dir, "*_dev.json"))):
    with open(path, encoding="utf-8") as fh:
        prompts += [ex["prompt"] for ex in list(json.load(fh).values())[:3]]

blocks = []
for path in sorted(glob.glob(os.path.join(cache_dir, "*_val.npy"))):
    arr = np.load(path)
    blocks.append(arr[: 2 * 1024].astype(np.int64).reshape(2, 1024))
blocks = np.concatenate(blocks)                                          # 8 blocks, 2 per source

with torch.no_grad():
    pt_loss = pt(torch.from_numpy(blocks), labels=torch.from_numpy(blocks)).loss.item()
print(f"PyTorch val loss on 8x1024 tokens: {pt_loss:.4f} (ppl {math.exp(pt_loss):.2f})")

for name in ("model.onnx", "model_quantized.onnx"):
    m = OnnxLM(os.path.join(onnx_dir, name))
    loss = np.mean([ce(m(blocks[i:i + 1])[0], blocks[i:i + 1]) for i in range(len(blocks))])
    maxdiff, agree, total, exact = 0.0, 0, 0, 0
    for p in prompts:
        ids = tok(p, return_tensors="np").input_ids[:, -700:]
        with torch.no_grad():
            lp = pt(torch.from_numpy(ids)).logits.numpy()
        maxdiff = max(maxdiff, float(np.abs(m(ids)[0] - lp).max()))
        with torch.no_grad():
            ref = pt.generate(torch.from_numpy(ids), attention_mask=torch.ones(ids.shape, dtype=torch.long),
                              max_new_tokens=48, do_sample=False, repetition_penalty=1.0,
                              no_repeat_ngram_size=0, eos_token_id=None)[0, ids.shape[1]:].tolist()
        got = m.greedy(ids, 48)
        k = next((i for i, (a, b) in enumerate(zip(ref, got)) if a != b), len(ref))   # tokens before first difference
        agree += k
        total += len(ref)
        exact += got == ref
    print(f"{name:22s} size {os.path.getsize(os.path.join(onnx_dir, name)) / 1e6:6.1f} MB | "
          f"val loss {loss:.4f} (ppl {math.exp(loss):.2f}) | max logit diff {maxdiff:.3e} | "
          f"greedy identical {exact}/{len(prompts)}, matching prefix {agree}/{total} tokens")
