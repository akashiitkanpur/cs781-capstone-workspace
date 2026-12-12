"""Check the converted Llama model + tokenizer against the original Phase 1 code.

Usage:
    python verify_conversion.py <src_model_dir> <hf_dir> <data_cache_dir>
data_cache_dir holds <source>_dev.json and <source>_val.npy (experiments/cs781_phase1/data_cache/<key>).
"""

import glob
import json
import math
import os
import sys

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

src_dir, hf_dir, cache_dir = sys.argv[1:4]
sys.path.insert(0, src_dir)
from a1_tokenizer import BPETokenizer          # noqa: E402  (the original code)
from legal_decoder import load_legal_decoder   # noqa: E402

torch.manual_seed(0)
ok = True

# ---------------------------------------------------------------- 1. tokenizer
orig_tok = BPETokenizer.load(os.path.join(src_dir, "tokenizer.json"))
hf_tok = AutoTokenizer.from_pretrained(hf_dir)

texts = []
for path in sorted(glob.glob(os.path.join(cache_dir, "*_dev.json"))):
    with open(path, encoding="utf-8") as fh:
        for ex in json.load(fh).values():
            texts += [ex["prompt"], ex["reference"]]
n_corpus = len(texts)
texts += [
    "The appellant's counsel—Shri A.K. Sen—argued u/s 302 IPC (r/w s. 34) on 12.03.1998.",
    "हिंदी में निर्णय: धारा ४२० भारतीय दंड संहिता",          # Devanagari letters, marks, digits
    "x²+y³ = ½ ⅓ Ⅻ ٣٤٥ ０１２",                           # No / Nl / non-ASCII Nd
    "tabs\tand  double  spaces\n\n\nnew lines   \r\n trailing   ",
    "snake_case __init__ a_b_c ___",
    "Unit\x1cSep\x1dGroup\x1eRec\x1f nbsp em line",
    "literal special tokens <s> </s> <pad> <unk> stay plain text",
    "emoji 😀👍 and CJK 中文 and Ω≈ç√ and it’s don't we’ll",
    "",
]
mismatch = 0
for t in texts:
    a = orig_tok.encode(t)
    b = hf_tok.encode(t, add_special_tokens=False)
    if a != b:
        mismatch += 1
        if mismatch <= 3:
            print("  TOKEN MISMATCH:", repr(t[:80]), a[:20], b[:20])
    if hf_tok.decode(b, skip_special_tokens=True) != orig_tok.decode(a):
        mismatch += 1
        print("  DECODE MISMATCH:", repr(t[:80]))
print(f"[tokenizer] {len(texts)} texts ({n_corpus} dev prompts/references + {len(texts) - n_corpus} edge cases): "
      f"{mismatch} mismatches")
ok &= mismatch == 0
print("  default encode adds special tokens?", hf_tok("hello").input_ids != orig_tok.encode("hello"))

# ---------------------------------------------------------------- 2. logits
orig, _ = load_legal_decoder(os.path.join(src_dir, "model.pt"))
hf = AutoModelForCausalLM.from_pretrained(hf_dir, dtype=torch.float32).eval()

max_diff = 0.0
with torch.no_grad():
    for t in texts[:8:2]:                                    # 4 real prompts
        ids = torch.tensor([orig_tok.encode(t)[:1024]])
        lo = orig(ids)["logits"]
        lh = hf(ids).logits
        max_diff = max(max_diff, (lo - lh).abs().max().item())
        ok &= bool((lo.argmax(-1) == lh.argmax(-1)).all())
print(f"[logits] max |orig - hf| over 4 prompts (up to 1024 tokens): {max_diff:.2e}")
ok &= max_diff < 1e-3

# ---------------------------------------------------------------- 3. validation loss
print("[val loss] 6 blocks x 1024 tokens per source")
with torch.no_grad():
    for path in sorted(glob.glob(os.path.join(cache_dir, "*_val.npy"))):
        arr = np.load(path)
        n = min(6, len(arr) // 1024)
        blocks = torch.from_numpy(arr[: n * 1024].astype(np.int64)).view(n, 1024)
        lo = orig(blocks, labels=blocks)["loss"].item()
        lh = hf(blocks, labels=blocks).loss.item()
        name = os.path.basename(path).replace("_val.npy", "")
        print(f"  {name:14s} orig {lo:.5f} (ppl {math.exp(lo):6.2f}) | hf {lh:.5f} (ppl {math.exp(lh):6.2f})")
        ok &= abs(lo - lh) < 1e-4

# ---------------------------------------------------------------- 4. greedy generation
def orig_greedy(ids, n):
    out = orig(ids, use_cache=True)
    seq = ids[0].tolist()
    for _ in range(n):
        nxt = out["logits"][0, -1].argmax().item()
        seq.append(nxt)
        out = orig(torch.tensor([[nxt]]), kv_caches=out["kv_caches"], use_cache=True)
    return seq[ids.shape[1]:]

same = 0
with torch.no_grad():
    for t in texts[:8:2]:
        ids = torch.tensor([orig_tok.encode(t)[-700:]])
        a = orig_greedy(ids, 64)
        b = hf.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=64, do_sample=False,
                        repetition_penalty=1.0, no_repeat_ngram_size=0, eos_token_id=None)[0, ids.shape[1]:].tolist()
        same += a == b
print(f"[greedy] 64-token greedy continuations identical: {same}/4")
ok &= same == 4

# ---------------------------------------------------------------- 5. sample with the shipped generation_config
prompt = texts[0][-1500:]
ids = hf_tok(prompt, return_tensors="pt")
with torch.no_grad():
    gen = hf.generate(**ids, max_new_tokens=80)
print("\n[sample] prompt ends: ...", prompt[-200:].replace("\n", " "))
print("[sample] continuation:", hf_tok.decode(gen[0, ids.input_ids.shape[1]:], skip_special_tokens=True).replace("\n", " "))

print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")
sys.exit(0 if ok else 1)
