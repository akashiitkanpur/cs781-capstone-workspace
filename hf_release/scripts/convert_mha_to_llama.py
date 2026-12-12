"""Convert the Phase 1 MHA decoder (decoder_mha_v1) to a standard Hugging Face Llama model.

The architecture already is Llama-style (pre-norm RMSNorm, half-split RoPE, SwiGLU, tied
embeddings, no biases), so the conversion is a pure rename plus splitting the fused qkv weight.
The custom byte-level BPE tokenizer is rebuilt as a `tokenizers` BPE model with the same ids.

Usage:
    python convert_mha_to_llama.py <src_model_dir> <out_dir>
src_model_dir holds model.pt, tokenizer.json, model_info.json (experiments/cs781_phase1/decoder_mha_v1/model).
"""

import json
import os
import shutil
import sys

import torch
from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, pre_tokenizers
from transformers import GenerationConfig, LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

SPECIAL_TOKENS = ["<pad>", "<unk>", "<s>", "</s>"]
PAD_ID, UNK_ID, BOS_ID, EOS_ID = 0, 1, 2, 3
BYTE_OFFSET = 4

# Oniguruma version of the training pre-tokenizer (a1_tokenizer.PRETOKENIZE_PATTERN, Python `re`).
# Python's Unicode classes are spelled out so both engines split text identically:
#   Python \d       = \p{Nd}
#   [^\W\d_]        = letters + non-decimal numerics = [\p{L}\p{Nl}\p{No}]
#   [^\s\w]|_       = not whitespace, letter or number (underscore falls in here too)
#   Python \s       = Unicode White_Space plus the separators U+001C..U+001F
WS = r"[\s\x1c-\x1f]"
NOT_WS = r"[^\s\x1c-\x1f]"
PATTERN = (
    r"['’](?:s|t|re|ve|m|ll|d)"
    r"| ?[\p{L}\p{Nl}\p{No}]+"
    r"| ?\p{Nd}+"
    r"| ?[^\s\x1c-\x1f\p{L}\p{Nd}\p{Nl}\p{No}]+"
    rf"|{WS}+(?!{NOT_WS})"
    rf"|{WS}+"
)


def bytes_to_unicode():
    """GPT-2's reversible byte -> printable unicode character table (used by ByteLevel)."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


def build_tokenizer(tok_json, model_max_length):
    with open(tok_json, encoding="utf-8") as fh:
        merges_ids = [tuple(p) for p in json.load(fh)["merges"]]

    # Replay the merges exactly as BPETokenizer.load does.
    id_to_bytes = [None] * BYTE_OFFSET + [bytes([b]) for b in range(256)]
    for a, b in merges_ids:
        id_to_bytes.append(id_to_bytes[a] + id_to_bytes[b])

    b2u = bytes_to_unicode()
    to_str = lambda bs: "".join(b2u[x] for x in bs)
    vocab = {tok: i for i, tok in enumerate(SPECIAL_TOKENS)}
    for i in range(BYTE_OFFSET, len(id_to_bytes)):
        s = to_str(id_to_bytes[i])
        if s in vocab:
            raise ValueError(f"token id {i} has the same bytes as id {vocab[s]}; vocab is not invertible")
        vocab[s] = i
    merges = [(to_str(id_to_bytes[a]), to_str(id_to_bytes[b])) for a, b in merges_ids]

    tok = Tokenizer(models.BPE(vocab=vocab, merges=merges, unk_token="<unk>", fuse_unk=False))
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(PATTERN), behavior="isolated"),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    tok.decoder = decoders.ByteLevel()
    tok.add_special_tokens([AddedToken(t, special=True, normalized=False) for t in SPECIAL_TOKENS])

    return PreTrainedTokenizerFast(
        tokenizer_object=tok,
        pad_token="<pad>", unk_token="<unk>", bos_token="<s>", eos_token="</s>",
        model_max_length=model_max_length,
        clean_up_tokenization_spaces=False,
        split_special_tokens=True,   # the original tokenizer never turned literal "</s>" text into a special id
    ), len(id_to_bytes)


def convert_weights(src_state, n_layer, d_model):
    sd = {"model.embed_tokens.weight": src_state["tok_emb.weight"],
          "model.norm.weight": src_state["norm.weight"]}
    for i in range(n_layer):
        p, q = f"blocks.{i}.", f"model.layers.{i}."
        wq, wk, wv = src_state[p + "attn.qkv.weight"].split(d_model, dim=0)
        sd.update({
            q + "input_layernorm.weight": src_state[p + "norm1.weight"],
            q + "self_attn.q_proj.weight": wq,
            q + "self_attn.k_proj.weight": wk,
            q + "self_attn.v_proj.weight": wv,
            q + "self_attn.o_proj.weight": src_state[p + "attn.proj.weight"],
            q + "post_attention_layernorm.weight": src_state[p + "norm2.weight"],
            q + "mlp.gate_proj.weight": src_state[p + "ffn.w_gate.weight"],
            q + "mlp.up_proj.weight": src_state[p + "ffn.w_up.weight"],
            q + "mlp.down_proj.weight": src_state[p + "ffn.w_down.weight"],
        })
    return {k: v.clone().contiguous() for k, v in sd.items()}


def main(src_dir, out_dir):
    pkg = torch.load(os.path.join(src_dir, "model.pt"), map_location="cpu", weights_only=False)
    cfg = pkg["config"]
    state = pkg["model"]
    used = {"tok_emb.weight", "norm.weight", "lm_head.weight"} | {
        f"blocks.{i}.{n}" for i in range(cfg["n_layer"]) for n in
        ["norm1.weight", "attn.qkv.weight", "attn.proj.weight", "norm2.weight",
         "ffn.w_gate.weight", "ffn.w_up.weight", "ffn.w_down.weight"]}
    extra = set(state) - used
    assert not extra, f"unexpected weights in checkpoint: {sorted(extra)}"
    assert torch.equal(state["lm_head.weight"], state["tok_emb.weight"]), "embeddings are not tied"

    tokenizer, n_vocab = build_tokenizer(os.path.join(src_dir, "tokenizer.json"), cfg["max_len"])
    assert n_vocab == cfg["vocab_size"], (n_vocab, cfg["vocab_size"])

    config = LlamaConfig(
        vocab_size=cfg["vocab_size"],
        hidden_size=cfg["d_model"],
        intermediate_size=cfg["ffn_hidden"],
        num_hidden_layers=cfg["n_layer"],
        num_attention_heads=cfg["n_head"],
        num_key_value_heads=cfg["n_head"],
        head_dim=cfg["d_model"] // cfg["n_head"],
        max_position_embeddings=cfg["max_len"],
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        hidden_act="silu",
        attention_bias=False,
        mlp_bias=False,
        tie_word_embeddings=True,
        pad_token_id=PAD_ID, bos_token_id=BOS_ID, eos_token_id=EOS_ID,
    )
    model = LlamaForCausalLM(config)
    missing, unexpected = model.load_state_dict(convert_weights(state, cfg["n_layer"], cfg["d_model"]), strict=False)
    missing = [k for k in missing if k != "lm_head.weight"]           # tied to embed_tokens
    assert not missing and not unexpected, (missing, unexpected)
    model.tie_weights()
    assert model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr()
    model.eval()

    # Best setting on the Phase 1 dev set (BERTScore F1 0.840): greedy, repetition penalty 1.15, no repeated 4-grams.
    model.generation_config = GenerationConfig(
        do_sample=False, repetition_penalty=1.15, no_repeat_ngram_size=4, max_new_tokens=256,
        bos_token_id=BOS_ID, eos_token_id=EOS_ID, pad_token_id=PAD_ID,
    )

    os.makedirs(out_dir, exist_ok=True)
    model.save_pretrained(out_dir, safe_serialization=True)
    tokenizer.save_pretrained(out_dir)
    # transformers 5 writes "TokenizersBackend", which 4.x cannot load; PreTrainedTokenizerFast works in both.
    tc_path = os.path.join(out_dir, "tokenizer_config.json")
    with open(tc_path, encoding="utf-8") as fh:
        tc = json.load(fh)
    tc["tokenizer_class"] = "PreTrainedTokenizerFast"
    tc["model_input_names"] = ["input_ids", "attention_mask"]   # no token_type_ids (4.x generate() rejects them)
    with open(tc_path, "w", encoding="utf-8") as fh:
        json.dump(tc, fh, indent=2)
    shutil.copy(os.path.join(src_dir, "model_info.json"), os.path.join(out_dir, "training_info.json"))
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Saved Llama model ({n_params:,} parameters) and tokenizer ({len(tokenizer)} tokens) to {out_dir}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
