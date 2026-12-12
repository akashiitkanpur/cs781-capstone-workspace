"""Encoder-decoder Transformer for the CS781 capstone (architecture 4), written from scratch in PyTorch.

The prompt goes to a bidirectional encoder; a causal decoder writes the continuation and reads the
encoder's output through cross-attention in every layer. One embedding matrix is shared by the
encoder input, the decoder input and the output layer. Building blocks as in legal_decoder.py:
pre-norm RMSNorm, RoPE (self-attention only), SwiGLU, KV cache for generation.

How a training block of T tokens is used (prefix_len = P):
    encoder input : tokens 0 .. P-1               (the prompt)
    decoder input : tokens P-1 .. T-1             (last prompt token + the continuation)
    decoder output: position j predicts token P+j (loss on tokens P .. T-1)

Same interface as legal_prefix_lm.py, so the notebook's training, validation and generation cells
work unchanged; the class keeps the name LegalDecoderLM for that reason.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    """Scale each vector to unit root-mean-square, then by a learned per-dimension weight."""
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        x_f = x.float()
        x_f = x_f * torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_f * self.weight).type_as(x)


def rope_tables(max_len, head_dim, base=10000.0):
    """cos/sin tables for rotary position embeddings, shape (max_len, head_dim // 2)."""
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
    angles = torch.outer(torch.arange(max_len).float(), inv_freq)
    return angles.cos(), angles.sin()


def apply_rope(x, cos, sin):
    """Rotate pairs of dimensions of x (B, heads, T, head_dim) by a position-dependent angle."""
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    cos, sin = cos.to(x.dtype), sin.to(x.dtype)
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


def prefix_lm_labels(input_ids, prefix_len):
    """Same helper as legal_prefix_lm.py: input_ids with the prompt part set to -100.
    The encoder-decoder only scores tokens prefix_len .. T-1, so the prompt is never a target."""
    labels = input_ids.clone()
    labels[:, :prefix_len] = -100
    return labels


class SelfAttention(nn.Module):
    """Multi-head self-attention with RoPE.
    Encoder: is_causal=False (every prompt token sees every other one).
    Decoder: is_causal=True while training; one token at a time with a KV cache while generating."""
    def __init__(self, d_model, n_head, dropout):
        super().__init__()
        self.n_head = n_head
        self.head_dim = d_model // n_head
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.dropout = dropout
        self.resid_drop = nn.Dropout(dropout)

    def forward(self, x, cos, sin, kv_cache=None, is_causal=False):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=-1)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)   # (B, 9, T, 64)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)

        if kv_cache is not None:
            k = torch.cat([kv_cache[0], k], dim=2)
            v = torch.cat([kv_cache[1], v], dim=2)

        y = F.scaled_dot_product_attention(
            q, k, v,
            is_causal=is_causal,
            dropout_p=self.dropout if self.training else 0.0,
        )
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_drop(self.proj(y)), (k, v)


class CrossAttention(nn.Module):
    """Decoder tokens (queries) attend to every encoder output (keys/values). No mask, no RoPE."""
    def __init__(self, d_model, n_head, dropout):
        super().__init__()
        self.n_head = n_head
        self.head_dim = d_model // n_head
        self.q = nn.Linear(d_model, d_model, bias=False)
        self.kv = nn.Linear(d_model, 2 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.dropout = dropout
        self.resid_drop = nn.Dropout(dropout)

    def memory_kv(self, memory):
        """Keys/values of the encoder output, computed once per prompt: (B, S, C) -> 2 x (B, heads, S, head_dim)."""
        B, S, C = memory.shape
        k, v = self.kv(memory).split(C, dim=-1)
        k = k.view(B, S, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, S, self.n_head, self.head_dim).transpose(1, 2)
        return k, v

    def forward(self, x, memory_kv):
        B, T, C = x.shape
        q = self.q(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)   # (B, 9, T, 64)
        k, v = memory_kv                                                       # (B, 9, S, 64) each
        y = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout if self.training else 0.0)
        y = y.transpose(1, 2).contiguous().view(B, T, C)                       # (B, T, 576)
        return self.resid_drop(self.proj(y))


class SwiGLU(nn.Module):
    def __init__(self, d_model, hidden, dropout):
        super().__init__()
        self.w_gate = nn.Linear(d_model, hidden, bias=False)
        self.w_up = nn.Linear(d_model, hidden, bias=False)
        self.w_down = nn.Linear(hidden, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return self.drop(self.w_down(F.silu(self.w_gate(x)) * self.w_up(x)))


class EncoderBlock(nn.Module):
    def __init__(self, d_model, n_head, ffn_hidden, dropout):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = SelfAttention(d_model, n_head, dropout)
        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, ffn_hidden, dropout)

    def forward(self, x, cos, sin):
        a, _ = self.attn(self.norm1(x), cos, sin, is_causal=False)   # bidirectional
        x = x + a
        x = x + self.ffn(self.norm2(x))
        return x


class DecoderBlock(nn.Module):
    def __init__(self, d_model, n_head, ffn_hidden, dropout):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = SelfAttention(d_model, n_head, dropout)
        self.norm2 = RMSNorm(d_model)
        self.cross = CrossAttention(d_model, n_head, dropout)
        self.norm3 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, ffn_hidden, dropout)

    def forward(self, x, cos, sin, memory_kv, self_cache=None):
        a, new_cache = self.attn(self.norm1(x), cos, sin, self_cache, is_causal=self_cache is None)
        x = x + a                                        # 1. causal self-attention over the continuation
        x = x + self.cross(self.norm2(x), memory_kv)     # 2. read the prompt through the encoder output
        x = x + self.ffn(self.norm3(x))                  # 3. feed-forward
        return x, new_cache


class LegalDecoderLM(nn.Module):
    """Encoder-decoder language model (named LegalDecoderLM so the notebook cells work unchanged)."""
    def __init__(self, vocab_size, d_model, n_enc_layer, n_dec_layer, n_head, ffn_hidden, max_len, dropout=0.0):
        super().__init__()
        self.config = dict(vocab_size=vocab_size, d_model=d_model, n_enc_layer=n_enc_layer,
                           n_dec_layer=n_dec_layer, n_head=n_head, ffn_hidden=ffn_hidden,
                           max_len=max_len, dropout=dropout)
        self.max_len = max_len
        self.tok_emb = nn.Embedding(vocab_size, d_model)     # shared by encoder, decoder and output layer
        self.drop = nn.Dropout(dropout)
        self.encoder = nn.ModuleList([EncoderBlock(d_model, n_head, ffn_hidden, dropout)
                                      for _ in range(n_enc_layer)])
        self.enc_norm = RMSNorm(d_model)
        self.decoder = nn.ModuleList([DecoderBlock(d_model, n_head, ffn_hidden, dropout)
                                      for _ in range(n_dec_layer)])
        self.dec_norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

        cos, sin = rope_tables(max_len, d_model // n_head)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init_weights)
        # Residual output layers start small: an encoder block adds 2 branches, a decoder block adds 3
        for name, p in self.named_parameters():
            if name.endswith("proj.weight") or name.endswith("w_down.weight"):
                n_branches = 2 * n_enc_layer if name.startswith("encoder.") else 3 * n_dec_layer
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(n_branches))

    @staticmethod
    def _init_weights(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def encode(self, src_ids):
        """Read the prompt with full (bidirectional) attention: (B, S) token ids -> (B, S, d_model)."""
        S = src_ids.size(1)
        cos, sin = self.rope_cos[:S], self.rope_sin[:S]
        h = self.drop(self.tok_emb(src_ids))
        for block in self.encoder:
            h = block(h, cos, sin)
        return self.enc_norm(h)

    def forward(self, input_ids, labels=None, kv_caches=None, use_cache=False, prefix_len=None):
        if kv_caches is None:
            # New block or prompt: the encoder reads tokens [0, P), the decoder starts at token P-1
            B, T = input_ids.shape
            assert prefix_len is not None and 1 <= prefix_len <= T, "pass prefix_len between 1 and T"
            assert T <= self.max_len, "sequence longer than the context length"
            memory = self.encode(input_ids[:, :prefix_len])                       # (B, P, C)
            memory_kvs = [blk.cross.memory_kv(memory) for blk in self.decoder]    # once per layer
            self_caches = [None] * len(self.decoder)
            dec_ids = input_ids[:, prefix_len - 1:]                               # (B, T-P+1)
            past_len = 0
        else:
            # Generation step: feed only the new token, reuse the self-attention and cross-attention caches
            self_caches = [c[0] for c in kv_caches]
            memory_kvs = [c[1] for c in kv_caches]
            dec_ids = input_ids
            past_len = self_caches[0][0].shape[2]

        Td = dec_ids.size(1)
        assert past_len + Td <= self.max_len, "continuation longer than the context length"
        cos = self.rope_cos[past_len:past_len + Td]
        sin = self.rope_sin[past_len:past_len + Td]

        x = self.drop(self.tok_emb(dec_ids))
        new_caches = []
        for block, self_cache, memory_kv in zip(self.decoder, self_caches, memory_kvs):
            x, new_self_cache = block(x, cos, sin, memory_kv, self_cache)
            new_caches.append((new_self_cache, memory_kv))
        x = self.dec_norm(x)

        if use_cache:
            return {"logits": self.lm_head(x[:, -1:, :]), "kv_caches": new_caches}

        logits = self.lm_head(x)                  # (B, T-P+1, vocab): logits[:, j] predicts token P+j
        loss = None
        if labels is not None:
            targets = labels[:, prefix_len:]      # (B, T-P): the continuation tokens
            loss = F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.size(-1)),
                                   targets.reshape(-1), ignore_index=-100)
        return {"loss": loss, "logits": logits}


def load_legal_decoder(model_file, device="cpu"):
    """Rebuild a LegalDecoderLM from a saved model.pt (weights + config). Returns (model, info)."""
    pkg = torch.load(model_file, map_location=device, weights_only=False)
    model = LegalDecoderLM(**pkg["config"]).to(device)
    model.load_state_dict(pkg["model"])
    model.eval()
    info = {k: v for k, v in pkg.items() if k != "model"}   # step, val_loss, config
    return model, info
