"""Prefix-LM with grouped-query attention (GQA) for the CS781 capstone (architecture 3), written from scratch in PyTorch.

Same building blocks as legal_decoder.py: pre-norm RMSNorm, rotary position embeddings (RoPE),
SwiGLU feed-forward, tied input/output embeddings, KV cache for generation. Two changes:
  1. Prefix-LM attention: the first `prefix_len` tokens (the prompt) attend to each other in both
     directions; tokens after them attend causally (whole prefix + earlier continuation tokens).
  2. Grouped-query attention: 9 query heads share 3 key/value heads, so the KV cache is 3x smaller.

Same interface as legal_decoder.py, plus one forward argument:
  prefix_len=None -> plain causal attention (exactly what legal_decoder.py does)
  prefix_len=P    -> positions 0..P-1 form the bidirectional prefix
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


def prefix_lm_mask(T, prefix_len, device):
    """Boolean mask (T, T): entry [i, j] is True if query i may attend to key j.

    Example, T = 5, prefix_len = 3 (rows = queries, columns = keys):
        [[1, 1, 1, 0, 0],    <- prefix tokens see the whole prefix, both directions
         [1, 1, 1, 0, 0],
         [1, 1, 1, 0, 0],
         [1, 1, 1, 1, 0],    <- continuation tokens see the prefix + earlier continuation tokens
         [1, 1, 1, 1, 1]]
    """
    pos = torch.arange(T, device=device)            # (T,)
    causal = pos[None, :] <= pos[:, None]           # (T, T): key j <= query i
    key_in_prefix = (pos < prefix_len)[None, :]     # (1, T): key j is inside the prefix
    return causal | key_in_prefix                   # (T, T); SDPA broadcasts it over batch and heads


def prefix_lm_labels(input_ids, prefix_len):
    """Copy of input_ids with the prefix set to -100, so the loss ignores it.

    forward() shifts labels by one (position t predicts token t+1), so:
      - positions 0 .. prefix_len-2 get no loss (they could see their next token through the bidirectional prefix)
      - position prefix_len-1 (last prompt token) predicts the first continuation token, as in generation
      - continuation positions predict the next token, as in a normal decoder
    """
    labels = input_ids.clone()
    labels[:, :prefix_len] = -100
    return labels


class GroupedQueryAttention(nn.Module):
    def __init__(self, d_model, n_head, n_kv_head, dropout):
        super().__init__()
        assert n_head % n_kv_head == 0, "n_head must be divisible by n_kv_head"
        self.n_head, self.n_kv_head = n_head, n_kv_head
        self.head_dim = d_model // n_head                  # 576 / 9 = 64
        self.kv_dim = n_kv_head * self.head_dim            # 3 * 64 = 192
        self.qkv = nn.Linear(d_model, d_model + 2 * self.kv_dim, bias=False)   # 576 -> 576 (Q) + 192 (K) + 192 (V)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.dropout = dropout
        self.resid_drop = nn.Dropout(dropout)

    def forward(self, x, cos, sin, kv_cache=None, attn_mask=None, is_causal=False):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split([C, self.kv_dim, self.kv_dim], dim=-1)   # (B,T,576), (B,T,192), (B,T,192)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)         # (B, 9, T, 64)
        k = k.view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)      # (B, 3, T, 64)
        v = v.view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)      # (B, 3, T, 64)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)

        if kv_cache is not None:
            k = torch.cat([kv_cache[0], k], dim=2)
            v = torch.cat([kv_cache[1], v], dim=2)
        new_cache = (k, v)                                   # cache stores only the 3 KV heads

        rep = self.n_head // self.n_kv_head                  # each KV head serves 3 query heads
        k = k.repeat_interleave(rep, dim=1)                  # (B, 3, S, 64) -> (B, 9, S, 64)
        v = v.repeat_interleave(rep, dim=1)

        y = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_mask,
            is_causal=is_causal,
            dropout_p=self.dropout if self.training else 0.0,
        )
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_drop(self.proj(y)), new_cache


class SwiGLU(nn.Module):
    def __init__(self, d_model, hidden, dropout):
        super().__init__()
        self.w_gate = nn.Linear(d_model, hidden, bias=False)
        self.w_up = nn.Linear(d_model, hidden, bias=False)
        self.w_down = nn.Linear(hidden, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return self.drop(self.w_down(F.silu(self.w_gate(x)) * self.w_up(x)))


class PrefixLMBlock(nn.Module):
    def __init__(self, d_model, n_head, n_kv_head, ffn_hidden, dropout):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = GroupedQueryAttention(d_model, n_head, n_kv_head, dropout)
        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, ffn_hidden, dropout)

    def forward(self, x, cos, sin, kv_cache=None, attn_mask=None, is_causal=False):
        a, new_cache = self.attn(self.norm1(x), cos, sin, kv_cache, attn_mask, is_causal)
        x = x + a
        x = x + self.ffn(self.norm2(x))
        return x, new_cache


class LegalDecoderLM(nn.Module):
    def __init__(self, vocab_size, d_model, n_layer, n_head, ffn_hidden, max_len, dropout=0.0, n_kv_head=3):
        super().__init__()
        self.config = dict(vocab_size=vocab_size, d_model=d_model, n_layer=n_layer, n_head=n_head,
                           ffn_hidden=ffn_hidden, max_len=max_len, dropout=dropout, n_kv_head=n_kv_head)
        self.max_len = max_len
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([PrefixLMBlock(d_model, n_head, n_kv_head, ffn_hidden, dropout)
                                     for _ in range(n_layer)])
        self.norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

        cos, sin = rope_tables(max_len, d_model // n_head)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init_weights)
        for name, p in self.named_parameters():
            if name.endswith("proj.weight") or name.endswith("w_down.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * n_layer))

    @staticmethod
    def _init_weights(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, input_ids, labels=None, kv_caches=None, use_cache=False, prefix_len=None):
        B, T = input_ids.shape
        past_len = kv_caches[0][0].shape[2] if kv_caches is not None else 0
        assert past_len + T <= self.max_len, "sequence longer than the context length"
        cos = self.rope_cos[past_len:past_len + T]
        sin = self.rope_sin[past_len:past_len + T]

        # Choose the attention pattern once; every layer uses the same one
        if kv_caches is not None:
            attn_mask, is_causal = None, False      # decoding (T = 1): the new token sees the whole cache
        elif prefix_len is None:
            attn_mask, is_causal = None, True       # plain causal, same as legal_decoder.py
        elif prefix_len >= T:
            attn_mask, is_causal = None, False      # whole input is prefix (reading the prompt): fully bidirectional
        else:
            attn_mask, is_causal = prefix_lm_mask(T, prefix_len, input_ids.device), False

        x = self.drop(self.tok_emb(input_ids))
        new_caches = []
        for i, block in enumerate(self.blocks):
            x, cache = block(x, cos, sin, kv_caches[i] if kv_caches is not None else None,
                             attn_mask, is_causal)
            new_caches.append(cache)
        x = self.norm(x)

        if use_cache:
            return {"logits": self.lm_head(x[:, -1:, :]), "kv_caches": new_caches}

        logits = self.lm_head(x)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.size(-1)),
                                   labels[:, 1:].reshape(-1), ignore_index=-100)
        return {"loss": loss, "logits": logits}


def load_legal_decoder(model_file, device="cpu"):
    """Rebuild a LegalDecoderLM from a saved model.pt (weights + config). Returns (model, info)."""
    pkg = torch.load(model_file, map_location=device, weights_only=False)
    model = LegalDecoderLM(**pkg["config"]).to(device)
    model.load_state_dict(pkg["model"])
    model.eval()
    info = {k: v for k, v in pkg.items() if k != "model"}   # step, val_loss, config
    return model, info
