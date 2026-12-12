"""Decoder-only Transformer with multi-head latent attention (MLA), written from scratch in PyTorch.

Same as LegalDecoderLM (pre-norm RMSNorm, SwiGLU, tied embeddings), except the attention:
keys and values are rebuilt from a small per-token latent vector (only the latent is cached),
and position information travels in separate decoupled-RoPE dimensions (DeepSeek-V2 style).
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


def rope_tables(max_len, rope_dim, base=10000.0):
    """cos/sin tables for rotary position embeddings, shape (max_len, rope_dim // 2)."""
    inv_freq = 1.0 / (base ** (torch.arange(0, rope_dim, 2).float() / rope_dim))
    angles = torch.outer(torch.arange(max_len).float(), inv_freq)
    return angles.cos(), angles.sin()


def apply_rope(x, cos, sin):
    """Rotate pairs of dimensions of x (..., T, rope_dim) by a position-dependent angle."""
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    cos, sin = cos.to(x.dtype), sin.to(x.dtype)
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class MultiHeadLatentAttention(nn.Module):
    """Causal multi-head latent attention.

    Content part:  x -> latent c_kv (kv_latent_dim) -> per-head keys and values (up-projections).
    Position part: separate RoPE dims on each query head + one shared RoPE key per token.
    Cache per token: c_kv + the RoPE key, instead of full keys and values for every head.
    """
    def __init__(self, d_model, n_head, kv_latent_dim, rope_dim, dropout):
        super().__init__()
        self.n_head = n_head
        self.head_dim = d_model // n_head                                  # 64: content dims of q/k, and v size
        self.rope_dim = rope_dim                                           # 32: position dims of q/k
        self.w_q = nn.Linear(d_model, n_head * (self.head_dim + rope_dim), bias=False)
        self.w_dkv = nn.Linear(d_model, kv_latent_dim, bias=False)        # down-projection to the latent
        self.kv_norm = RMSNorm(kv_latent_dim)
        self.w_uk = nn.Linear(kv_latent_dim, d_model, bias=False)         # latent -> keys (content part)
        self.w_uv = nn.Linear(kv_latent_dim, d_model, bias=False)         # latent -> values
        self.w_kr = nn.Linear(d_model, rope_dim, bias=False)              # shared RoPE key, one per token
        self.proj = nn.Linear(d_model, d_model, bias=False)               # output projection
        self.dropout = dropout
        self.resid_drop = nn.Dropout(dropout)

    def forward(self, x, cos, sin, kv_cache=None):
        B, T, C = x.shape
        H, hd, rd = self.n_head, self.head_dim, self.rope_dim

        # Queries: content part (64) + position part (32, rotated by RoPE)
        q = self.w_q(x).view(B, T, H, hd + rd).transpose(1, 2)            # (B, H, T, 96)
        q_nope, q_rope = q.split([hd, rd], dim=-1)
        q = torch.cat([q_nope, apply_rope(q_rope, cos, sin)], dim=-1)     # (B, H, T, 96)

        # What gets cached: the latent and the shared RoPE key
        c_kv = self.kv_norm(self.w_dkv(x))                                # (B, T, latent)
        k_rope = apply_rope(self.w_kr(x).unsqueeze(1), cos, sin)          # (B, 1, T, rope_dim)
        if kv_cache is not None:
            c_kv = torch.cat([kv_cache[0], c_kv], dim=1)
            k_rope = torch.cat([kv_cache[1], k_rope], dim=2)
        S = c_kv.shape[1]                                                 # total length incl. cached tokens

        # Rebuild per-head keys and values from the latent
        k_nope = self.w_uk(c_kv).view(B, S, H, hd).transpose(1, 2)        # (B, H, S, 64)
        v = self.w_uv(c_kv).view(B, S, H, hd).transpose(1, 2)             # (B, H, S, 64)
        k = torch.cat([k_nope, k_rope.expand(B, H, S, rd)], dim=-1)       # (B, H, S, 96)

        y = F.scaled_dot_product_attention(
            q, k, v,
            is_causal=kv_cache is None,
            dropout_p=self.dropout if self.training else 0.0,
        )                                                                 # (B, H, T, 64)
        y = y.transpose(1, 2).contiguous().view(B, T, C)                  # (B, T, 576)
        return self.resid_drop(self.proj(y)), (c_kv, k_rope)


class SwiGLU(nn.Module):
    def __init__(self, d_model, hidden, dropout):
        super().__init__()
        self.w_gate = nn.Linear(d_model, hidden, bias=False)
        self.w_up = nn.Linear(d_model, hidden, bias=False)
        self.w_down = nn.Linear(hidden, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return self.drop(self.w_down(F.silu(self.w_gate(x)) * self.w_up(x)))


class DecoderBlock(nn.Module):
    def __init__(self, d_model, n_head, ffn_hidden, dropout, kv_latent_dim, rope_dim):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = MultiHeadLatentAttention(d_model, n_head, kv_latent_dim, rope_dim, dropout)
        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, ffn_hidden, dropout)

    def forward(self, x, cos, sin, kv_cache=None):
        a, new_cache = self.attn(self.norm1(x), cos, sin, kv_cache)
        x = x + a
        x = x + self.ffn(self.norm2(x))
        return x, new_cache


class LegalDecoderLM(nn.Module):
    def __init__(self, vocab_size, d_model, n_layer, n_head, ffn_hidden, max_len, dropout=0.0,
                 kv_latent_dim=128, rope_dim=32):
        super().__init__()
        self.config = dict(vocab_size=vocab_size, d_model=d_model, n_layer=n_layer, n_head=n_head,
                           ffn_hidden=ffn_hidden, max_len=max_len, dropout=dropout,
                           kv_latent_dim=kv_latent_dim, rope_dim=rope_dim)
        self.max_len = max_len
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([DecoderBlock(d_model, n_head, ffn_hidden, dropout, kv_latent_dim, rope_dim)
                                     for _ in range(n_layer)])
        self.norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight                         # weight tying

        cos, sin = rope_tables(max_len, rope_dim)                         # RoPE only on the rope_dim part
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init_weights)
        for name, p in self.named_parameters():                           # smaller init for residual outputs
            if name.endswith("proj.weight") or name.endswith("w_down.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * n_layer))

    @staticmethod
    def _init_weights(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def kv_cache_values_per_token(self):
        """Numbers stored in the KV cache per token, summed over all layers."""
        return len(self.blocks) * (self.config["kv_latent_dim"] + self.config["rope_dim"])

    def forward(self, input_ids, labels=None, kv_caches=None, use_cache=False):
        B, T = input_ids.shape
        past_len = kv_caches[0][0].shape[1] if kv_caches is not None else 0   # cached latent: (B, S, latent)
        assert past_len + T <= self.max_len, "sequence longer than the context length"
        cos = self.rope_cos[past_len:past_len + T]
        sin = self.rope_sin[past_len:past_len + T]

        x = self.drop(self.tok_emb(input_ids))
        new_caches = []
        for i, block in enumerate(self.blocks):
            x, cache = block(x, cos, sin, kv_caches[i] if kv_caches is not None else None)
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
    """Rebuild a LegalDecoderLM (MLA) from a saved model.pt (weights + config). Returns (model, info)."""
    pkg = torch.load(model_file, map_location=device, weights_only=False)
    model = LegalDecoderLM(**pkg["config"]).to(device)
    model.load_state_dict(pkg["model"])
    model.eval()
    info = {k: v for k, v in pkg.items() if k != "model"}
    return model, info
