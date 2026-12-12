"""Indian Legal LM task models (CS781 capstone, Phases 2-7), loadable with `trust_remote_code=True`.

The backbone is the Phase 1 legal LM (pre-norm RMSNorm, RoPE, SwiGLU), run **bidirectionally** for
understanding tasks: every token attends to every non-padding token in its window. Module names match
the original training code, so the fine-tuned checkpoints load unchanged.

Task heads live in this one file and each Hub repo's config.json picks its class via `auto_map`.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import PretrainedConfig, PreTrainedModel


# ============================================================================ config
class LegalLMConfig(PretrainedConfig):
    model_type = "legal_lm"

    def __init__(self, vocab_size=32768, d_model=576, n_layer=10, n_head=9, ffn_hidden=1536, max_len=1024,
                 attention="mha", bidirectional=True, rms_eps=1e-6, rope_base=10000.0,
                 pad_token_id=0, unk_token_id=1, bos_token_id=2, eos_token_id=3, **kwargs):
        self.vocab_size, self.d_model, self.n_layer, self.n_head = vocab_size, d_model, n_layer, n_head
        self.ffn_hidden, self.max_len, self.attention, self.bidirectional = ffn_hidden, max_len, attention, bidirectional
        self.rms_eps, self.rope_base, self.unk_token_id = rms_eps, rope_base, unk_token_id
        super().__init__(pad_token_id=pad_token_id, bos_token_id=bos_token_id, eos_token_id=eos_token_id, **kwargs)


# ============================================================================ backbone
class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        x_f = x.float()
        x_f = x_f * torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_f * self.weight).type_as(x)


def rope_tables(max_len, head_dim, base=10000.0):
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
    angles = torch.outer(torch.arange(max_len).float(), inv_freq)
    return angles.cos(), angles.sin()


def apply_rope(x, cos, sin):
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    cos, sin = cos.to(x.dtype), sin.to(x.dtype)
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class MHAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.n_head, self.head_dim = cfg.n_head, cfg.d_model // cfg.n_head
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

    def forward(self, x, cos, sin, mask):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=-1)
        q, k, v = (t.view(B, T, self.n_head, self.head_dim).transpose(1, 2) for t in (q, k, v))
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.proj(y.transpose(1, 2).reshape(B, T, C))


ATTENTION = {"mha": MHAttention}


class SwiGLU(nn.Module):
    def __init__(self, d_model, hidden):
        super().__init__()
        self.w_gate = nn.Linear(d_model, hidden, bias=False)
        self.w_up = nn.Linear(d_model, hidden, bias=False)
        self.w_down = nn.Linear(hidden, d_model, bias=False)

    def forward(self, x):
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model, cfg.rms_eps)
        self.attn = ATTENTION[cfg.attention](cfg)
        self.norm2 = RMSNorm(cfg.d_model, cfg.rms_eps)
        self.ffn = SwiGLU(cfg.d_model, cfg.ffn_hidden)


class Backbone(nn.Module):
    """input_ids [N, T], attention_mask [N, T] (1 = real token) -> hidden states [N, T, d_model]."""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.norm = RMSNorm(cfg.d_model, cfg.rms_eps)
        self._rope = None          # built on first use: buffers made in __init__ stay empty when transformers
                                   # creates the model on the "meta" device before loading the weights

    def rope(self, T, device):
        if self._rope is None or self._rope[0].device != device:
            cos, sin = rope_tables(self.cfg.max_len, self.cfg.d_model // self.cfg.n_head, self.cfg.rope_base)
            self._rope = (cos.to(device), sin.to(device))
        return self._rope[0][:T], self._rope[1][:T]

    def forward(self, input_ids, attention_mask):
        B, T = input_ids.shape
        cos, sin = self.rope(T, input_ids.device)
        mask = attention_mask.bool()[:, None, None, :]                       # padding keys are hidden
        if not self.cfg.bidirectional:
            mask = mask & torch.ones(T, T, dtype=torch.bool, device=input_ids.device).tril()
        x = self.tok_emb(input_ids)
        for blk in self.blocks:
            x = x + blk.attn(blk.norm1(x), cos, sin, mask)
            x = x + blk.ffn(blk.norm2(x))
        return self.norm(x)


class LegalLMPreTrainedModel(PreTrainedModel):
    config_class = LegalLMConfig
    base_model_prefix = "backbone"
    _no_split_modules = ["Block"]

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, RMSNorm):
            nn.init.ones_(module.weight)

    def _device(self):
        return next(self.parameters()).device

    @staticmethod
    def _pad(windows, pad_id):
        T = max(len(w) for w in windows)
        ids = torch.full((len(windows), T), pad_id, dtype=torch.long)
        mask = torch.zeros(len(windows), T, dtype=torch.long)
        for j, w in enumerate(windows):
            ids[j, :len(w)] = torch.tensor(w)
            mask[j, :len(w)] = 1
        return ids, mask


# ============================================================================ Phase 4: case outcome
class LegalLMForCaseClassification(LegalLMPreTrainedModel):
    """Whole-judgment classifier (Phase 4, CJPE).

    A case is cut into its last `n_chunks` windows of `chunk_len` tokens (each `<s> ... </s>`). Every
    window is encoded and mean-pooled; a learned attention pooling combines the windows; a linear head
    gives P(label). The label is 1 when P(1) >= `decision_threshold` (tuned on dev).
    """

    def __init__(self, config):
        super().__init__(config)
        d = config.d_model
        self.backbone = Backbone(config)
        self.pool_score = nn.Sequential(nn.Linear(d, d), nn.Tanh(), nn.Linear(d, 1))
        self.head = nn.Linear(d, config.num_labels)
        self.post_init()

    def forward(self, input_ids, attention_mask, n_windows, labels=None, return_weights=False):
        h = self.backbone(input_ids, attention_mask)                          # [N, T, D]
        m = attention_mask.unsqueeze(-1).to(h.dtype)
        win = (h * m).sum(1) / m.sum(1).clamp(min=1)                          # [N, D]
        n_windows = torch.as_tensor(n_windows)
        per_case = nn.utils.rnn.pad_sequence(list(win.split(n_windows.tolist())), batch_first=True)   # [B, K, D]
        valid = torch.arange(per_case.shape[1], device=win.device)[None] < n_windows.to(win.device)[:, None]
        score = self.pool_score(per_case).squeeze(-1).float().masked_fill(~valid, float("-inf"))
        w = score.softmax(-1)
        logits = self.head((w.unsqueeze(-1).to(per_case.dtype) * per_case).sum(1))   # [B, num_labels]
        out = {"logits": logits}
        if labels is not None:
            out["loss"] = F.cross_entropy(logits, labels)
        if return_weights:
            out["window_weights"] = w
        return out

    # ------------------------------------------------------------------ text -> windows (as in training)
    def case_windows(self, text, tokenizer):
        c = self.config
        if len(text) > c.head_chars + c.tail_chars:
            text = text[:c.head_chars] + "\n" + text[-c.tail_chars:]
        ids = tokenizer.encode(text, add_special_tokens=False)
        if len(ids) > c.keep_head_tokens + c.keep_tail_tokens:
            ids = ids[:c.keep_head_tokens] + ids[-c.keep_tail_tokens:]
        L = c.chunk_len - 2
        last = ids[-L * c.n_chunks:]
        parts = [last[i:i + L] for i in range(0, len(last), L)]
        parts = [p for p in parts if p] or [[c.unk_token_id]]
        return [[c.bos_token_id] + p + [c.eos_token_id] for p in parts]

    @torch.no_grad()
    def predict(self, texts, tokenizer, batch_size=8, threshold=None):
        """texts: str or list of str -> list of {"label", "label_id", "prob_accepted"}."""
        single = isinstance(texts, str)
        texts = [texts] if single else list(texts)
        thr = self.config.decision_threshold if threshold is None else threshold
        self.eval()
        out = []
        for i in range(0, len(texts), batch_size):
            wins = [self.case_windows(t, tokenizer) for t in texts[i:i + batch_size]]
            ids, mask = self._pad([w for ws in wins for w in ws], self.config.pad_token_id)
            logits = self(ids.to(self._device()), mask.to(self._device()), [len(ws) for ws in wins])["logits"]
            for p in logits.float().softmax(-1)[:, 1].tolist():
                lab = int(p >= thr)
                out.append({"label": self.config.id2label[lab], "label_id": lab, "prob_accepted": p})
        return out[0] if single else out
