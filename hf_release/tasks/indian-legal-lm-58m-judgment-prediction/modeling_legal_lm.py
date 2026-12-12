"""Indian Legal LM task models (CS781 capstone, Phases 2-7), loadable with `trust_remote_code=True`.

The backbone is the Phase 1 legal LM (pre-norm RMSNorm, RoPE, SwiGLU), run **bidirectionally** for
understanding tasks: every token attends to every non-padding token in its window. Module names match
the original training code, so the fine-tuned checkpoints load unchanged.

Task heads live in this one file and each Hub repo's config.json picks its class via `auto_map`.
"""

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import PretrainedConfig, PreTrainedModel


# ============================================================================ config
class LegalLMConfig(PretrainedConfig):
    model_type = "legal_lm"

    def __init__(self, vocab_size=32768, d_model=576, n_layer=10, n_head=9, ffn_hidden=1536, max_len=1024,
                 attention="mha", bidirectional=True, rms_eps=1e-6, rope_base=10000.0,
                 kv_latent_dim=128, rope_dim=32, adapter_bottleneck=0,
                 pad_token_id=0, unk_token_id=1, bos_token_id=2, eos_token_id=3, **kwargs):
        self.vocab_size, self.d_model, self.n_layer, self.n_head = vocab_size, d_model, n_layer, n_head
        self.ffn_hidden, self.max_len, self.attention, self.bidirectional = ffn_hidden, max_len, attention, bidirectional
        self.rms_eps, self.rope_base, self.unk_token_id = rms_eps, rope_base, unk_token_id
        self.kv_latent_dim, self.rope_dim, self.adapter_bottleneck = kv_latent_dim, rope_dim, adapter_bottleneck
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
    """Multi-head attention with a fused qkv projection (Phase 1 MHA decoder)."""

    def __init__(self, cfg):
        super().__init__()
        self.n_head, self.head_dim = cfg.n_head, cfg.d_model // cfg.n_head
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

    def forward(self, x, cos, sin, mask=None, cache=None, causal=False):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=-1)
        q, k, v = (t.view(B, T, self.n_head, self.head_dim).transpose(1, 2) for t in (q, k, v))
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        if cache is not None:
            k, v = torch.cat([cache[0], k], dim=2), torch.cat([cache[1], v], dim=2)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=causal)
        return self.proj(y.transpose(1, 2).reshape(B, T, C)), (k, v)


class MLAttention(nn.Module):
    """Multi-head latent attention (Phase 1 MLA decoder): keys and values are rebuilt from a small latent
    (`kv_latent_dim`), and RoPE acts on separate `rope_dim` dimensions with one shared rotary key per token."""

    def __init__(self, cfg):
        super().__init__()
        d, H = cfg.d_model, cfg.n_head
        self.n_head, self.head_dim, self.rope_dim = H, d // H, cfg.rope_dim
        self.w_q = nn.Linear(d, H * (self.head_dim + cfg.rope_dim), bias=False)
        self.w_dkv = nn.Linear(d, cfg.kv_latent_dim, bias=False)
        self.kv_norm = RMSNorm(cfg.kv_latent_dim, cfg.rms_eps)
        self.w_uk = nn.Linear(cfg.kv_latent_dim, d, bias=False)
        self.w_uv = nn.Linear(cfg.kv_latent_dim, d, bias=False)
        self.w_kr = nn.Linear(d, cfg.rope_dim, bias=False)
        self.proj = nn.Linear(d, d, bias=False)

    def forward(self, x, cos, sin, mask=None, cache=None, causal=False):
        B, T, C = x.shape
        H, hd, rd = self.n_head, self.head_dim, self.rope_dim
        q = self.w_q(x).view(B, T, H, hd + rd).transpose(1, 2)
        q_nope, q_rope = q.split([hd, rd], dim=-1)
        q = torch.cat([q_nope, apply_rope(q_rope, cos, sin)], dim=-1)
        c_kv = self.kv_norm(self.w_dkv(x))
        k_rope = apply_rope(self.w_kr(x).unsqueeze(1), cos, sin)
        if cache is not None:
            c_kv, k_rope = torch.cat([cache[0], c_kv], dim=1), torch.cat([cache[1], k_rope], dim=2)
        S = c_kv.shape[1]
        k_nope = self.w_uk(c_kv).view(B, S, H, hd).transpose(1, 2)
        v = self.w_uv(c_kv).view(B, S, H, hd).transpose(1, 2)
        k = torch.cat([k_nope, k_rope.expand(B, H, S, rd)], dim=-1)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=causal)
        return self.proj(y.transpose(1, 2).reshape(B, T, C)), (c_kv, k_rope)


ATTENTION = {"mha": MHAttention, "mla": MLAttention}


class BottleneckAdapter(nn.Module):
    """Houlsby adapter: y + up(silu(down(y)))."""

    def __init__(self, d, m):
        super().__init__()
        self.down, self.up = nn.Linear(d, m), nn.Linear(m, d)

    def forward(self, y):
        return y + self.up(F.silu(self.down(y)))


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
        if cfg.adapter_bottleneck:                                            # Houlsby adapters (Phase 6)
            self.ad_attn = BottleneckAdapter(cfg.d_model, cfg.adapter_bottleneck)
            self.ad_ffn = BottleneckAdapter(cfg.d_model, cfg.adapter_bottleneck)

    def forward(self, x, cos, sin, mask=None, cache=None, causal=False):
        a, new = self.attn(self.norm1(x), cos, sin, mask, cache, causal)
        x = x + (self.ad_attn(a) if hasattr(self, "ad_attn") else a)
        f = self.ffn(self.norm2(x))
        return x + (self.ad_ffn(f) if hasattr(self, "ad_ffn") else f), new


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

    def rope(self, T, device, start=0):
        if self._rope is None or self._rope[0].device != device or self._rope[0].shape[0] < start + T:
            dim = self.cfg.rope_dim if self.cfg.attention == "mla" else self.cfg.d_model // self.cfg.n_head
            cos, sin = rope_tables(max(self.cfg.max_len, start + T), dim, self.cfg.rope_base)
            self._rope = (cos.to(device), sin.to(device))
        return self._rope[0][start:start + T], self._rope[1][start:start + T]

    def forward(self, input_ids, attention_mask):
        B, T = input_ids.shape
        cos, sin = self.rope(T, input_ids.device)
        mask = attention_mask.bool()[:, None, None, :]                       # padding keys are hidden
        if not self.cfg.bidirectional:
            mask = mask & torch.ones(T, T, dtype=torch.bool, device=input_ids.device).tril()
        x = self.tok_emb(input_ids)
        for blk in self.blocks:
            x, _ = blk(x, cos, sin, mask)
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


# ============================================================================ shared helpers
def _byte_decoder():
    """GPT-2 ByteLevel table: printable stand-in character -> original byte."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def _ids(tokenizer, text):
    return tokenizer(text, add_special_tokens=False)["input_ids"]


# ============================================================================ Phase 2: named entities
class LegalLMForTokenClassification(LegalLMPreTrainedModel):
    """Legal named-entity tagger (Phase 2, L-NER): one BIO tag per token, returned as character spans.

    A document is read in windows of `window` tokens every `stride` tokens (the last window ends at the
    document end); each token takes its scores from the window where it is farthest from an edge. Tags
    are decoded with BIO-constrained Viterbi over the whole document, then turned into character spans.
    Use this repo's tokenizer: it splits runs of punctuation into single marks so entity ends can fall
    between them (the Phase 1 tokenizer keeps runs like ".[" together).
    """

    def __init__(self, config):
        super().__init__(config)
        self.backbone = Backbone(config)
        self.classifier = nn.Linear(config.d_model, config.num_labels)
        self.post_init()

    def forward(self, input_ids, attention_mask=None, labels=None):
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        logits = self.classifier(self.backbone(input_ids, attention_mask)).float()   # [B, T, num_tags]
        out = {"logits": logits}
        if labels is not None:
            out["loss"] = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1), ignore_index=-100)
        return out

    # ------------------------------------------------------------------ text -> tokens with character spans
    def token_spans(self, text, tokenizer):
        """ids plus [start, end) character span of every token; core = start moved past leading spaces."""
        if getattr(self, "_id_bytes", None) is None:
            dec = _byte_decoder()
            toks = tokenizer.convert_ids_to_tokens(list(range(len(tokenizer))))
            self._id_bytes = [b"" if i < 4 else bytes(dec[ch] for ch in t) for i, t in enumerate(toks)]
        ids = _ids(tokenizer, text)
        blen = [len(self._id_bytes[i]) for i in ids]
        char_of_byte = [i for i, ch in enumerate(text) for _ in range(len(ch.encode("utf-8", "surrogatepass")))]
        start, end, core, b = [], [], [], 0
        for n in blen:
            s, e = char_of_byte[b], char_of_byte[b + n - 1] + 1
            c = s
            while c < e - 1 and text[c].isspace():
                c += 1
            start.append(s); end.append(e); core.append(c)
            b += n
        return ids, start, end, core

    def window_plan(self, n):
        """Window starts and, for each token, the window in which it sits farthest from an edge."""
        W, S = self.config.window, self.config.stride
        if n <= W:
            return [0], torch.zeros(n, dtype=torch.long)
        starts = torch.tensor(sorted(set(list(range(0, n - W, S)) + [n - W])))
        p, st = torch.arange(n)[:, None], starts[None, :]
        inside = (p >= st) & (p < st + W)
        margin = torch.where(inside, torch.minimum(p - st, st + W - 1 - p), torch.full_like(p - st, -1))
        margin = margin + inside * (st == 0) * (p < W // 2) * W                 # document start: first window wins
        margin = margin + inside * (st + W == n) * (p >= n - W // 2) * W        # document end: last window wins
        return starts.tolist(), margin.argmax(1)

    def _bio(self):
        tags = [self.config.id2label[i] for i in range(self.config.num_labels)]
        C, neg = len(tags), -1e4
        trans, start = torch.zeros(C, C), torch.zeros(C)
        for j, t in enumerate(tags):
            if t.startswith("I-"):
                start[j] = neg
                for i, ti in enumerate(tags):
                    if ti not in ("B-" + t[2:], t):
                        trans[i, j] = neg
        return tags, trans, start

    @staticmethod
    def viterbi(scores, trans, start):
        n, C = scores.shape
        back = torch.zeros(n, C, dtype=torch.long)
        v = start + scores[0]
        for k in range(1, n):
            m = v[:, None] + trans
            back[k] = m.argmax(0)
            v = m.max(0).values + scores[k]
        path = [int(v.argmax())]
        for k in range(n - 1, 0, -1):
            path.append(int(back[k, path[-1]]))
        return path[::-1]

    @torch.no_grad()
    def document_logits(self, ids, batch_size=8):
        n = len(ids)
        starts, owner = self.window_plan(n)
        L = min(self.config.window, n)
        x = torch.tensor([ids[s:s + L] for s in starts], dtype=torch.long)
        out = []
        for i in range(0, len(x), batch_size):
            out.append(self(x[i:i + batch_size].to(self._device()))["logits"].cpu())
        win = torch.cat(out)                                                    # [K, L, C]
        pos = torch.arange(n) - torch.tensor(starts)[owner]
        return win[owner, pos]                                                  # [n, C]

    @torch.no_grad()
    def predict(self, texts, tokenizer, batch_size=8):
        """texts: str or list of str -> per text a list of {"start", "end", "label", "text"} (end exclusive)."""
        single = isinstance(texts, str)
        texts = [texts] if single else list(texts)
        self.eval()
        tags, trans, start = self._bio()
        results = []
        for text in texts:
            ids, t_start, t_end, t_core = self.token_spans(text, tokenizer)
            if not ids:
                results.append([]); continue
            em = self.document_logits(ids, batch_size)
            path = self.viterbi(em.log_softmax(-1), trans, start)
            spans, cur = [], None                                               # cur = [first token, last token, label]
            for k, t in enumerate(path):
                if t == 0:
                    if cur: spans.append(cur); cur = None
                    continue
                lab, is_b = tags[t][2:], tags[t][0] == "B"
                if cur and not is_b and cur[2] == lab:
                    cur[1] = k
                else:
                    if cur: spans.append(cur)
                    cur = [k, k, lab]
            if cur: spans.append(cur)
            out = []
            for a, b, lab in spans:
                s, e = t_core[a], t_end[b]
                while s < e and text[s].isspace(): s += 1
                while e > s and text[e - 1].isspace(): e -= 1
                if e > s:
                    out.append({"start": s, "end": e, "label": lab, "text": text[s:e]})
            results.append(out)
        return results[0] if single else results


# ============================================================================ Phase 3: rhetorical roles
class LegalLMForSentenceClassification(LegalLMPreTrainedModel):
    """Rhetorical-role labeller (Phase 3): one label per sentence of a judgment.

    Each sentence is read with up to `ctx_tokens` tokens of the previous and next sentence:
    `<s> prev </s> sentence </s> next </s>`. The sentence's own tokens are mean-pooled, a learned
    embedding of its relative position in the document (10 buckets) is added, and a linear head
    gives the label.
    """

    def __init__(self, config):
        super().__init__(config)
        d = config.d_model
        self.backbone = Backbone(config)
        self.pos_emb = nn.Embedding(config.n_pos, d) if config.use_position else None
        self.head = nn.Linear(d, config.num_labels)
        self.post_init()

    def forward(self, input_ids, attention_mask, cur_mask, pos=None, labels=None):
        h = self.backbone(input_ids, attention_mask)
        m = cur_mask.unsqueeze(-1).to(h.dtype)
        sent = (h * m).sum(1) / m.sum(1).clamp(min=1)
        if self.pos_emb is not None:
            sent = sent + self.pos_emb(pos)
        logits = self.head(sent).float()
        out = {"logits": logits}
        if labels is not None:
            out["loss"] = F.cross_entropy(logits, labels)
        return out

    def sentence_inputs(self, sent_ids):
        """token ids of every sentence of one document -> one model input per sentence."""
        c, n, items = self.config, len(sent_ids), []
        for i, ids in enumerate(sent_ids):
            cur = ids[:c.max_cur_tokens] or [c.unk_token_id]
            if c.context == "window":
                prev = sent_ids[i - 1][-c.ctx_tokens:] if i > 0 else []
                nxt = sent_ids[i + 1][:c.ctx_tokens] if i < n - 1 else []
                left = [c.bos_token_id] + prev + [c.eos_token_id]
                x = left + cur + [c.eos_token_id] + nxt + [c.eos_token_id]
            else:
                left = [c.bos_token_id]
                x = left + cur + [c.eos_token_id]
            items.append((x, len(left), len(left) + len(cur), min(c.n_pos - 1, i * c.n_pos // n)))
        return items

    @torch.no_grad()
    def predict(self, documents, tokenizer, batch_size=32, return_probs=False):
        """documents: a list of sentences, or a list of such lists -> labels per sentence."""
        single = isinstance(documents[0], str)
        documents = [documents] if single else documents
        self.eval()
        results = []
        for sents in documents:
            items = self.sentence_inputs([_ids(tokenizer, s) for s in sents])
            probs = []
            for i in range(0, len(items), batch_size):
                batch = items[i:i + batch_size]
                ids, mask = self._pad([b[0] for b in batch], self.config.pad_token_id)
                cur = torch.zeros_like(mask)
                for j, b in enumerate(batch):
                    cur[j, b[1]:b[2]] = 1
                pos = torch.tensor([b[3] for b in batch])
                dev = self._device()
                logits = self(ids.to(dev), mask.to(dev), cur.to(dev), pos.to(dev))["logits"]
                probs.append(logits.softmax(-1).cpu())
            p = torch.cat(probs) if probs else torch.zeros(0, self.config.num_labels)
            labels = [self.config.id2label[int(k)] for k in p.argmax(-1)]
            results.append((labels, p) if return_probs else labels)
        return results[0] if single else results


# ============================================================================ Phase 7: prior case retrieval
class LegalLMForCaseRetrieval(LegalLMPreTrainedModel):
    """Prior-case retrieval encoder (Phase 7, PCR).

    A case (very long cases are first cut to `max_chars` characters of evenly spaced sentence blocks) is
    split into `chunk_len`-token chunks; up to `max_chunks` evenly spread chunks are encoded, mean-pooled
    and projected to `proj_dim`. Output: one unit vector per chunk and one per case (mean of its chunks).
    Score candidates with `similarity(..., kind="maxsim")` (each query chunk takes its best candidate
    chunk, averaged) or `kind="doc"` (cosine of case vectors). The submitted system also mixed in BM25:
    `fuse(dense, bm25, alpha=config.fusion_alpha)`.
    """

    def __init__(self, config):
        super().__init__(config)
        self.backbone = Backbone(config)
        self.proj = nn.Linear(config.d_model, config.proj_dim, bias=False)
        self.post_init()

    def forward(self, input_ids, tok_mask, chunk_mask):
        """input_ids/tok_mask [B, K, T], chunk_mask [B, K] -> case vectors [B, P], chunk vectors [B, K, P]."""
        B, K, T = input_ids.shape
        flat_ids, flat_mask = input_ids[chunk_mask], tok_mask[chunk_mask]
        h = self.backbone(flat_ids, flat_mask)
        m = flat_mask.unsqueeze(-1).to(h.dtype)
        vec = F.normalize(self.proj((h * m).sum(1) / m.sum(1).clamp(min=1)).float(), dim=-1)
        chunks = vec.new_zeros(B, K, vec.shape[-1])
        chunks[chunk_mask] = vec
        cm = chunk_mask.unsqueeze(-1).float()
        doc = F.normalize((chunks * cm).sum(1) / cm.sum(1).clamp(min=1), dim=-1)
        return doc, chunks

    # ------------------------------------------------------------------ case -> chunks (as in training)
    def shorten(self, sents, parts=8):
        max_chars = self.config.max_chars
        text = "\n".join(sents)
        if len(text) <= max_chars:
            return text
        budget = max_chars // parts
        if len(sents) < 2 * parts:
            step = (len(text) - budget) / (parts - 1)
            return "\n".join(text[int(i * step): int(i * step) + budget] for i in range(parts))
        bounds = np.linspace(0, len(sents), parts + 1).astype(int)
        blocks = []
        for a, b in zip(bounds[:-1], bounds[1:]):
            block, used = [], 0
            for s in sents[a:b]:
                if block and used + len(s) > budget:
                    break
                block.append(s[:budget]); used += len(s) + 1
            blocks.append("\n".join(block))
        return "\n".join(blocks)

    def chunks_of_ids(self, ids):
        L, k = self.config.chunk_len, self.config.max_chunks
        if len(ids) == 0:
            ids = [self.config.unk_token_id]
        starts = [0] if len(ids) <= L else list(range(0, len(ids) - L, L)) + [len(ids) - L]
        if len(starts) > k:
            idx = np.linspace(0, len(starts) - 1, k).round().astype(int)        # evenly spaced, first and last kept
            starts = [starts[i] for i in sorted(set(idx.tolist()))]
        return [list(ids[s:s + L]) for s in starts]

    def case_chunks(self, case, tokenizer):
        """case: str (sentences separated by newlines) or a list of sentences."""
        if isinstance(case, str):
            case = [s for s in case.split("\n") if s.strip()]
        else:
            case = [str(s) for s in case if str(s).strip()]
        return self.chunks_of_ids(_ids(tokenizer, self.shorten(case)))

    @torch.no_grad()
    def encode_chunks(self, chunk_lists, batch_size=16):
        """chunk token ids per case -> {"doc": [N, P], "chunks": [N, K, P], "chunk_mask": [N, K]} on CPU."""
        self.eval()
        K, P, N = self.config.max_chunks, self.config.proj_dim, len(chunk_lists)
        doc, chunks, cmask = torch.zeros(N, P), torch.zeros(N, K, P), torch.zeros(N, K, dtype=torch.bool)
        dev = self._device()
        for a in range(0, N, batch_size):
            part = chunk_lists[a:a + batch_size]
            k = max(len(c) for c in part)
            T = max(len(x) for c in part for x in c)
            ids = torch.full((len(part), k, T), self.config.pad_token_id, dtype=torch.long)
            tm = torch.zeros(len(part), k, T, dtype=torch.bool)
            cm = torch.zeros(len(part), k, dtype=torch.bool)
            for n, c in enumerate(part):
                for j, x in enumerate(c):
                    ids[n, j, :len(x)] = torch.tensor(x); tm[n, j, :len(x)] = True; cm[n, j] = True
            d, ch = self(ids.to(dev), tm.to(dev), cm.to(dev))
            doc[a:a + len(part)] = d.cpu()
            chunks[a:a + len(part), :k] = ch.cpu()
            cmask[a:a + len(part), :k] = cm
        return {"doc": doc, "chunks": chunks, "chunk_mask": cmask}

    def encode(self, cases, tokenizer, batch_size=16):
        """cases: list of str / list of sentence lists -> case vectors, chunk vectors and chunk mask."""
        return self.encode_chunks([self.case_chunks(c, tokenizer) for c in cases], batch_size)

    @staticmethod
    @torch.no_grad()
    def similarity(q, c, kind="maxsim", block=8):
        """q, c = outputs of encode() -> scores [n_queries, n_candidates]."""
        if kind == "doc":
            return q["doc"] @ c["doc"].T
        out = torch.zeros(len(q["doc"]), len(c["doc"]))
        for a in range(0, len(q["doc"]), block):
            s = torch.einsum("qkp,nlp->qnkl", q["chunks"][a:a + block], c["chunks"])
            s = s.masked_fill(~c["chunk_mask"][None, :, None, :], -1e4).amax(-1)       # best candidate chunk
            w = q["chunk_mask"][a:a + block, None, :].float()
            out[a:a + block] = (s * w).sum(-1) / w.sum(-1).clamp(min=1)
        return out

    @staticmethod
    def fuse(dense, bm25, alpha):
        """alpha * z(dense) + (1 - alpha) * z(bm25); z = per-query standardisation (-inf entries stay -inf)."""
        def z(S):
            S = torch.as_tensor(S, dtype=torch.float32)
            fin = torch.isfinite(S)
            Sm = torch.where(fin, S, torch.nan)
            mu = Sm.nanmean(1, keepdim=True)
            sd = ((Sm - mu) ** 2).nanmean(1, keepdim=True).sqrt() + 1e-6
            return torch.where(fin, (S - mu) / sd, torch.tensor(float("-inf")))
        zd, zb = z(dense), z(bm25)
        ok = torch.isfinite(zd) & torch.isfinite(zb)
        mix = alpha * torch.where(ok, zd, 0.0) + (1 - alpha) * torch.where(ok, zb, 0.0)
        return torch.where(ok, mix, torch.tensor(float("-inf")))


# ============================================================================ Phase 5: statute identification
def _spread_chunks(ids, length, k, unk_id):
    """Cut token ids into `length`-token chunks (the last one ends at the end); keep at most k, evenly spread."""
    if len(ids) == 0:
        ids = [unk_id]
    starts = [0] if len(ids) <= length else list(range(0, len(ids) - length, length)) + [len(ids) - length]
    if len(starts) > k:
        idx = np.linspace(0, len(starts) - 1, k).round().astype(int)
        starts = [starts[i] for i in sorted(set(idx.tolist()))]
    return [list(ids[s:s + length]) for s in starts]


class LegalLMForStatuteIdentification(LegalLMPreTrainedModel):
    """Statute identifier (Phase 5, LSI): which statutes (of `num_labels` known IDs) apply to a case.

    The case (texts over `max_chars` keep their first 2/3 and last 1/3) is cut into `chunk_len`-token
    chunks, of which up to `max_chunks` evenly spread ones are read. Each chunk is mean-pooled; the chunks
    are combined by mean and max, and a linear head gives one independent probability per statute. A
    statute is predicted when its probability reaches its threshold (`thresholds`, tuned on dev).
    """

    def __init__(self, config):
        super().__init__(config)
        self.backbone = Backbone(config)
        self.head = nn.Linear(2 * config.d_model, config.num_labels)
        self.post_init()

    def forward(self, input_ids, tok_mask, chunk_mask, labels=None):
        B, K, T = input_ids.shape
        flat_ids, flat_mask = input_ids[chunk_mask], tok_mask[chunk_mask]
        h = self.backbone(flat_ids, flat_mask)
        m = flat_mask.unsqueeze(-1).to(h.dtype)
        vecs = h.new_zeros(B, K, h.shape[-1])
        vecs[chunk_mask] = (h * m).sum(1) / m.sum(1).clamp(min=1)
        cm = chunk_mask.unsqueeze(-1)
        mean = (vecs * cm).sum(1) / cm.sum(1).clamp(min=1)
        mx = vecs.masked_fill(~cm, -1e4).max(1).values
        logits = self.head(torch.cat([mean, mx], dim=-1)).float()
        out = {"logits": logits}
        if labels is not None:
            out["loss"] = F.binary_cross_entropy_with_logits(logits, labels.float())
        return out

    def shorten(self, text):
        c = self.config.max_chars
        if len(text) <= c:
            return text
        head = 2 * c // 3
        return text[:head] + "\n...\n" + text[-(c - head):]

    def case_chunks(self, text, tokenizer):
        return _spread_chunks(_ids(tokenizer, self.shorten(text)), self.config.chunk_len, self.config.max_chunks,
                              self.config.unk_token_id)

    @torch.no_grad()
    def predict_proba(self, chunk_lists, batch_size=8):
        """chunk token ids per case -> probabilities [N, num_labels]."""
        self.eval()
        out, dev = [], self._device()
        for a in range(0, len(chunk_lists), batch_size):
            part = chunk_lists[a:a + batch_size]
            k, T = max(len(c) for c in part), max(len(x) for c in part for x in c)
            ids = torch.full((len(part), k, T), self.config.pad_token_id, dtype=torch.long)
            tm = torch.zeros(len(part), k, T, dtype=torch.bool)
            cm = torch.zeros(len(part), k, dtype=torch.bool)
            for n, c in enumerate(part):
                for j, x in enumerate(c):
                    ids[n, j, :len(x)] = torch.tensor(x); tm[n, j, :len(x)] = True; cm[n, j] = True
            out.append(torch.sigmoid(self(ids.to(dev), tm.to(dev), cm.to(dev))["logits"]).cpu())
        return torch.cat(out)

    def predict(self, texts, tokenizer, batch_size=8, return_probs=False):
        """texts: str or list of str -> per case the sorted list of statute IDs (and, optionally, all probabilities)."""
        single = isinstance(texts, str)
        texts = [texts] if single else list(texts)
        probs = self.predict_proba([self.case_chunks(t, tokenizer) for t in texts], batch_size)
        th = torch.tensor([self.config.thresholds[self.config.id2label[i]] for i in range(self.config.num_labels)])
        pred = probs >= th[None]
        if self.config.top1:                                                  # every case cites at least one statute
            empty = ~pred.any(1)
            pred[empty, probs[empty].argmax(1)] = True
        res = []
        for row, p in zip(pred, probs):
            ids = sorted(int(self.config.id2label[j]) for j in row.nonzero().flatten().tolist())
            res.append({"statutes": ids, "probs": {int(self.config.id2label[j]): float(v) for j, v in enumerate(p)}}
                       if return_probs else ids)
        return res[0] if single else res


# ============================================================================ Phase 6: summarisation
import re as _re

_ABBR = _re.compile(r"(?:^|[\s(\[])(?:vs?|nos?|secs?|ss?|arts?|cls?|paras?|dr|mr|mrs|ms|shri|smt|sri|hon|ltd|pvt|co|inc|corp|"
                    r"dept|govt|ors|anr|etc|viz|i\.e|e\.g|crl|cri|civ|pp?|[a-z])\.$", _re.IGNORECASE)
_END = _re.compile(r"[.?!][\"'”’)\]]*\s+(?=[\"'“‘(\[]?[A-Z0-9])|\n\s*\n")
_ENUM = _re.compile(r"\(?\d+[.)]")
_CUE_WORDS = _re.compile(r"\b(held|hold|holding|dismiss\w*|allow\w*|appeal\w*|convict\w*|acquit\w*|sentence\w*|section|"
                         r"article|facts?|issue\w*|question|contend\w*|argu\w*|conclu\w*|set aside|upheld|quash\w*|order\w*|"
                         r"decree)\b", _re.IGNORECASE)


def split_sentences(text, min_chars=20):
    """Legal-text sentence splitter; joining the sentences gives the text back."""
    out, last = [], 0
    for m in _END.finditer(text):
        dot = text[max(last, m.start() - 12):m.start() + 1]
        if _ABBR.search(dot) or _ENUM.fullmatch(text[last:m.start() + 1].strip()):
            continue
        if m.end() - last >= min_chars:
            out.append(text[last:m.end()])
            last = m.end()
    if last < len(text):
        if out and len(text) - last < min_chars:
            out[-1] += text[last:]
        else:
            out.append(text[last:])
    return out


class LegalLMForSummarization(LegalLMPreTrainedModel):
    """Abstractive judgment summariser (Phase 6): the Phase 1 MLA decoder with Houlsby adapters, map-reduce.

    Map: the judgment is split into sentence-aligned chunks of up to `map_chunk_tokens` tokens (1 sentence
    overlap). Long judgments keep at most `map_max_chunks` chunks: the first, the last and those holding the
    most important sentences (TF-IDF centrality + position + legal cue words, with MMR; `tfidf.json`). Each
    chunk is summarised on its own from the prompt `<s> chunk \\n\\nSUMMARY:\\n`, with a length budget that
    grows with the chunk's share of the document. Reduce: the chunk summaries are joined in document
    order; unfinished last sentences and near-duplicate sentences are removed.
    """

    def __init__(self, config):
        super().__init__(config)
        self.backbone = Backbone(config)
        self._tfidf = None
        self.post_init()

    def forward(self, input_ids, labels=None):
        T = input_ids.shape[1]
        cos, sin = self.backbone.rope(T, input_ids.device)
        x = self.backbone.tok_emb(input_ids)
        for blk in self.backbone.blocks:
            x, _ = blk(x, cos, sin, causal=True)
        logits = (self.backbone.norm(x) @ self.backbone.tok_emb.weight.T).float()     # tied output layer
        out = {"logits": logits}
        if labels is not None:
            out["loss"] = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), labels[:, 1:].reshape(-1),
                                          ignore_index=-100)
        return out

    # ------------------------------------------------------------------ incremental decoding with a KV cache
    def _run(self, ids, caches, past):
        cos, sin = self.backbone.rope(ids.shape[1], ids.device, past)
        x, new = self.backbone.tok_emb(ids), []
        for blk, c in zip(self.backbone.blocks, caches):
            x, c = blk(x, cos, sin, cache=c, causal=c is None)
            new.append(c)
        return (self.backbone.norm(x[:, -1:]) @ self.backbone.tok_emb.weight.T)[:, 0].float(), new

    @torch.no_grad()
    def beam_generate(self, prompt, min_new, max_new, beam=3, no_repeat=3, length_penalty=1.0):
        """prompt: token ids -> generated ids (EOS removed). Beam search with n-gram blocking, as in training."""
        c = self.config
        dev = self._device()
        logits, caches = self._run(torch.tensor([prompt], device=dev), [None] * len(self.backbone.blocks), 0)
        past = len(prompt)
        n = beam
        logits = logits.repeat_interleave(beam, 0)
        caches = [tuple(t.repeat_interleave(beam, 0) for t in kv) for kv in caches]
        seq = torch.full((n, max_new), c.pad_token_id, dtype=torch.long, device=dev)
        lens = torch.zeros(n, dtype=torch.long, device=dev)
        done = torch.zeros(n, dtype=torch.bool, device=dev)
        scores = torch.zeros(n, device=dev)
        scores[1:] = -1e9                                                    # all beams start identical
        blocked = [c.pad_token_id, c.unk_token_id, c.bos_token_id]
        for step in range(max_new):
            lp = F.log_softmax(logits.float(), dim=-1)
            lp[:, blocked] = -1e9
            if step < min_new:
                lp[:, c.eos_token_id] = -1e9
            if no_repeat >= 2 and step >= no_repeat:
                w = seq[:, :step].unfold(1, no_repeat - 1, 1)
                r, col = (w[:, :-1] == w[:, -1:]).all(-1).nonzero(as_tuple=True)
                lp[r, seq[r, col + no_repeat - 1]] = -1e9
            lp[done] = -1e9
            lp[done, c.pad_token_id] = 0.0
            V = lp.shape[-1]
            top_v, top_i = (scores[:, None] + lp).view(1, -1).topk(beam, dim=1)
            idx, token = (top_i // V).view(-1), (top_i % V).view(-1)
            seq, lens, done = seq[idx], lens[idx], done[idx]
            seq[:, step] = token
            lens = lens + (~done).long()
            done = done | (token == c.eos_token_id)
            scores = top_v.view(-1)
            if done.all() or step == max_new - 1:
                break
            caches = [tuple(t.index_select(0, idx) for t in kv) for kv in caches]
            logits, caches = self._run(token[:, None], caches, past)
            past += 1
        best = int((scores / lens.clamp(min=1).float() ** length_penalty).argmax())
        return [t for t in seq[best, :lens[best]].tolist() if t != c.eos_token_id]

    # ------------------------------------------------------------------ document preparation (as in training)
    def _vectorizer(self):
        if self._tfidf is None:
            import json, os
            from sklearn.feature_extraction.text import TfidfVectorizer
            path = os.path.join(self.config._name_or_path, "tfidf.json")
            if not os.path.exists(path):
                from huggingface_hub import hf_hub_download
                path = hf_hub_download(self.config._name_or_path, "tfidf.json")
            with open(path, encoding="utf-8") as f:
                t = json.load(f)
            vec = TfidfVectorizer(**t["params"])
            vec.vocabulary_ = t["vocabulary"]
            vec.idf_ = np.array(t["idf"], dtype=np.float64)
            self._tfidf = vec
        return self._tfidf

    def rank_sentences(self, sents, max_rank=600):
        """sentence indices, most important first."""
        n = len(sents)
        if n == 0:
            return np.zeros(0, dtype=np.int32)
        X = self._vectorizer().transform(sents)
        centroid = np.asarray(X.mean(axis=0)).ravel()
        centroid = centroid / max(np.linalg.norm(centroid), 1e-9)
        score = np.asarray(X @ centroid).ravel()
        i = np.arange(n)
        score = score + 0.25 * np.exp(-i / 8) + 0.35 * np.exp(-(n - 1 - i) / 8)
        score = score + 0.05 * np.array([min(len(_CUE_WORDS.findall(s)), 2) for s in sents])
        score = score - 0.5 * np.array([len(s.split()) < 5 for s in sents])
        top = np.argsort(-score)[:max_rank]
        sim = (X[top] @ X[top].T).toarray()
        near, alive, picked = np.zeros(len(top)), np.ones(len(top), dtype=bool), []
        for _ in range(len(top)):
            val = score[top] - 0.5 * near
            val[~alive] = -np.inf
            j = int(val.argmax())
            picked.append(top[j]); alive[j] = False
            near = np.maximum(near, sim[j])
        rest = np.setdiff1d(i, top)
        return np.concatenate([np.array(picked, dtype=np.int32), rest[np.argsort(-score[rest])].astype(np.int32)])

    def doc_record(self, text, tokenizer, max_sent_tok=200):
        """sentences -> token ids, sentence offsets and importance order."""
        pieces = []
        for s in split_sentences(text):
            ids = _ids(tokenizer, s)
            if len(ids) <= max_sent_tok:
                pieces.append((s, ids))
            else:
                for k in range(0, len(ids), max_sent_tok):
                    run = ids[k:k + max_sent_tok]
                    pieces.append((tokenizer.decode(run), run))
        off = np.concatenate([[0], np.cumsum([len(p[1]) for p in pieces])]).astype(np.int32) if pieces \
            else np.zeros(1, dtype=np.int32)
        ids = np.array([t for p in pieces for t in p[1]], dtype=np.int64)
        return dict(ids=ids, off=off, order=self.rank_sentences([p[0] for p in pieces]))

    def map_chunks(self, r):
        """sentence-aligned chunks [(first sentence, one past last)], at most map_max_chunks of them."""
        c, off = self.config, r["off"]
        n, spans, i = len(off) - 1, [], 0
        while i < n:
            j = i + 1
            while j < n and off[j + 1] - off[i] <= c.map_chunk_tokens:
                j += 1
            spans.append((i, j))
            if j >= n:
                break
            i = max(i + 1, j - c.overlap_sents)
        if len(spans) <= c.map_max_chunks:
            return spans
        rank = np.zeros(n)
        rank[r["order"]] = np.arange(n)
        value = [-np.sort(rank[a:b])[:3].mean() for a, b in spans]
        keep = {0, len(spans) - 1}
        for j in np.argsort(value)[::-1]:
            if len(keep) >= c.map_max_chunks:
                break
            keep.add(int(j))
        return [spans[j] for j in sorted(keep)]

    @staticmethod
    def clean_summary(text):
        text = _re.sub(r"\s+", " ", text).strip()
        sents = [s.strip() for s in split_sentences(text)]
        if len(sents) > 1 and not _re.search(r"[.?!][\"'”’)\]]*$", sents[-1]):
            sents = sents[:-1]
        kept, seen = [], []
        for s in sents:
            w = set(_re.findall(r"\w+", s.lower()))
            if len(w) >= 4 and any(len(w & o) / len(w | o) >= 0.8 for o in seen):
                continue
            kept.append(s); seen.append(w)
        return " ".join(kept)

    def summarize_record(self, r, tokenizer, beam=None, len_scale=None):
        c = self.config
        beam = c.beam if beam is None else beam
        len_scale = c.len_scale if len_scale is None else len_scale
        n_doc = len(r["ids"])
        if n_doc == 0:
            return "No text was provided for this document."
        tgt = float(np.clip(c.r_med * n_doc, max(c.tgt_q10, 8), max(c.tgt_q90, 16)))
        parts = []
        for a, b in self.map_chunks(r):
            src = r["ids"][r["off"][a]:r["off"][b]][:c.map_chunk_tokens].tolist()
            hi = int(np.clip(1.5 * len_scale * tgt * len(src) / n_doc, 16, c.map_cap))
            out = self.beam_generate([c.bos_token_id] + src + list(c.cue_ids), 0, hi, beam, c.no_repeat, c.beam_length_penalty)
            parts.append(tokenizer.decode(out))
        s = self.clean_summary(" ".join(parts))
        if s:
            return s
        pick = sorted(r["order"][:3].tolist())                                 # fallback: best-ranked sentences
        return _re.sub(r"\s+", " ", " ".join(tokenizer.decode(r["ids"][r["off"][i]:r["off"][i + 1]].tolist())
                                             for i in pick)).strip()

    def summarize(self, texts, tokenizer, **kw):
        """texts: str or list of str (full judgments) -> summary text(s)."""
        single = isinstance(texts, str)
        texts = [texts] if single else list(texts)
        self.eval()
        out = [self.summarize_record(self.doc_record(t, tokenizer), tokenizer, **kw) for t in texts]
        return out[0] if single else out
