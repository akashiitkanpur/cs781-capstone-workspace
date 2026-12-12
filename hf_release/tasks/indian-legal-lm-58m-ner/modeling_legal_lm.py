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
