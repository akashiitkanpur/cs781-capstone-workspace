"""Expose your Assignment-1 BPE implementation to Assignment 3.

Reuse your A-1 tokenizer code/class here. The important change is that it must be
RETRAINED on the `train_text` supplied by Assignment 3 rather than reusing a tokenizer
trained on the Assignment-1 dataset.
"""

import heapq
import json
import re
from collections import Counter, defaultdict

try:
    from tqdm.auto import tqdm        # notebook-style bar in Colab, text bar elsewhere
except ImportError:                   # tqdm missing -> training still works, just no bar
    def tqdm(iterable=None, **kwargs):
        class _NoBar:
            def update(self, n=1): pass
            def set_postfix(self, *a, **k): pass
            def close(self): pass
        return _NoBar()

SPECIAL_TOKENS = ["<pad>", "<unk>", "<s>", "</s>"]
PAD_ID, UNK_ID, BOS_ID, EOS_ID = 0, 1, 2, 3
NUM_SPECIAL = len(SPECIAL_TOKENS)
BYTE_OFFSET = NUM_SPECIAL                 # byte value b has token id b + 4
FIRST_MERGE_ID = BYTE_OFFSET + 256        # first merged token id = 260

# Simple rule-based pre-tokenizer (GPT-2 style, stdlib `re`, Unicode-aware):
#   contractions | optional space + letters | optional space + digits |
#   optional space + punctuation | trailing whitespace | other whitespace
PRETOKENIZE_PATTERN = re.compile(
    r"""['’](?:s|t|re|ve|m|ll|d)"""
    r"""| ?[^\W\d_]+"""
    r"""| ?\d+"""
    r"""| ?(?:[^\s\w]|_)+"""
    r"""|\s+(?!\S)"""
    r"""|\s+"""
)


class BPETokenizer:
    def __init__(self):
        # id -> bytes for every non-special token (None for the 4 reserved ids)
        self.id_to_bytes = [None] * NUM_SPECIAL + [bytes([b]) for b in range(256)]
        self.merges = []          # learned merge rules, in order: [(id_a, id_b), ...]
        self.merge_ranks = {}     # (id_a, id_b) -> id of the merged token
        self._cache = {}          # pre-token string -> list of ids

    # ------------------------------------------------------------ vocabulary views
    @property
    def vocab_size(self):
        return len(self.id_to_bytes)

    def get_vocab_size(self):
        return len(self.id_to_bytes)

    @property
    def itos(self):
        """index -> readable token string (reserved tokens first)."""
        return [SPECIAL_TOKENS[i] if i < NUM_SPECIAL else self.id_to_token(i)
                for i in range(self.vocab_size)]

    @property
    def stoi(self):
        return {tok: i for i, tok in enumerate(self.itos)}

    def id_to_token(self, i):
        """Readable string for one token id (handy for Q1.7 / Q1.8)."""
        i = int(i)
        if i < NUM_SPECIAL:
            return SPECIAL_TOKENS[i]
        return self.id_to_bytes[i].decode("utf-8", errors="replace")

    # ------------------------------------------------------------------ training
    def train(self, text, vocab_size, verbose=False, show_progress=True):
        if vocab_size < FIRST_MERGE_ID:
            raise ValueError(f"vocab_size must be >= {FIRST_MERGE_ID} "
                             f"(4 reserved tokens + 256 bytes)")

        self.__init__()                       # reset any previous training

        # 1. Pre-tokenize and build the frequency dictionary D = {word: count}.
        if show_progress:
            print(f"BPE: pre-tokenizing {len(text):,} characters...")
        word_freqs = Counter(PRETOKENIZE_PATTERN.findall(text))
        if show_progress:
            print(f"BPE: {len(word_freqs):,} unique pre-tokens; "
                  f"learning {vocab_size - FIRST_MERGE_ID:,} merges")

        # 2. Split every word into byte tokens (ids shifted past the reserved ids).
        words = [[b + BYTE_OFFSET for b in w.encode("utf-8")] for w in word_freqs]
        freqs = list(word_freqs.values())

        # 3. Count every adjacent pair once, weighted by word frequency.
        pair_counts = defaultdict(int)        # pair -> total count
        pair_to_words = defaultdict(set)      # pair -> indices of words containing it
        for idx, ids in enumerate(words):
            for pair in zip(ids, ids[1:]):
                pair_counts[pair] += freqs[idx]
                pair_to_words[pair].add(idx)

        # Heap entries sort by: highest count first, then lexicographically
        # smallest (bytes_a, bytes_b) -> the deterministic tie-break from the spec.
        def heap_entry(pair, count):
            a, b = pair
            return (-count, self.id_to_bytes[a], self.id_to_bytes[b], pair)

        heap = [heap_entry(p, c) for p, c in pair_counts.items()]
        heapq.heapify(heap)

        # 4. Merge loop, with a progress bar that advances once per merge.
        pbar = tqdm(total=vocab_size - FIRST_MERGE_ID, desc="BPE merges",
                    unit="merge", disable=not show_progress)
        while self.vocab_size < vocab_size:
            best, best_count = None, 0
            while heap:
                neg_c, _, _, pair = heapq.heappop(heap)
                if pair_counts.get(pair, 0) == -neg_c:   # skip stale entries
                    best, best_count = pair, -neg_c
                    break
            if best is None or best_count < 2:
                if show_progress:
                    print(f"\nBPE: stopped early after {len(self.merges):,} merges "
                          f"(no pair occurs more than once)")
                break                                    # no pair occurs more than once

            a, b = best
            new_id = self.vocab_size
            self.id_to_bytes.append(self.id_to_bytes[a] + self.id_to_bytes[b])
            self.merges.append(best)
            self.merge_ranks[best] = new_id

            # Update only the words that contain the merged pair.
            changed = set()
            for idx in pair_to_words.pop(best, ()):
                ids, f = words[idx], freqs[idx]
                for pair in zip(ids, ids[1:]):           # remove old pairs
                    pair_counts[pair] -= f
                    changed.add(pair)
                merged, i = [], 0
                while i < len(ids):                      # replace every (a, b)
                    if i + 1 < len(ids) and ids[i] == a and ids[i + 1] == b:
                        merged.append(new_id)
                        i += 2
                    else:
                        merged.append(ids[i])
                        i += 1
                words[idx] = merged
                for pair in zip(merged, merged[1:]):     # add new pairs
                    pair_counts[pair] += f
                    pair_to_words[pair].add(idx)
                    changed.add(pair)

            pair_counts.pop(best, None)
            for pair in changed:
                c = pair_counts.get(pair, 0)
                if c > 0:
                    heapq.heappush(heap, heap_entry(pair, c))
                else:
                    pair_counts.pop(pair, None)

            pbar.update(1)
            if len(self.merges) % 100 == 0:              # refresh the text sparingly
                pbar.set_postfix(freq=best_count, token=self.id_to_token(new_id))
            if verbose and len(self.merges) % 1000 == 0:
                print(f"  merge {len(self.merges)}: {self.id_to_token(new_id)!r}")

        pbar.close()
        return self

    # ------------------------------------------------------------------ encoding
    def _encode_word(self, word):
        cached = self._cache.get(word)
        if cached is not None:
            return cached
        ids = [b + BYTE_OFFSET for b in word.encode("utf-8")]
        while len(ids) >= 2:
            # Apply the earliest-learned merge rule present in this word.
            pair = min(zip(ids, ids[1:]),
                       key=lambda p: self.merge_ranks.get(p, float("inf")))
            new_id = self.merge_ranks.get(pair)
            if new_id is None:
                break
            merged, i = [], 0
            while i < len(ids):
                if i + 1 < len(ids) and ids[i] == pair[0] and ids[i + 1] == pair[1]:
                    merged.append(new_id)
                    i += 2
                else:
                    merged.append(ids[i])
                    i += 1
            ids = merged
        self._cache[word] = ids
        return ids

    def encode(self, text, add_special_tokens=False):
        """text -> list of ids. Set add_special_tokens=True to wrap in <s> ... </s>."""
        out = [BOS_ID] if add_special_tokens else []
        for word in PRETOKENIZE_PATTERN.findall(text):
            out.extend(self._encode_word(word))
        if add_special_tokens:
            out.append(EOS_ID)
        return out

    def decode(self, ids):
        """ids -> text. Reserved tokens (<pad>, <s>, ...) are skipped."""
        if hasattr(ids, "tolist"):            # accept torch tensors / numpy arrays
            ids = ids.tolist()
        data = b"".join(self.id_to_bytes[int(i)] for i in ids if int(i) >= NUM_SPECIAL)
        return data.decode("utf-8", errors="replace")

    # ------------------------------------------------------------------ save/load
    def save(self, path):
        with open(path, "w", encoding="utf-8") as fh:
            json.dump({"merges": [list(p) for p in self.merges],
                       "itos": self.itos,
                       "vocab_size": self.vocab_size}, fh, ensure_ascii=False)

    @classmethod
    def load(cls, path):
        tok = cls()
        with open(path, encoding="utf-8") as fh:
            for a, b in json.load(fh)["merges"]:          # replay in learned order
                tok.merge_ranks[(a, b)] = tok.vocab_size
                tok.merges.append((a, b))
                tok.id_to_bytes.append(tok.id_to_bytes[a] + tok.id_to_bytes[b])
        return tok


def train_tokenizer(train_text: str, vocab_size: int, show_progress: bool = True):
    """Train your A-1 BPE tokenizer on `train_text` and return the trained tokenizer.

    Required returned interface:
      tokenizer.encode(text) -> sequence of integer ids
      tokenizer.decode(ids) -> string
      tokenizer.vocab_size OR tokenizer.get_vocab_size()

    Replace this stub with your Assignment-1 tokenizer implementation/training call.
    """
    return BPETokenizer().train(train_text, vocab_size, show_progress=show_progress)
