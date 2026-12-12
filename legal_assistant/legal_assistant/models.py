"""Load the six released task models once and keep them in memory.

Models come from the private Hugging Face repos (the local login is used; after the first download they
load from the Hugging Face cache, offline). Set LEGAL_LM_LOCAL=<folder with the repo folders> to load
from local copies instead, e.g. ...\\CS781_Capstone\\hf_release\\tasks.
"""
import os
import sys
import threading
import time
import warnings

import torch
from transformers import AutoModel, AutoTokenizer
from transformers.utils import logging as hf_logging

hf_logging.set_verbosity_error()
warnings.filterwarnings("ignore", message=".*symlinks.*")

HUB_USER = "akashiitkanpur"
REPOS = {
    "ner": "indian-legal-lm-58m-ner",
    "roles": "indian-legal-lm-58m-rhetorical-roles",
    "outcome": "indian-legal-lm-58m-judgment-prediction",
    "statutes": "indian-legal-lm-58m-statute-identification",
    "summary": "indian-legal-lm-58m-summarization",
    "retrieval": "indian-legal-lm-58m-prior-case-retrieval",
}


def source(key):
    local = os.environ.get("LEGAL_LM_LOCAL")
    if local:
        return os.path.join(local, REPOS[key])
    return f"{HUB_USER}/{REPOS[key]}"


class ModelHub:
    """Lazily loads each task model (and its tokenizer) the first time it is needed."""

    def __init__(self, threads=None):
        if threads:
            torch.set_num_threads(threads)
        self._models, self._lock = {}, threading.Lock()

    def get(self, key):
        with self._lock:
            if key not in self._models:
                t = time.time()
                src = source(key)
                tok = AutoTokenizer.from_pretrained(src)
                model = AutoModel.from_pretrained(src, trust_remote_code=True).eval()
                self._models[key] = (model, tok)
                print(f"[models] loaded {key} in {time.time() - t:.1f}s", flush=True)
            return self._models[key]

    def load_all(self):
        for k in REPOS:
            self.get(k)

    def module(self, key="summary"):
        """The shared modeling_legal_lm module (for split_sentences)."""
        return sys.modules[type(self.get(key)[0]).__module__]
