"""Package a Phase 2-7 best checkpoint as a self-contained Hugging Face repo folder (trust_remote_code).

Usage:
    python convert_task_model.py <phase> <out_dir>
    e.g. python convert_task_model.py p4 ../tasks/indian-legal-lm-58m-judgment-prediction

Paths are relative to the CS781_Capstone folder layout (experiments/, hf_release/).
"""

import json
import os
import shutil
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))                      # CS781_Capstone
COMMON = os.path.join(ROOT, "hf_release", "tasks", "common")
BASE_HF = os.path.join(ROOT, "hf_release", "indian-legal-lm-58m")          # tokenizer files
PHASE1 = os.path.join(ROOT, "experiments", "cs781_phase1")
sys.path.insert(0, COMMON)
import modeling_legal_lm as M  # noqa: E402

BACKBONES = {"mha": "decoder_mha_v1/model/model.pt", "mla": "decoder_mla_v1/model/model.pt"}

# ---------------------------------------------------------------- Phase 5 / 6 helpers
def read_json(path):
    """json.load in 16 MB pieces: one huge read() of a file on Google Drive fails with Errno 22."""
    parts = []
    with open(path, "rb") as f:
        while True:
            b = f.read(1 << 24)
            if not b:
                break
            parts.append(b)
    return json.loads(b"".join(parts).decode("utf-8"))


P5_DIR = os.path.join(ROOT, "experiments/cs781_phase5")
P6_DIR = os.path.join(ROOT, "experiments/cs781_phase6")


def p5_extra(run):
    """Statute IDs (sorted, as the label columns in training) and the per-statute thresholds tuned on dev."""
    labels = set()
    for split in ("train", "dev"):
        data = read_json(os.path.join(P5_DIR, f"data/Phase_5_LSI/Train/{split}.json"))
        recs = data if isinstance(data, list) else list(data.values())
        key = next(k for k in ("labels", "label", "statutes", "statute_ids") if k in recs[0])
        labels |= {int(x) for r in recs for x in r[key]}
    labels = sorted(labels)
    thr = json.load(open(os.path.join(run, "thresholds.json")))
    tc = json.load(open(os.path.join(run, "config.json")))
    return dict(num_labels=len(labels), id2label={i: str(l) for i, l in enumerate(labels)},
                label2id={str(l): i for i, l in enumerate(labels)}, thresholds=thr["per_label"], top1=thr["top1"],
                threshold_strategy=thr["strategy"], **{k: tc[k] for k in ("max_chars", "chunk_len", "max_chunks")})


def p6_train_docs():
    raw = read_json(os.path.join(P6_DIR, "data/Phase_6_Summ/Train/train.json"))
    if isinstance(raw, dict):
        raw = [dict(v, id=k) if isinstance(v, dict) else dict(id=k, document=v) for k, v in raw.items()]
    as_text = lambda x: " ".join(map(str, x)) if isinstance(x, list) else ("" if x is None else str(x))
    docs = {}
    for r in raw:
        doc = next(r[k] for k in ("document", "text", "judgment", "doc") if k in r)
        summ = next((as_text(r[k]) for k in ("summary", "reference", "abstract") if k in r), None)
        if as_text(doc).strip() and summ and summ.strip():
            docs[str(r["id"])] = as_text(doc)
    return docs


TFIDF_PARAMS = dict(lowercase=True, stop_words="english", sublinear_tf=True, max_features=200_000, min_df=2, max_df=0.9,
                    token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z]+\b")


def p6_extra(run):
    import pickle
    import numpy as np
    tc = json.load(open(os.path.join(run, "config.json")))
    dec = json.load(open(os.path.join(run, "decode.json")))
    train_ids = json.load(open(os.path.join(P6_DIR, "cache/split.json")))["train"]
    with open(os.path.join(P6_DIR, "cache/docs_c39e1ef402.pkl"), "rb") as f:
        docs, sums = pickle.load(f)
    doc_tok = np.array([len(docs[d]["ids"]) for d in train_ids])
    sum_tok = np.array([len(sums[d]) for d in train_ids])
    from transformers import AutoTokenizer
    cue = AutoTokenizer.from_pretrained(BASE_HF)("\n\nSUMMARY:\n", add_special_tokens=False)["input_ids"]
    return dict(adapter_bottleneck=tc["adapter_bottleneck"], bidirectional=False,
                map_chunk_tokens=tc["map_chunk_tokens"], map_max_chunks=tc["map_max_chunks"],
                overlap_sents=tc["overlap_sents"], map_cap=tc["map_cap"], cue_ids=cue,
                r_med=float(np.median(sum_tok / np.maximum(doc_tok, 1))),
                tgt_q10=int(np.percentile(sum_tok, 10)), tgt_q90=int(np.percentile(sum_tok, 90)),
                beam=dec["beam"], no_repeat=dec["no_repeat"], len_scale=dec["len_scale"],
                beam_length_penalty=dec["length_penalty"])


def p6_files(run, out_dir):
    """tfidf.json: the sentence-ranking TF-IDF, refitted on the training split exactly as in the notebook."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    docs = p6_train_docs()
    train_ids = json.load(open(os.path.join(P6_DIR, "cache/split.json")))["train"]
    vec = TfidfVectorizer(**TFIDF_PARAMS)
    vec.fit(docs[d] for d in train_ids)
    with open(os.path.join(out_dir, "tfidf.json"), "w", encoding="utf-8") as f:
        json.dump(dict(params=TFIDF_PARAMS, vocabulary={k: int(v) for k, v in vec.vocabulary_.items()},
                       idf=[float(x) for x in vec.idf_]), f, ensure_ascii=False)
    print(f"tfidf.json: {len(vec.vocabulary_):,} words")


P2_LABELS = [l.strip() for l in open(os.path.join(ROOT, "experiments/cs781_phase2/data/Phase_2_LNER/Train/labels.txt"),
                                     encoding="utf-8").read().replace(",", "\n").splitlines() if l.strip()]
P2_TAGS = ["O"] + [f"{p}-{lab}" for lab in P2_LABELS for p in ("B", "I")]
P3_LABELS = sorted(json.load(open(os.path.join(ROOT, "experiments/cs781_phase3/data/Phase_3_RR/Train/label_vocab.json"))).items(),
                   key=lambda kv: kv[1])
P3_LABELS = [k for k, _ in P3_LABELS]


def labels_cfg(names):
    return dict(num_labels=len(names), id2label=dict(enumerate(names)), label2id={n: i for i, n in enumerate(names)})


PHASES = {
    "p2": dict(
        run="experiments/cs781_phase2/runs/S4_mha_lorma_v1",
        backbone="mha",
        cls=M.LegalLMForTokenClassification,
        config=dict(**labels_cfg(P2_TAGS), window=512, stride=256, decode="viterbi"),
        extra=lambda run: {},
        tokenizer="split_punct",
    ),
    "p3": dict(
        run="experiments/cs781_phase3/runs/E2_mha_lorma_v1",
        backbone="mha",
        cls=M.LegalLMForSentenceClassification,
        config=dict(**labels_cfg(P3_LABELS), n_pos=10),
        extra=lambda run: {k: json.load(open(os.path.join(run, "config.json")))[k]
                           for k in ("context", "max_cur_tokens", "ctx_tokens", "use_position")},
    ),
    "p7": dict(
        run="experiments/cs781_phase7/runs/R2_mha_lorma_v1",
        backbone="mha",
        cls=M.LegalLMForCaseRetrieval,
        config=dict(),
        extra=lambda run: {**{k: json.load(open(os.path.join(run, "config.json")))[k]
                              for k in ("proj_dim", "chunk_len", "max_chunks", "max_chars", "chunk_select")},
                           "fusion_alpha": json.load(open(os.path.join(run, "dev_report.json")))["chosen"]["alpha"],
                           "score_kind": json.load(open(os.path.join(run, "dev_report.json")))["chosen"]["kind"]},
    ),
    "p5": dict(
        run="experiments/cs781_phase5/runs/E3_mla_partial_v1",
        backbone="mla",
        cls=M.LegalLMForStatuteIdentification,
        config=dict(),
        extra=p5_extra,
    ),
    "p6": dict(
        run="experiments/cs781_phase6/runs/S3_mla_houlsby_map_reduce_fast",
        backbone="mla",
        cls=M.LegalLMForSummarization,
        config=dict(),
        extra=p6_extra,
        rename=lambda k: "backbone." + k[3:] if k.startswith("lm.") else k,
        files=p6_files,
    ),
    "p4": dict(
        run="experiments/cs781_phase4/runs/F1_mha_full_v1",
        backbone="mha",
        cls=M.LegalLMForCaseClassification,
        config=dict(num_labels=2, id2label={0: "rejected", 1: "accepted"}, label2id={"rejected": 0, "accepted": 1},
                    chunk_len=512, n_chunks=4, head_chars=10_000, tail_chars=50_000,
                    keep_head_tokens=2048, keep_tail_tokens=6144),
        extra=lambda run: {"decision_threshold": json.load(open(os.path.join(run, "threshold.json")))["threshold"]},
    ),
}


def backbone_config(kind):
    pkg = torch.load(os.path.join(PHASE1, BACKBONES[kind]), map_location="cpu", weights_only=False)
    c = pkg["config"]
    extra = dict(kv_latent_dim=c["kv_latent_dim"], rope_dim=c["rope_dim"]) if kind == "mla" else {}
    return dict(vocab_size=c["vocab_size"], d_model=c["d_model"], n_layer=c["n_layer"], n_head=c["n_head"],
                ffn_hidden=c["ffn_hidden"], max_len=c["max_len"], attention=kind, **extra), pkg["model"]


def merge_adapters(state, base_state, train_cfg):
    """Fold LoRMA+ (or LoRA) adapters into the frozen Phase 1 weights -> one plain state dict.

    LoRMA+: y = (I + s*B*A) * W0 * x   ->  W = W0 + s * B @ (A @ W0)
    LoRA:   y = W0*x + s*B*A*x         ->  W = W0 + s * B @ A
    """
    s = train_cfg["peft_alpha"] / train_cfg["peft_rank"]
    out = {"backbone." + k: v.float().clone() for k, v in base_state.items() if not k.startswith("lm_head")}
    for k, v in state.items():
        if k.endswith(".A") or k.endswith(".B"):
            continue
        out[k] = v.float()
    n = 0
    for k in state:
        if not k.endswith(".A"):
            continue
        name = k[:-2]
        A, B, W0 = state[name + ".A"].float(), state[name + ".B"].float(), out[name + ".weight"]
        out[name + ".weight"] = W0 + s * (B @ (A @ W0) if train_cfg["method"] == "lorma" else B @ A)
        n += 1
    print(f"merged {n} {train_cfg['method']} adapters (scale {s}) into the Phase 1 weights")
    return out


def split_punct_tokenizer(path):
    """Phase 2 tokenizer: every punctuation mark is its own pre-token (Phase 1 groups runs like '.[')."""
    with open(path, encoding="utf-8") as f:
        tok = json.load(f)
    split = tok["pre_tokenizer"]["pretokenizers"][0]
    old = r"| ?[^\s\x1c-\x1f\p{L}\p{Nd}\p{Nl}\p{No}]+"
    assert old in split["pattern"]["Regex"], split["pattern"]["Regex"]
    split["pattern"]["Regex"] = split["pattern"]["Regex"].replace(old, old[:-1])
    with open(path, "w", encoding="utf-8") as f:
        json.dump(tok, f, ensure_ascii=False, indent=2)


def main(phase, out_dir):
    spec = PHASES[phase]
    run = os.path.join(ROOT, spec["run"])
    bb_cfg, base_state = backbone_config(spec["backbone"])
    cfg = M.LegalLMConfig(**{**bb_cfg, "bidirectional": json.load(open(os.path.join(run, "config.json"))).get("bidirectional", True),
                             **spec["config"], **spec["extra"](run)})
    model = spec["cls"](cfg).eval()

    state = torch.load(os.path.join(run, "checkpoints", "best.pt"), map_location="cpu", weights_only=False)["model"]
    train_cfg = json.load(open(os.path.join(run, "config.json")))
    if "rename" in spec:                                                     # e.g. Phase 6 saved the LM as "lm."
        state = {spec["rename"](k): v for k, v in state.items()}
    if train_cfg["method"] in ("lorma", "lora"):
        state = merge_adapters(state, base_state, train_cfg)
    elif train_cfg["method"] in ("partial", "houlsby"):                      # only the trained part was saved
        state = {**{"backbone." + k: v for k, v in base_state.items() if not k.startswith("lm_head")}, **state}
    missing, unexpected = model.load_state_dict(state, strict=False)
    assert not missing and not unexpected, f"missing {missing}\nunexpected {unexpected}"

    M.LegalLMConfig.register_for_auto_class()
    spec["cls"].register_for_auto_class("AutoModel")
    os.makedirs(out_dir, exist_ok=True)
    model.save_pretrained(out_dir, safe_serialization=True)
    for f in ("tokenizer.json", "tokenizer_config.json"):
        shutil.copy(os.path.join(BASE_HF, f), os.path.join(out_dir, f))
    if spec.get("tokenizer") == "split_punct":
        split_punct_tokenizer(os.path.join(out_dir, "tokenizer.json"))
    shutil.copy(os.path.join(run, "config.json"), os.path.join(out_dir, "training_config.json"))
    if "files" in spec:
        spec["files"](run, out_dir)
    n = sum(p.numel() for p in model.parameters())
    print(f"{phase}: saved {spec['cls'].__name__} ({n:,} parameters) to {out_dir}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
