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

BACKBONES = {"mha": "decoder_mha_v1/model/model.pt"}

PHASES = {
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
    return dict(vocab_size=c["vocab_size"], d_model=c["d_model"], n_layer=c["n_layer"], n_head=c["n_head"],
                ffn_hidden=c["ffn_hidden"], max_len=c["max_len"], attention=kind), pkg["model"]


def main(phase, out_dir):
    spec = PHASES[phase]
    run = os.path.join(ROOT, spec["run"])
    bb_cfg, _ = backbone_config(spec["backbone"])
    cfg = M.LegalLMConfig(**bb_cfg, bidirectional=json.load(open(os.path.join(run, "config.json")))["bidirectional"],
                          **spec["config"], **spec["extra"](run))
    model = spec["cls"](cfg).eval()

    state = torch.load(os.path.join(run, "checkpoints", "best.pt"), map_location="cpu", weights_only=False)["model"]
    missing, unexpected = model.load_state_dict(state, strict=False)
    assert not missing and not unexpected, f"missing {missing}\nunexpected {unexpected}"

    M.LegalLMConfig.register_for_auto_class()
    spec["cls"].register_for_auto_class("AutoModel")
    os.makedirs(out_dir, exist_ok=True)
    model.save_pretrained(out_dir, safe_serialization=True)
    for f in ("tokenizer.json", "tokenizer_config.json"):
        shutil.copy(os.path.join(BASE_HF, f), os.path.join(out_dir, f))
    shutil.copy(os.path.join(run, "config.json"), os.path.join(out_dir, "training_config.json"))
    n = sum(p.numel() for p in model.parameters())
    print(f"{phase}: saved {spec['cls'].__name__} ({n:,} parameters) to {out_dir}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
