# CS781 Capstone — Legal NLP (7 phases)

```
CS781_Capstone/
├── final_submission/      Submitted report PDF, report_code ZIP, Q4 answer, report_src (LaTeX), staging
├── hf_release/            Hugging Face release prep: indian-legal-lm-58m/ (Llama format) + scripts/ (convert, verify)
├── cs781-capstone/        Clean code repo (git, github.com/akashiitkanpur/cs781-capstone)
│   ├── phase1_pretraining … phase7_prior_case_retrieval
│   └── README.md, requirements.txt, codabench_submissions.csv
└── experiments/           Raw Colab working folders (data, caches, runs, checkpoints, submissions)
    ├── cs781_phase1/      Pre-training: BPE tokenizer, decoder (MHA/MLA), prefix-LM (GQA), enc-dec
    ├── cs781_phase2/      NER
    ├── cs781_phase3/      Rhetorical roles
    ├── cs781_phase4/      Judgment prediction
    ├── cs781_phase5/      Statute identification (LSI)
    ├── cs781_phase6/      Summarization
    └── cs781_phase7/      Prior case retrieval (PCR)
```

Each `experiments/cs781_phaseN` folder holds `data/`, `cache/`, `runs/`, `results.csv`
and (where made) `submissions/` with the Codabench ZIPs.

> **On GitHub:** model weights, checkpoints, the course data, caches and test-set predictions
> (about 25 GB) are not in this repo. See [LEFT_OUT.md](LEFT_OUT.md) for the full list.
> `cs781-capstone/` is a submodule; clone with `git clone --recurse-submodules`.
> Course data: [Exploration-Lab/CS-781-Capstone](https://huggingface.co/datasets/Exploration-Lab/CS-781-Capstone) (gated).

## Re-running notebooks in Colab

The notebooks were written for the old location, e.g. `/content/drive/MyDrive/cs781_phase1`.
After this reorganisation, change the base path to:

```
/content/drive/MyDrive/CS781_Capstone/experiments/cs781_phaseN
```

`experiments/cs781_phase1/CS781_Phase1_decoder_mla_v1.ipynb` is the Phase 1 decoder (MLA) notebook.
