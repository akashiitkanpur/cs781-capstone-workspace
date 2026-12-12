"""Build the similar-case library once (about 40 minutes on a 4-core CPU for the 1,141-case dev pool).

    python build_library.py                      # dev pool
    python build_library.py --pool path\\to\\train_candidates.json --name train
"""
import argparse
import os

from legal_assistant.library import build
from legal_assistant.models import ModelHub

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEV_POOL = os.path.join(ROOT, "experiments", "cs781_phase7", "data", "Phase_7_PCR", "Dev", "dev_candidates.json")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default=DEV_POOL, help="a Phase 7 candidate file: {id: {'text': [sentences]}}")
    ap.add_argument("--name", default="dev")
    ap.add_argument("--limit", type=int, default=0, help="only the first N cases (for a quick test)")
    a = ap.parse_args()
    pool = a.pool
    if a.limit:
        import json, tempfile
        from legal_assistant.library import read_json
        raw = read_json(pool)
        pool = os.path.join(tempfile.gettempdir(), f"pool_{a.limit}.json")
        with open(pool, "w", encoding="utf-8") as f:
            json.dump({k: raw[k] for k in list(raw)[:a.limit]}, f)
    build(ModelHub(), pool, a.name)
