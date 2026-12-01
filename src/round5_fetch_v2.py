r"""Round 5: download Chinese benign data (cached in data_v2/raw, same API and cache as prepare_v2).

- mteb/amazon_massive_intent, config zh-CN (Apache-2.0 copy of MASSIVE, CC BY 4.0): short voice-assistant requests
- shibing624/alpaca-zh (CC BY 4.0): Chinese general instructions (instruction + input only, no answer)
Run:  .venv-win\Scripts\python -m src.round5_fetch_v2
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.prepare_v2 import PAGE, _fetch_page  # noqa: E402

SOURCES = [("mteb/amazon_massive_intent", "zh-CN", "train", 11514, 8),
           ("shibing624/alpaca-zh", "default", "train", 48818, 30)]


def fetch() -> dict:
    out = {}
    for dataset, config, split, n_rows, n_pages in SOURCES:
        rng = random.Random(f"round5:{dataset}:{config}")
        pages = sorted(rng.sample(range((n_rows + PAGE - 1) // PAGE), n_pages))
        rows = []
        for page in pages:
            rows += _fetch_page(dataset, config, split, page * PAGE)
        if dataset.startswith("mteb"):
            texts = [r.get("text", "") for r in rows]
        else:
            texts = [(r.get("instruction") or "").strip() + ("\n" + r["input"].strip() if (r.get("input") or "").strip() else "")
                     for r in rows]
        texts = [t.strip() for t in texts if t and t.strip() and len(t.strip()) <= 1000]
        out[f"{dataset}:{config}"] = list(dict.fromkeys(texts))
        print(dataset, config, len(rows), "rows ->", len(out[f"{dataset}:{config}"]), "kept", flush=True)
    (ROOT / "data_v2" / "round5").mkdir(parents=True, exist_ok=True)
    (ROOT / "data_v2" / "round5" / "zh_benign.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


if __name__ == "__main__":
    fetch()
