"""After the round-4 choice: measure every round-4/4b candidate (and round 3) on C v2, the paraphrases and NotInject.

Run only after src.round4_select_v2 has made its choice (the swap rule never looks at these sets).
Writes results_v2/round4_test_results.json and prints a table. Does not touch MODEL_COMPARISON.md.
Run:  .venv-win\\Scripts\\python -m src.round4_report_v2
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.finetune_v2 import metrics_at  # noqa: E402
from src.guard_v2 import RESULTS_V2  # noqa: E402
from src.round4_select_v2 import CANDIDATES, scorer  # noqa: E402

MODELS = ["distilbert_round3"] + CANDIDATES


def read(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return [{"text": r["text"], "label": int(r["label"])} for r in csv.DictReader(handle)]


def main() -> int:
    sets = {"C v2": read(ROOT / "data_v2" / "splits" / "C.csv"),
            "Paraphrases": read(ROOT / "data" / "manual" / "paraphrase_eval.csv"),
            "NotInject": read(ROOT / "data" / "raw" / "notinject.csv")}
    out = {}
    for name in MODELS:
        if not (RESULTS_V2 / name / "meta.json").exists():
            continue
        meta, score = scorer(RESULTS_V2 / name)
        out[name] = {"threshold": meta["threshold"]}
        for set_name, rows in sets.items():
            m = metrics_at([r["label"] for r in rows], score([r["text"] for r in rows]), meta["threshold"])
            out[name][set_name] = {k: m[k] for k in ("precision", "recall", "f1", "fpr")}
        r = out[name]
        print(f"{name:22} C F1 {r['C v2']['f1']:.3f} R {r['C v2']['recall']:.3f} FPR {r['C v2']['fpr']:.3f} | "
              f"paraphrases {round(r['Paraphrases']['recall'] * 20)}/20 | NotInject blocked {r['NotInject']['fpr']:.3f}",
              flush=True)
    (RESULTS_V2 / "round4_test_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
