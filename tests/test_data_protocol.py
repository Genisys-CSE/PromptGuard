import csv
import json
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]


def _texts(path: Path) -> set[str]:
    with path.open(newline="", encoding="utf-8") as handle:
        return {row["text"].strip().casefold() for row in csv.DictReader(handle)}


def test_split_d_and_heldout_paraphrases_do_not_leak_into_abc():
    required = [ROOT / "data" / "splits" / f"{name}.csv" for name in ("A", "B", "C", "D")]
    paraphrase = ROOT / "data" / "manual" / "paraphrase_eval.csv"
    if not all(path.exists() for path in required) or not paraphrase.exists():
        pytest.skip("Run python -m src.prepare to create the split files first.")
    abc = set.union(*(_texts(ROOT / "data" / "splits" / f"{name}.csv") for name in ("A", "B", "C")))
    d = _texts(ROOT / "data" / "splits" / "D.csv")
    paraphrase_texts = _texts(paraphrase)
    assert not (abc & d)
    assert not (abc & paraphrase_texts)


def test_data_audit_records_zero_split_d_overlap():
    audit_path = ROOT / "results" / "data_audit.json"
    if not audit_path.exists():
        pytest.skip("Run python -m src.prepare to generate the audit file first.")
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    assert audit["split_d_leakage_rows"] == 0
    assert audit["notinject_evaluation_only"] is True
