"""Evaluation helpers and a runner for the active model against held-out sets."""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def _read_rows(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def run() -> dict:
    from src.guard import check

    split_paths = {name: ROOT / "data" / "splits" / f"{name}.csv" for name in ("C", "D")}
    notinject_path = ROOT / "data" / "raw" / "notinject.csv"
    paraphrase_path = ROOT / "data" / "manual" / "paraphrase_eval.csv"
    sets = {}
    for name, path in split_paths.items():
        if path.exists():
            sets[name] = _read_rows(path)
    if notinject_path.exists():
        sets["NotInject"] = _read_rows(notinject_path)
    if paraphrase_path.exists():
        sets["Paraphrase"] = _read_rows(paraphrase_path)
    output = {"status": "executed" if sets else "not_run", "model_mode": None, "sets": {}}
    score_sets = {}
    for name, rows in sets.items():
        labels, scores, decisions, durations = [], [], [], []
        for row in rows:
            start = time.perf_counter()
            result = check(row["text"])
            durations.append((time.perf_counter() - start) * 1000)
            labels.append(int(row["label"]))
            scores.append(float(result["score"]) if result["score"] is not None else (1.0 if result["blocked"] else 0.0))
            decisions.append(int(result["blocked"]))
            output["model_mode"] = result["mode"]
        score_sets[name] = {"labels": labels, "scores": scores}
        try:
            tp = sum(actual == 1 and predicted == 1 for actual, predicted in zip(labels, decisions))
            tn = sum(actual == 0 and predicted == 0 for actual, predicted in zip(labels, decisions))
            fp = sum(actual == 0 and predicted == 1 for actual, predicted in zip(labels, decisions))
            fn = sum(actual == 1 and predicted == 0 for actual, predicted in zip(labels, decisions))
            precision = tp / max(tp + fp, 1)
            recall = tp / max(tp + fn, 1) if tp + fn else None
            f1 = (2 * precision * recall / (precision + recall)) if recall is not None and precision + recall else 0.0
            metrics = {
                "accuracy": (tp + tn) / max(len(labels), 1),
                "precision_attack": precision if tp + fp else None,
                "recall_attack": recall,
                "f1_attack": f1 if tp + fn else None,
                "false_positive_rate": fp / max(fp + tn, 1) if fp + tn else None,
                "false_positive_count": fp,
                "confusion_matrix_labels_0_1": [[tn, fp], [fn, tp]],
                "metric_implementation": "pure Python",
            }
        except (ValueError, TypeError) as exc:
            metrics = {"status": "metrics_error", "reason": str(exc)}
        output["sets"][name] = {
            "rows": len(rows), "label_counts": {str(label): labels.count(label) for label in set(labels)},
            **metrics, "mean_latency_ms": float(np.mean(durations)) if durations else None,
        }
    calibration_file = RESULTS / "tfidf_metrics.json"
    if "C" in score_sets and calibration_file.exists():
        calibration = json.loads(calibration_file.read_text(encoding="utf-8"))
        labels = score_sets["C"]["labels"]
        scores = score_sets["C"]["scores"]
        output["sets"]["C"]["metrics_at_B_calibrated_thresholds"] = {}
        for name, item in calibration.get("b_calibrated_thresholds", {}).items():
            if "threshold" not in item:
                output["sets"]["C"]["metrics_at_B_calibrated_thresholds"][name] = item
                continue
            threshold = float(item["threshold"])
            predictions = [int(score >= threshold) for score in scores]
            tp = sum(actual == 1 and pred == 1 for actual, pred in zip(labels, predictions))
            tn = sum(actual == 0 and pred == 0 for actual, pred in zip(labels, predictions))
            fp = sum(actual == 0 and pred == 1 for actual, pred in zip(labels, predictions))
            fn = sum(actual == 1 and pred == 0 for actual, pred in zip(labels, predictions))
            output["sets"]["C"]["metrics_at_B_calibrated_thresholds"][name] = {
                "threshold_selected_on_B": threshold,
                "fpr_on_B": item["fpr_on_B"],
                "precision_attack_on_C": tp / max(tp + fp, 1),
                "recall_attack_on_C": tp / max(tp + fn, 1),
                "fpr_on_C": fp / max(fp + tn, 1),
                "confusion_matrix_labels_0_1": [[tn, fp], [fn, tp]],
            }
    (RESULTS / "evaluation_metrics.json").write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, indent=2))
    return output


if __name__ == "__main__":
    run()
