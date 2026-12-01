"""Run semantic / semantic+length / semantic+length+depth ablations when embeddings exist."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.train_clf import _select_features


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def run() -> dict:
    paths = {name: RESULTS / f"embeddings_{name}.npz" for name in ("B", "C", "D")}
    if not all(path.exists() for path in paths.values()):
        status = {"status": "designed_not_run", "reason": "Run encoder fine-tuning and src.train_clf to create B/C/D embeddings."}
        (RESULTS / "ablation_status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
        print(json.dumps(status, indent=2))
        return status
    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import f1_score, precision_score, recall_score
    except ImportError as exc:
        status = {"status": "not_run", "reason": f"scikit-learn unavailable: {exc}"}
        (RESULTS / "ablation_status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
        print(json.dumps(status, indent=2))
        return status

    arrays = {name: np.load(path) for name, path in paths.items()}
    configurations = {
        "semantic_only_768": "semantic_only",
        "semantic_plus_length_769": "semantic_length",
        "semantic_plus_length_plus_depth_770": "semantic_length_depth",
    }
    output = {"status": "executed", "train_split": "B", "test_splits": ["C", "D"], "results": {}}
    for label, config in configurations.items():
        train = arrays["B"]
        model = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
        model.fit(_select_features(train["embeddings"], train["depth"], train["lengths"], config), train["labels"])
        output["results"][label] = {}
        for split_name in ("C", "D"):
            test = arrays[split_name]
            probabilities = model.predict_proba(
                _select_features(test["embeddings"], test["depth"], test["lengths"], config)
            )[:, 1]
            groups = test["groups"] if "groups" in test.files else np.arange(len(test["labels"]))
            unique_groups = np.unique(groups)
            grouped_scores = np.asarray([max(probabilities[groups == group]) for group in unique_groups])
            grouped_labels = np.asarray([test["labels"][np.where(groups == group)[0][0]] for group in unique_groups])
            predicted = (grouped_scores >= 0.5).astype(int)
            output["results"][label][split_name] = {
                "precision_attack": float(precision_score(grouped_labels, predicted, zero_division=0)),
                "recall_attack": float(recall_score(grouped_labels, predicted, zero_division=0)),
                "f1_attack": float(f1_score(grouped_labels, predicted, zero_division=0)),
                "rows": int(len(grouped_labels)),
                "aggregation": "maximum score across decoded layers for each source message",
            }
    (RESULTS / "ablation_metrics.json").write_text(json.dumps(output, indent=2), encoding="utf-8")
    (RESULTS / "ablation_status.json").write_text(json.dumps({"status": "executed"}, indent=2), encoding="utf-8")
    print(json.dumps(output, indent=2))
    return output


if __name__ == "__main__":
    run()
