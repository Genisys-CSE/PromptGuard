"""Train the classical TF-IDF baseline on A and evaluate it once on C."""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

from src.candidates import candidate_layers
from src.simple_ml import SimpleTfidfLogisticRegression


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def _read_split(name: str) -> list[dict]:
    with (ROOT / "data" / "splits" / f"{name}.csv").open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _metrics_at_threshold(labels: list[int], scores: list[float], threshold: float) -> dict:
    predicted = [int(score >= threshold) for score in scores]
    tp = sum(label == 1 and guess == 1 for label, guess in zip(labels, predicted))
    tn = sum(label == 0 and guess == 0 for label, guess in zip(labels, predicted))
    fp = sum(label == 0 and guess == 1 for label, guess in zip(labels, predicted))
    fn = sum(label == 1 and guess == 0 for label, guess in zip(labels, predicted))
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    return {
        "threshold": float(threshold), "precision_attack": precision, "recall_attack": recall,
        "false_positive_rate": fp / max(fp + tn, 1), "false_positives": fp,
        "confusion_matrix_labels_0_1": [[tn, fp], [fn, tp]],
    }


def run() -> dict:
    RESULTS.mkdir(parents=True, exist_ok=True)
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
        from joblib import dump
        sklearn_available = True
    except ImportError:
        sklearn_available = False

    try:
        train_rows, test_rows = _read_split("A"), _read_split("C")
    except FileNotFoundError:
        status = {"status": "not_run", "reason": "Run python -m src.prepare first."}
        (RESULTS / "tfidf_status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
        print(json.dumps(status, indent=2))
        return status

    train_texts, train_labels = [], []
    for row in train_rows:
        _, _, views = candidate_layers(row["text"])
        unique_views = list(dict.fromkeys(view["text"] for view in views))
        train_texts.extend(unique_views)
        train_labels.extend([int(row["label"])] * len(unique_views))
    test_labels = [int(row["label"]) for row in test_rows]
    if len(set(train_labels)) < 2 or len(set(test_labels)) < 2:
        status = {
            "status": "not_run",
            "reason": "Both classes must be represented in training A and test C.",
            "train_label_counts": dict(Counter(train_labels)),
            "test_label_counts": dict(Counter(test_labels)),
        }
        (RESULTS / "tfidf_status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
        print(json.dumps(status, indent=2))
        return status

    if sklearn_available:
        vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=30_000, strip_accents="unicode")
        x_train = vectorizer.fit_transform(train_texts)
        classifier = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
        classifier.fit(x_train, train_labels)
        dump({"vectorizer": vectorizer, "classifier": classifier}, RESULTS / "tfidf.joblib")
        baseline_implementation = "scikit-learn"
        def score_text(text):
            _, _, views = candidate_layers(text)
            matrix = vectorizer.transform([view["text"] for view in views])
            return float(classifier.predict_proba(matrix)[:, 1].max())
    else:
        classifier = SimpleTfidfLogisticRegression().fit(train_texts, train_labels)
        classifier.save(RESULTS / "tfidf.json")
        baseline_implementation = "project pure-Python fallback"
        def score_text(text):
            _, _, views = candidate_layers(text)
            return max(classifier.predict_proba_text(view["text"]) for view in views)
    probabilities = [score_text(row["text"]) for row in test_rows]
    if sklearn_available:
        predictions = (probabilities >= 0.5).astype(int)
        predictions = [int(value) for value in predictions]
    else:
        predictions = [int(value >= 0.5) for value in probabilities]
    if sklearn_available:
        matrix = confusion_matrix(test_labels, predictions, labels=[0, 1]).tolist()
        accuracy = float(accuracy_score(test_labels, predictions))
        precision = float(precision_score(test_labels, predictions, zero_division=0))
        recall = float(recall_score(test_labels, predictions, zero_division=0))
        f1 = float(f1_score(test_labels, predictions, zero_division=0))
    else:
        tp = sum(y == 1 and pred == 1 for y, pred in zip(test_labels, predictions))
        tn = sum(y == 0 and pred == 0 for y, pred in zip(test_labels, predictions))
        fp = sum(y == 0 and pred == 1 for y, pred in zip(test_labels, predictions))
        fn = sum(y == 1 and pred == 0 for y, pred in zip(test_labels, predictions))
        matrix = [[tn, fp], [fn, tp]]
        accuracy = (tp + tn) / max(len(test_labels), 1)
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-12)

    calibration_rows = _read_split("B")
    calibration_labels = [int(row["label"]) for row in calibration_rows]
    calibration_scores = [score_text(row["text"]) for row in calibration_rows]
    b_calibrated_thresholds = {}
    c_calibrated_metrics = {}
    for name, maximum_fpr in (("1pct_fpr", 0.01), ("5pct_fpr", 0.05)):
        thresholds = sorted(set(calibration_scores + [max(calibration_scores, default=1.0) + 1e-9]))
        eligible = []
        for candidate_threshold in thresholds:
            measured = _metrics_at_threshold(calibration_labels, calibration_scores, candidate_threshold)
            if measured["false_positive_rate"] <= maximum_fpr:
                eligible.append(measured)
        selected = max(eligible, key=lambda item: (item["recall_attack"], item["threshold"])) if eligible else None
        if selected:
            b_calibrated_thresholds[name] = {
                "threshold": selected["threshold"],
                "fpr_on_B": selected["false_positive_rate"],
                "recall_on_B": selected["recall_attack"],
            }
            c_calibrated_metrics[name] = _metrics_at_threshold(test_labels, probabilities, selected["threshold"])
        else:
            b_calibrated_thresholds[name] = {"status": "no_eligible_threshold"}
            c_calibrated_metrics[name] = {"status": "not_available"}
    metrics = {
        "status": "executed",
        "model": "TF-IDF unigram/bigram + class-weighted logistic regression",
        "implementation": baseline_implementation,
        "training_split": "A (including A-only augmentation)",
        "test_split": "C",
        "threshold": 0.5,
        "b_threshold_calibration_split": "B",
        "b_calibrated_thresholds": b_calibrated_thresholds,
        "C_metrics_at_B_calibrated_thresholds": c_calibrated_metrics,
        "train_rows": len(train_rows),
        "training_candidate_views": len(train_texts),
        "test_rows": len(test_rows),
        "test_label_counts": {str(key): value for key, value in Counter(test_labels).items()},
        "accuracy": accuracy,
        "precision_attack": precision,
        "recall_attack": recall,
        "f1_attack": f1,
        "confusion_matrix_labels_0_1": matrix,
        "note": "Small development-subset metrics are not final project performance." if len(test_rows) < 500 else "Single held-out split C measurement.",
    }
    (RESULTS / "tfidf_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (RESULTS / "tfidf_status.json").write_text(json.dumps({"status": "executed"}, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    run()
