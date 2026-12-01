"""Encode B with the fine-tuned encoder and train the structural fusion head."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from src.decode import decode_chain

import numpy as np

from src.features import ENCODER_DIM


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def _status(payload: dict) -> dict:
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "fusion_status.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return payload


def _encode_rows(rows: list[dict], split_name: str, tokenizer, encoder, torch, device):
    texts, depths, lengths, labels, groups = [], [], [], [], []
    group_index = 0
    for row in rows:
        layers = decode_chain(row["text"], max_depth=3, max_len=20_000)
        chain_depth = len(layers) - 1
        for layer in layers:
            texts.append(layer)
            depths.append(chain_depth)
            lengths.append(len(layer))
            labels.append(int(row["label"]))
            groups.append(group_index)
        group_index += 1
    embeddings = []
    batch_size = 16
    for start in range(0, len(texts), batch_size):
        text_batch = texts[start:start + batch_size]
        tokens = tokenizer(text_batch, return_tensors="pt", padding=True, truncation=True, max_length=256)
        tokens = {key: value.to(device) for key, value in tokens.items()}
        with torch.no_grad():
            hidden = encoder(**tokens).last_hidden_state
            mask = tokens["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        embeddings.extend(pooled.cpu().numpy())
    path = RESULTS / f"embeddings_{split_name}.npz"
    np.savez_compressed(
        path, embeddings=np.asarray(embeddings), depth=np.asarray(depths),
        lengths=np.asarray(lengths), labels=np.asarray(labels), groups=np.asarray(groups),
    )
    return np.asarray(embeddings), np.asarray(depths), np.asarray(lengths), np.asarray(labels), np.asarray(groups)


def _read_rows(name: str) -> list[dict]:
    with (ROOT / "data" / "splits" / f"{name}.csv").open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _select_features(embedding, depth, lengths, config: str):
    if config == "semantic_only":
        return embedding
    if config == "semantic_length":
        return np.column_stack((embedding, lengths))
    if config == "semantic_length_depth":
        return np.column_stack((embedding, depth, lengths))
    raise ValueError(f"unknown fusion configuration: {config}")


def run() -> dict:
    model_dir = RESULTS / "encoder"
    if not model_dir.exists():
        return _status({"status": "not_run", "reason": "Fine-tuned encoder artifact is absent; no random embeddings are used."})
    try:
        import torch
        from joblib import dump
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import train_test_split
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError as exc:
        return _status({"status": "not_run", "reason": f"Fusion dependencies are missing: {exc}"})

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    encoder = model.distilbert
    encoder.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    encoder.to(device)
    encoded = {name: _encode_rows(_read_rows(name), name, tokenizer, encoder, torch, device) for name in ("B", "C", "D")}
    embeddings, depths, lengths, labels, _groups = encoded["B"]
    if embeddings.ndim != 2 or embeddings.shape[1] != ENCODER_DIM:
        return _status({"status": "not_run", "reason": f"Expected 768-d pooled vectors; got {embeddings.shape}."})
    config = "semantic_length_depth"
    train_indices, calibration_indices = train_test_split(
        np.arange(len(labels)), test_size=0.25, random_state=42, stratify=labels,
    )
    x_train = _select_features(embeddings[train_indices], depths[train_indices], lengths[train_indices], config)
    classifier = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
    classifier.fit(x_train, labels[train_indices])
    calibration_labels = labels[calibration_indices]
    x_calibration = _select_features(
        embeddings[calibration_indices], depths[calibration_indices], lengths[calibration_indices], config,
    )
    probabilities = classifier.predict_proba(x_calibration)[:, 1]
    threshold_scores = []
    for threshold in np.arange(0.1, 0.91, 0.05):
        predictions = probabilities >= threshold
        fp = int(np.sum((calibration_labels == 0) & predictions))
        tn = int(np.sum((calibration_labels == 0) & ~predictions))
        fpr = fp / max(fp + tn, 1)
        recall = float(np.sum((calibration_labels == 1) & predictions) / max(np.sum(calibration_labels == 1), 1))
        threshold_scores.append({"threshold": round(float(threshold), 2), "fpr_on_B_calibration": fpr, "recall_on_B_calibration": recall})
    eligible = [item for item in threshold_scores if item["fpr_on_B_calibration"] <= 0.05]
    selected = max(eligible, key=lambda item: item["recall_on_B_calibration"]) if eligible else min(threshold_scores, key=lambda item: item["fpr_on_B_calibration"])
    dump({"classifier": classifier, "threshold": selected["threshold"], "configuration": config}, RESULTS / "fusion.joblib")
    return _status({
        "status": "executed", "configuration": config, "encoder_dim": ENCODER_DIM,
        "feature_count": ENCODER_DIM + 2,
        "train_split": "75% stratified fit fold of B",
        "threshold_split": "25% stratified calibration fold of B",
        "threshold_selected_on_B_calibration_fold": selected,
        "threshold_sweep": threshold_scores,
        "note": "C remains untouched during threshold selection. The small B calibration fold makes these estimates provisional.",
        "embeddings_written": [f"results/embeddings_{name}.npz" for name in ("B", "C", "D")],
    })


if __name__ == "__main__":
    run()
