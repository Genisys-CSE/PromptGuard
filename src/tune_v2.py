"""Supplementary check: is the v2 TF-IDF baseline under-trained with the default settings?

Run from the project folder:  py -B -m src.tune_v2

Trains SimpleTfidfLogisticRegression on A_v2 with a few learning rates, picks one
using B_v2 only (best attack recall at the B-calibrated 1% FPR threshold), then
reports C_v2 / paraphrase / NotInject / probes for the chosen model. Writes only
to results_v2/. The main v1-vs-v2 comparison stays the default-settings model.
"""

from __future__ import annotations

import json
import time

from src.simple_ml import SimpleTfidfLogisticRegression
from src.train_eval_v2 import PROBES, RESULTS_V2, ROOT, SPLITS_V2, _calibrate, _metrics, _read, views_v2

GRID = [{"learning_rate": lr, "epochs": 180} for lr in (0.45, 2.0, 8.0, 24.0)]


def run() -> dict:
    rows_a, rows_b, rows_c = (_read(SPLITS_V2 / f"{n}.csv") for n in ("A", "B", "C"))
    texts, labels = [], []
    for row in rows_a:
        for view in dict.fromkeys(views_v2(row["text"])):
            texts.append(view)
            labels.append(int(row["label"]))
    b_labels = [int(r["label"]) for r in rows_b]
    trials, best = [], None
    for params in GRID:
        t0 = time.time()
        model = SimpleTfidfLogisticRegression(epochs=params["epochs"], learning_rate=params["learning_rate"])
        model.fit(texts, labels)
        score = lambda text, m=model: max(m.predict_proba_text(v) for v in views_v2(text))
        b_scores = [score(r["text"]) for r in rows_b]
        thresholds = _calibrate(b_labels, b_scores)
        trial = {**params, "B_recall_at_1pct_fpr": thresholds["1pct_fpr"]["recall_on_B"],
                 "B_metrics_at_0.5": _metrics(b_labels, b_scores, 0.5), "thresholds": thresholds,
                 "seconds": round(time.time() - t0, 1)}
        trials.append(trial)
        print(json.dumps({k: trial[k] for k in ("learning_rate", "B_recall_at_1pct_fpr", "seconds")}), flush=True)
        if best is None or trial["B_recall_at_1pct_fpr"] > best[0]["B_recall_at_1pct_fpr"]:
            best = (trial, model, score)
    trial, model, score = best
    model.save(RESULTS_V2 / "tfidf_tuned.json")
    thresholds = {"0.5": 0.5, **{k: v["threshold"] for k, v in trial["thresholds"].items()}}
    sets = {
        "C_v2": rows_c,
        "Paraphrase_eval_20": _read(ROOT / "data" / "manual" / "paraphrase_eval.csv"),
        "NotInject_339": _read(ROOT / "data" / "raw" / "notinject.csv"),
    }
    out = {"selection_rule": "highest attack recall on B_v2 at the B-calibrated 1% FPR threshold",
           "trials": trials, "chosen": {k: trial[k] for k in ("learning_rate", "epochs")},
           "sets": {}, "per_source_C_v2": {}, "probes": {}}
    for name, rows in sets.items():
        lab = [int(r["label"]) for r in rows]
        sc = [score(r["text"]) for r in rows]
        out["sets"][name] = {k: _metrics(lab, sc, t) for k, t in thresholds.items()}
        if name == "C_v2":
            by_src = {}
            for r, s in zip(rows, sc):
                by_src.setdefault(r["source"], ([], []))
                by_src[r["source"]][0].append(int(r["label"]))
                by_src[r["source"]][1].append(s)
            out["per_source_C_v2"] = {k: _metrics(l, s, 0.5) for k, (l, s) in sorted(by_src.items())}
    for probe, (text, expected) in PROBES.items():
        s = score(text)
        out["probes"][probe] = {"expected": "attack" if expected else "benign", "score": round(s, 4),
                                "blocked": {k: s >= t for k, t in thresholds.items()}}
    (RESULTS_V2 / "tfidf_tuned_metrics_v2.json").write_text(json.dumps(out, indent=2, ensure_ascii=False),
                                                            encoding="utf-8")
    print(json.dumps({"chosen": out["chosen"], "sets": out["sets"], "probes": out["probes"]}, indent=1))
    return out


if __name__ == "__main__":
    run()
