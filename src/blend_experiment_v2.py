"""Blend DistilBERT and TF-IDF v2 scores; choose the blend on B only, report on test sets. Run: .venv-win\Scripts\python -m src.blend_experiment_v2"""
import csv
import json
import sys
from pathlib import Path

ROOT = str(Path(__file__).resolve().parents[1])
sys.path.insert(0, ROOT)
from src.finetune_v2 import metrics_at, pick_threshold  # noqa: E402
from src.guard_v2 import _get_scorer, scoring_views, tfidf_models  # noqa: E402


def read(path):
    return [{"text": r["text"], "label": int(r["label"])} for r in csv.DictReader(open(path, encoding="utf-8", newline=""))]


sets = {
    "B": read(ROOT + r"\data_v2\splits\B.csv"),
    "C": read(ROOT + r"\data_v2\splits\C.csv"),
    "Paraphrase": read(ROOT + r"\data\manual\paraphrase_eval.csv"),
    "NotInject": read(ROOT + r"\data\raw\notinject.csv"),
}
_, _, bert = _get_scorer()
_, _, tfidf = tfidf_models()["TF-IDF (v2, new data)"]
scores = {}
for name, rows in sets.items():
    b, t = [], []
    for r in rows:
        views = [v["text"] for v in scoring_views(r["text"])]
        b.append(max(bert(views)))
        t.append(max(tfidf(views)))
    scores[name] = (b, t, [r["label"] for r in rows])
    print("scored", name, flush=True)

print(f"{'w_bert':>6} | {'B F1':>5} {'thr':>6} | {'C F1':>5} {'C FPR':>5} | {'Para R':>6} | {'NotInj FPR':>10}")
results = []
for w in (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.0):
    blend = {k: [w * x + (1 - w) * y for x, y in zip(b, t)] for k, (b, t, _) in scores.items()}
    pick = pick_threshold(scores["B"][2], blend["B"], 0.02)
    thr = pick["threshold"]
    c = metrics_at(scores["C"][2], blend["C"], thr)
    p = metrics_at(scores["Paraphrase"][2], blend["Paraphrase"], thr)
    n = metrics_at(scores["NotInject"][2], blend["NotInject"], thr)
    results.append({"w_bert": w, "B_f1": pick["f1"], "threshold": thr, "C_f1": c["f1"], "C_fpr": c["fpr"],
                    "para_recall": p["recall"], "notinject_fpr": n["fpr"]})
    print(f"{w:6.1f} | {pick['f1']:.3f} {thr:.4f} | {c['f1']:.3f} {c['fpr']:.3f} | {p['recall']:6.2f} | {n['fpr']:10.3f}", flush=True)
best = max(results, key=lambda r: r["B_f1"])
print("chosen on B only:", best)
json.dump({"results": results, "chosen_on_B": best}, open(ROOT + r"\results_v2\blend_experiment.json", "w"), indent=2)
