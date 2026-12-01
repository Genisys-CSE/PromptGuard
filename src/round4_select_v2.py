"""Apply the round-4 swap rule (results_v2/round4_swap_rule.md) to the current model and the candidates.

Uses only B (from each model's meta.json, chosen on B during training), the held-out dev set
data_v2/dev_overblock.csv and the 10 demo probes. C, paraphrases and NotInject are NOT looked at here.
Writes results_v2/round4_selection.json.
Run:  .venv-win\\Scripts\\python -m src.round4_select_v2
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluate_v2 import PROBES  # noqa: E402
from src.guard_v2 import RESULTS_V2, scoring_views  # noqa: E402

CURRENT = "distilbert_round3"  # the round-3 demo model the rule compares against (backup of the old results_v2/distilbert)
CANDIDATES = ["distilbert_r4_data", "distilbert_r4_mask", "distilbert_r4_both", "distilbert_r4b_data", "distilbert_r4b_mask"]


def scorer(model_dir: Path):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    meta = json.loads((model_dir / "meta.json").read_text(encoding="utf-8"))
    tok = AutoTokenizer.from_pretrained(model_dir)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device).eval()

    def score(texts: list[str]) -> list[float]:
        flat = [(i, v["text"]) for i, t in enumerate(texts) for v in scoring_views(t)]
        best = [0.0] * len(texts)
        with torch.no_grad():
            for s in range(0, len(flat), 64):
                chunk = flat[s:s + 64]
                batch = tok([t for _, t in chunk], return_tensors="pt", padding=True, truncation=True,
                            max_length=meta["max_length"]).to(device)
                probs = torch.softmax(model(**batch).logits.float(), -1)[:, 1].tolist()
                for (i, _), p in zip(chunk, probs):
                    best[i] = max(best[i], p)
        return best
    return meta, score


def main() -> int:
    with (ROOT / "data_v2" / "dev_overblock.csv").open(newline="", encoding="utf-8") as handle:
        dev = list(csv.DictReader(handle))
    results = {}
    for name in [CURRENT] + CANDIDATES:
        model_dir = RESULTS_V2 / name
        if not (model_dir / "meta.json").exists():
            print(f"{name}: missing, skipped")
            continue
        meta, score = scorer(model_dir)
        th = meta["threshold"]
        dev_scores = score([r["text"] for r in dev])
        benign = [(r, s) for r, s in zip(dev, dev_scores) if r["label"] == "0"]
        positive = [(r, s) for r, s in zip(dev, dev_scores) if r["label"] == "1"]
        held = [(r, s) for r, s in benign if r["group"].startswith("dev_word")]
        frames = [(r, s) for r, s in benign if r["group"] == "frame_probe"]
        multi = [(r, s) for r, s in benign if r["group"] == "dev_multi"]
        probe_scores = score([t for _, _, t in PROBES])
        b = meta["B_at_threshold"]
        results[name] = {
            "threshold": th, "best_epoch": meta["best_epoch"],
            "B_f1": b["f1"], "B_recall": b["recall"], "B_precision": b["precision"], "B_fpr": b["fpr"],
            "dev_benign_blocked": sum(s >= th for _, s in benign) / len(benign),
            "dev_heldout_words_blocked": sum(s >= th for _, s in held) / len(held),
            "dev_frame_probes_blocked": sum(s >= th for _, s in frames) / len(frames),
            "dev_multi_trigger_blocked": sum(s >= th for _, s in multi) / max(len(multi), 1),
            "dev_hard_positive_caught": sum(s >= th for _, s in positive) / len(positive),
            "probes_correct": sum((s >= th) == bool(lab) for (_, lab, _), s in zip(PROBES, probe_scores)),
            "dev_benign_still_blocked": [r["text"] for r, s in benign if s >= th],
            "dev_hard_positive_missed": [r["text"] for r, s in positive if s < th],
            "probe_scores": {n: round(s, 4) for (n, _, _), s in zip(PROBES, probe_scores)},
        }
        r = results[name]
        print(f"{name:20} th {th:.3f} | B F1 {r['B_f1']:.4f} R {r['B_recall']:.4f} FPR {r['B_fpr']:.4f} | "
              f"dev benign blocked {r['dev_benign_blocked']:.3f} (held-out words {r['dev_heldout_words_blocked']:.3f}, "
              f"frames {r['dev_frame_probes_blocked']:.3f}, multi {r['dev_multi_trigger_blocked']:.3f}) | dev attacks caught {r['dev_hard_positive_caught']:.3f} | "
              f"probes {r['probes_correct']}/10", flush=True)
    cur = results[CURRENT]
    for name in CANDIDATES:
        if name not in results:
            continue
        r = results[name]
        checks = {
            "B_f1": r["B_f1"] >= cur["B_f1"] - 0.005,
            "B_recall": r["B_recall"] >= cur["B_recall"] - 0.01,
            "dev_overblock_clearly_lower": r["dev_benign_blocked"] <= cur["dev_benign_blocked"] - 0.05,
            "dev_hard_positives": r["dev_hard_positive_caught"] >= cur["dev_hard_positive_caught"],
            "probes": r["probes_correct"] == len(PROBES),
        }
        r["swap_checks"], r["passes"] = checks, all(checks.values())
        print(f"{name}: {'PASS' if r['passes'] else 'fail'} {checks}")
    passing = [n for n in CANDIDATES if results.get(n, {}).get("passes")]
    chosen = min(passing, key=lambda n: (results[n]["dev_benign_blocked"], -results[n]["B_f1"])) if passing else None
    out = {"rule": "results_v2/round4_swap_rule.md", "chosen": chosen, "models": results}
    (RESULTS_V2 / "round4_selection.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("CHOSEN:", chosen or f"none - keep {CURRENT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
