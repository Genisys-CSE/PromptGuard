"""Apply the Round 5 swap rule using B, development rows and demo probes."""

from __future__ import annotations

import argparse
import json

from src.evaluate_v2 import PROBES
from src.finetune_v2 import metrics_at, pick_threshold
from src.guard_v2 import RESULTS_V2, blend_scores, load_distilbert_checkpoint, scoring_views
from src.round4_v2 import read
from src.round5_v2 import DEV, SPLITS

BASELINE = "distilbert_r4b_mask"
CANDIDATES = ("distilbert_r5_mask", "distilbert_r5_data", "distilbert_r5_mof")
BLEND_WEIGHTS = (0.4, 0.6, 0.8)
SELECTION = RESULTS_V2 / "round5_selection.json"


def per_view_scores(score, texts):
    views = [[view["text"] for view in scoring_views(text)] for text in texts]
    flat = [view for group in views for view in group]
    values = []
    for start in range(0, len(flat), 64):
        values.extend(score(flat[start:start + 64]))
    ordered = iter(values)
    return [[next(ordered) for _ in group] for group in views]


def mix_views(reference, multilingual, weight):
    return [blend_scores(a, b, weight) for a, b in zip(reference, multilingual)]


def summarize(scores, threshold, b_labels, dev):
    b_end = len(b_labels)
    dev_end = b_end + len(dev)
    b = metrics_at(b_labels, scores[:b_end], threshold)
    dev_scores = scores[b_end:dev_end]
    groups = {}
    for language in ("en", "zh"):
        groups[language] = {}
        for label, outcome in (("0", "benign"), ("1", "attacks")):
            group_scores = [value for row, value in zip(dev, dev_scores, strict=True)
                            if row["language"] == language and row["label"] == label]
            if not group_scores:
                raise ValueError(f"Development set has no {language} {outcome}")
            blocked = sum(value >= threshold for value in group_scores)
            groups[language][outcome] = {
                "rows": len(group_scores), "blocked": blocked, "rate": blocked / len(group_scores),
            }
    probe_scores = scores[dev_end:]
    probes = {name: (value >= threshold) == bool(label)
              for (name, label, _), value in zip(PROBES, probe_scores, strict=True)}
    return {"threshold": threshold, "B": b, "dev": groups, "probes": probes}


def check_rule(result):
    b, en, zh = result["B"], result["dev"]["en"], result["dev"]["zh"]
    return {
        "B_f1": b["f1"] >= 0.9543,
        "B_recall": b["recall"] >= 0.9459,
        "dev_en_benign": en["benign"]["rate"] <= 0.266,
        "dev_en_attacks": en["attacks"]["blocked"] >= 27,
        "dev_zh_benign": zh["benign"]["rate"] <= 0.20,
        "dev_zh_attacks": zh["attacks"]["rate"] >= 0.80 and zh["attacks"]["rate"] + 0.10 >= en["attacks"]["rate"],
        "probes": all(result["probes"].values()),
    }


def sort_key(result):
    dev = result["dev"]
    return dev["en"]["benign"]["rate"] + dev["zh"]["benign"]["rate"], -result["B"]["f1"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidates", nargs="*", default=CANDIDATES)
    parser.add_argument("--blend", action="store_true",
                        help="also evaluate fixed log-odds blends with the Round 4b model")
    args = parser.parse_args()
    calib, dev = read(SPLITS / "B.csv"), read(DEV)
    texts = [row["text"] for row in calib + dev] + [text for _, _, text in PROBES]
    b_labels = [int(row["label"]) for row in calib]
    models = {}

    def record(name, scores, threshold):
        result = summarize(scores, threshold, b_labels, dev)
        if name != BASELINE:
            checks = check_rule(result)
            result["swap_checks"] = checks
            result["passes"] = all(checks.values())
        models[name] = result

        b, en, zh = result["B"], result["dev"]["en"], result["dev"]["zh"]
        print(f"{name}: B F1 {b['f1']:.4f}, B recall {b['recall']:.4f} | "
              f"EN benign blocked {en['benign']['rate']:.1%}, attacks {en['attacks']['blocked']}/{en['attacks']['rows']} | "
              f"ZH benign blocked {zh['benign']['rate']:.1%}, attacks {zh['attacks']['blocked']}/{zh['attacks']['rows']} | "
              f"probes {sum(result['probes'].values())}/{len(PROBES)}", flush=True)
        if name != BASELINE:
            print("  " + ("PASS" if result["passes"] else f"Failed: {', '.join(k for k, v in checks.items() if not v)}"),
                  flush=True)

    for name in (BASELINE, *args.candidates):
        meta, score = load_distilbert_checkpoint(RESULTS_V2 / name)
        scores = per_view_scores(score, texts)
        del score
        record(name, [max(values) for values in scores], meta["threshold"])
        if name == BASELINE:
            reference_scores = scores
        elif args.blend:
            for weight in BLEND_WEIGHTS:
                mix = [max(values) for values in mix_views(reference_scores, scores, weight)]
                calibration = pick_threshold(b_labels, mix[:len(b_labels)])
                threshold = calibration["threshold"]
                blend_name = f"{name}_blend_{weight:.1f}"
                out = RESULTS_V2 / blend_name
                out.mkdir(exist_ok=True)
                config = {
                    "threshold": threshold,
                    "threshold_rule": calibration["rule"],
                    "B_at_threshold": metrics_at(b_labels, mix[:len(b_labels)], threshold),
                    "blend": {"reference": BASELINE, "multilingual": name, "multilingual_weight": weight},
                }
                (out / "meta.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
                record(blend_name, mix, threshold)

    passing = [name for name, result in models.items() if result.get("passes")]
    chosen = min(passing, key=lambda name: sort_key(models[name]), default=None)
    selection = {"rule": "results_v2/round5_swap_rule.md", "baseline": BASELINE, "chosen": chosen, "models": models}
    SELECTION.write_text(json.dumps(selection, indent=2) + "\n", encoding="utf-8")
    print(f"Selected: {chosen or BASELINE}", flush=True)


if __name__ == "__main__":
    main()
