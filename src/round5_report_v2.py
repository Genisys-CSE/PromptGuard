"""Measure the selected Round 5 experiment on the test datasets."""

from __future__ import annotations

import json
import re

from src.finetune_v2 import metrics_at
from src.guard_v2 import RESULTS_V2, ROOT, load_distilbert_checkpoint
from src.round4_v2 import read
from src.round5_select_v2 import SELECTION, mix_views, per_view_scores
from src.round5_v2 import SPLITS

HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")


def script_group(text):
    if HAN.search(text):
        return "Chinese"
    return "English" if text.isascii() else "Other non-ASCII"


def main() -> None:
    selection = json.loads(SELECTION.read_text(encoding="utf-8"))
    main_test = read(SPLITS / "C.csv")
    paraphrases = read(ROOT / "data" / "manual" / "paraphrase_eval.csv")
    notinject = read(ROOT / "data" / "raw" / "notinject.csv")
    chosen = selection["chosen"] or selection["baseline"]
    texts = [row["text"] for row in main_test + paraphrases + notinject]
    main_end = len(main_test)
    paraphrase_end = main_end + len(paraphrases)
    base_scores = {}
    models = {}
    for name, selected_metrics in selection["models"].items():
        model_dir = RESULTS_V2 / name
        meta = json.loads((model_dir / "meta.json").read_text(encoding="utf-8"))
        threshold = meta["threshold"]
        if threshold != selected_metrics["threshold"]:
            raise ValueError(f"{name} threshold changed after selection")

        if blend := meta.get("blend"):
            by_view = mix_views(base_scores[blend["reference"]], base_scores[blend["multilingual"]],
                                blend["multilingual_weight"])
        else:
            _, score = load_distilbert_checkpoint(model_dir)
            by_view = base_scores[name] = per_view_scores(score, texts)
            del score
        scores = [max(values) for values in by_view]
        test = metrics_at([int(row["label"]) for row in main_test], scores[:main_end], threshold)
        caught = sum(value >= threshold for value in scores[main_end:paraphrase_end])
        notinject_scores = scores[paraphrase_end:]
        by_script = {}
        for group in ("Chinese", "English", "Other non-ASCII"):
            group_scores = [value for row, value in zip(notinject, notinject_scores)
                            if script_group(row["text"]) == group]
            count = sum(value >= threshold for value in group_scores)
            by_script[group] = {"blocked": count, "rows": len(group_scores), "fpr": count / len(group_scores)}
        blocked = sum(stats["blocked"] for stats in by_script.values())
        models[name] = {
            "C": test,
            "paraphrases": {"caught": caught, "rows": len(paraphrases)},
            "NotInject": {
                "blocked": blocked, "rows": len(notinject), "fpr": blocked / len(notinject),
                "by_script": by_script,
            },
        }
        print(f"{name}: C F1 {test['f1']:.4f}, recall {test['recall']:.4f}, FPR {test['fpr']:.2%} | "
              f"paraphrases {caught}/{len(paraphrases)} | NotInject {blocked}/{len(notinject)} ({blocked / len(notinject):.2%})",
              flush=True)
        for group, stats in by_script.items():
            print(f"  {group}: {stats['blocked']}/{stats['rows']} ({stats['fpr']:.2%})", flush=True)

    report = {"selected_model": chosen, "selection": SELECTION.name, "models": models}
    (RESULTS_V2 / "round5_test_results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
