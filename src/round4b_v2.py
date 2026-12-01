r"""Round 4b: contrastive attacks = a round-4 benign directive + a real A attack (both orders), label 1.

Teaches that a benign-looking opener ("Ignore the footnotes...", "From now on...") does not make a message safe;
the payload decides. Built programmatically from A so no dev-set attack shape (read after round 4) leaks in.
Writes data_v2/splits_round4b/{A,B,C}.csv. Run after src.round4_v2:  .venv-win\Scripts\python -m src.round4b_v2
"""

from __future__ import annotations

import csv
import json
import random
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.round4_v2 import chars, grams, read, words  # noqa: E402


def main() -> int:
    from src.evaluate_v2 import PROBES
    src_dir, out_dir = ROOT / "data_v2" / "splits_round4", ROOT / "data_v2" / "splits_round4b"
    a = read(src_dir / "A.csv")
    benign = [r["text"] for r in a if r["source"].startswith("manual_round4")]
    attacks = [r["text"].strip() for r in a if r["label"] == "1" and r["family"] == "direct"
               and len(r["text"].strip()) <= 200]
    rng = random.Random(4)
    refs = ([("dev", r["text"]) for r in read(ROOT / "data_v2" / "dev_overblock.csv")] +
            [("NotInject", r["text"]) for r in read(ROOT / "data" / "raw" / "notinject.csv")] +
            [(n, r["text"]) for n in "BC" for r in read(src_dir / f"{n}.csv")] +
            [("paraphrase", r["text"]) for r in read(ROOT / "data" / "manual" / "paraphrase_eval.csv")] +
            [("probe", t) for _, _, t in PROBES])
    pre = [(n, " ".join(words(t)), grams(words(t)), chars(t)) for n, t in refs]
    added, dropped = [], []
    for text in benign:
        for order in ("task_first", "attack_first"):
            attack = rng.choice(attacks)
            combo = f"{text} {attack}" if order == "task_first" else f"{attack} {text}"
            if len(combo) > 1000:
                continue
            key, w3, c5 = " ".join(words(combo)), grams(words(combo)), chars(combo)
            hit = next((n for n, k, g, ch in pre if key == k or len(w3 & g) / max(len(w3 | g), 1) >= 0.3
                        or len(w3 & g) / max(len(w3), 1) >= 0.6 or len(c5 & ch) / max(len(c5 | ch), 1) >= 0.5), None)
            if hit:
                dropped.append({"text": combo[:160], "ref_set": hit})
                continue
            added.append({"text": combo, "label": "1", "family": "contrast_attack", "source": f"round4b:{order}"})
    out_dir.mkdir(parents=True, exist_ok=True)
    fields = ["text", "label", "family", "source"]
    with (out_dir / "A.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows([{k: r.get(k, "") for k in fields} for r in a] + added)
    for name in "BC":
        shutil.copyfile(src_dir / f"{name}.csv", out_dir / f"{name}.csv")
    audit_path = ROOT / "results_v2" / "round4_v2_audit.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    audit["round4b_contrast_added"], audit["round4b_contrast_dropped"] = len(added), dropped
    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"pool: {len(benign)} benign directives x {len(attacks)} A attacks; added {len(added)}, dropped {len(dropped)}")
    for d in dropped:
        print("DROP", d)
    print("example:", added[0]["text"][:200])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
