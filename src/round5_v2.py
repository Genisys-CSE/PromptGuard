"""Build the bilingual Round 5 training and development sets."""

from __future__ import annotations

import csv
import json
import random
import shutil
from collections import Counter, defaultdict

from src.evaluate_v2 import PROBES
from src.guard_v2 import INPUT_LIMIT, RESULTS_V2, ROOT
from src.normalise import normalise
from src.round4_v2 import chars, grams, read, words

DATA = ROOT / "data_v2"
ROUND5 = DATA / "round5"
SPLITS = DATA / "splits_round5"
DEV = DATA / "dev_overblock_round5.csv"
TRAIN_FIELDS = ("text", "label", "family", "source")
DEV_FIELDS = ("text", "label", "group", "language")


def key(text: str) -> str:
    return " ".join(normalise(text).casefold().split())


class OverlapIndex:
    """Find overlaps using the v2 exact, word-trigram and char-5-gram rules."""

    def __init__(self):
        self.exact = {}
        self.word_counts = []
        self.char_counts = []
        self.groups = []
        self.word_postings = defaultdict(list)
        self.char_postings = defaultdict(list)

    def add(self, group: str, text: str):
        row = len(self.groups)
        self.groups.append(group)
        self.exact.setdefault(key(text), group)
        for features, counts, postings in (
            (grams(words(text)), self.word_counts, self.word_postings),
            (chars(text), self.char_counts, self.char_postings),
        ):
            counts.append(len(features))
            for feature in features:
                postings[feature].append(row)

    def match(self, text: str) -> str | None:
        exact = self.exact.get(key(text))
        if exact is not None:
            return exact
        word_grams = grams(words(text))
        word_hits = Counter(row for gram in word_grams for row in self.word_postings.get(gram, ()))
        for row, count in word_hits.items():
            if 10 * count >= 3 * (len(word_grams) + self.word_counts[row] - count) or 5 * count >= 3 * len(word_grams):
                return self.groups[row]
        char_grams = chars(text)
        char_hits = Counter(row for gram in char_grams for row in self.char_postings.get(gram, ()))
        for row, count in char_hits.items():
            if 2 * count >= len(char_grams) + self.char_counts[row] - count:
                return self.groups[row]
        return None


def load_json(name: str):
    return json.loads((ROUND5 / name).read_text(encoding="utf-8"))


def write_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    previous = DATA / "splits_round4b"
    a = read(previous / "A.csv")
    en_dev = [{**row, "language": "en"} for row in read(DATA / "dev_overblock.csv")]
    translations = load_json("translated_zh.json")
    benign_zh = load_json("zh_benign.json")

    held_out = OverlapIndex()
    for group, path in (
        ("B", previous / "B.csv"),
        ("C", previous / "C.csv"),
        ("NotInject", ROOT / "data" / "raw" / "notinject.csv"),
        ("paraphrases", ROOT / "data" / "manual" / "paraphrase_eval.csv"),
    ):
        for row in read(path):
            held_out.add(group, row["text"])
    for _, _, text in PROBES:
        held_out.add("probes", text)
    for row in en_dev:
        held_out.add("dev_en", row["text"])

    # Vet new development rows against existing A as well as the held-out sets.
    existing = OverlapIndex()
    for row in a:
        existing.add("previous_A", row["text"])
    dev = en_dev.copy()
    dev_dropped = Counter()
    for text in translations["dev_attacks"]:
        hit = held_out.match(text) or existing.match(text)
        if hit:
            dev_dropped[f"zh_attack:{hit}"] += 1
            continue
        dev.append({"text": text, "label": "1", "group": "translated", "language": "zh"})
    for row in dev[len(en_dev):]:
        held_out.add("dev_zh", row["text"])

    chosen_dev = set()
    for source, texts in benign_zh.items():
        shuffled = list(texts)
        random.Random(f"round5-dev:{source}").shuffle(shuffled)
        kept = 0
        for text in shuffled:
            hit = held_out.match(text) or existing.match(text)
            if hit:
                dev_dropped[f"{source}:{hit}"] += 1
                continue
            chosen_dev.add(key(text))
            dev.append({"text": text, "label": "0", "group": source, "language": "zh"})
            held_out.add("dev_zh", text)
            kept += 1
            if kept == 60:
                break
        if kept != 60:
            raise ValueError(f"Only {kept} clean development rows from {source}")

    seen = {key(row["text"]) for row in a}
    del existing
    added = Counter()
    dropped = Counter()
    for family, source, label, texts in [
        ("r5_zh_attack", "translation_of_A", "1", translations["train_attacks"]),
        ("r5_trigger_benign", "mof_generated", "0", load_json("mof_benign_dedup.json")),
        *(("r5_zh_benign", source, "0", texts) for source, texts in benign_zh.items()),
    ]:
        for text in texts:
            row_key = key(text)
            if not row_key or len(text) > INPUT_LIMIT:
                dropped[f"{source}:length"] += 1
                continue
            if row_key in chosen_dev:
                dropped[f"{source}:dev_zh"] += 1
                continue
            hit = held_out.match(text)
            if hit or row_key in seen:
                dropped[f"{source}:{hit or 'training_duplicate'}"] += 1
                continue
            seen.add(row_key)
            a.append({"text": text, "label": label, "family": family, "source": source})
            added[source] += 1

    SPLITS.mkdir(parents=True, exist_ok=True)
    write_csv(SPLITS / "A.csv", TRAIN_FIELDS, a)
    write_csv(DEV, DEV_FIELDS, dev)
    for split in ("B.csv", "C.csv"):
        shutil.copyfile(previous / split, SPLITS / split)
    audit = {
        "A_rows": len(a),
        "A_added_by_source": added,
        "A_dropped_by_source_and_reason": dropped,
        "dev_rows_by_language_and_label": Counter(f"{row['language']}:{row['label']}" for row in dev),
        "dev_dropped_by_source_and_reason": dev_dropped,
        "B_and_C": "copied from Round 4b",
    }
    report = json.dumps(audit, indent=2)
    (RESULTS_V2 / "round5_data_audit.json").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
