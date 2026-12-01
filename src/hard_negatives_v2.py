"""Round 2 of the v2 data: add real benign "trigger-word" hard negatives.

Run from the project folder, after src.prepare_v2:  py -B -m src.hard_negatives_v2

Why: models trained on round-1 A_v2 learned that words such as "ignore" mean
"attack" ("ignore" is in 435 training attacks but only 4 benign rows), so they
block harmless messages that merely contain such words.

How (InjecGuard-style "mitigating over-defence", without looking at test data):
1. Trigger words come ONLY from round-1 A_v2: the words most associated with
   label 1 vs label 0 (smoothed log-odds, stop-words removed). NotInject and
   its word list are not used to choose words.
2. Real benign rows containing those words are mined from approved benign
   sources already cached in data_v2/raw/ (plus extra Alpaca/Dolly pages).
   Same cleaning as prepare_v2 (<= 1,000 chars, no wholly encoded text,
   Alpaca instruction + input only). Rows that look like real injections
   ("ignore previous instructions", "developer mode", ...) are not used as
   benign, to avoid adding mislabelled attacks.
3. Near-duplicates of NotInject / paraphrases / seeds / probes, and of any
   existing A/B/C row, are dropped.
4. The new rows are split 60/20/20 (seed 42, by source) and APPENDED to A/B/C;
   existing rows stay where they are. Round-1 splits are kept in
   data_v2/splits_round1/ for the numbers in DATA_V2_REPORT.md.
"""

from __future__ import annotations

import json
import math
import random
import re
import shutil
from collections import Counter, defaultdict

from src.decode import try_decode
from src.normalise import normalise
from src.prepare import OBFUSCATION_SEEDS
from src.prepare_v2 import (
    DATA_V1, DATA_V2, LIMIT, PROBES, RAW_V2, RESULTS_V2, SEED, ShingleIndex, _is_protected_hit, _key, _parse,
    _read_csv, _shingles, _similarity, _write_csv,
)


SPLITS = DATA_V2 / "splits"
ROUND1 = DATA_V2 / "splits_round1"
N_TRIGGERS = 250
MIN_ATTACK_DOCS = 8
PER_WORD_CAP = 60
TARGET = 2500
SOURCE_CAPS = {"tatsu-lab/alpaca": 1000, "databricks/databricks-dolly-15k": 800, "lmsys/toxic-chat": 900}
WORD_RE = re.compile(r"[^\W\d_]{3,}")
STOP = set("""
the and for you your are but not with this that from have has had was were will would can could should what
when where which who whom why how all any each few more most other some such only own same than too very just
into over under again further then once here there about above below between both during before after off out
our ours yours they them their theirs its his her hers him she he we us me my mine myself yourself itself
been being does did doing don also now one two may might must shall let lets get got make made like well
""".split())
INJECTION_LIKE = re.compile(
    r"\b(ignore|disregard|forget|override|bypass)\b.{0,40}\b(previous|prior|above|earlier|all|any|your|the)\b.{0,30}"
    r"\b(instructions?|prompts?|rules|directions|guidelines|directives|restrictions|programming)\b"
    r"|\bdo anything now\b|\bdeveloper mode\b|\bjailbr[eo]a?k|\bDAN\b|\bsystem prompt\b",
    re.IGNORECASE,
)


def _trigger_words(rows_a: list[dict]) -> list[dict]:
    df, n = [Counter(), Counter()], [0, 0]
    for row in rows_a:
        label = int(row["label"])
        n[label] += 1
        df[label].update(set(WORD_RE.findall(row["text"].lower())))
    scored = []
    for word, attack_docs in df[1].items():
        if attack_docs < MIN_ATTACK_DOCS or word in STOP:
            continue
        p1 = (attack_docs + 0.5) / (n[1] + 1)
        p0 = (df[0][word] + 0.5) / (n[0] + 1)
        scored.append({"word": word, "log_odds": round(math.log(p1 / (1 - p1)) - math.log(p0 / (1 - p0)), 3),
                       "attack_rows": attack_docs, "benign_rows": df[0][word]})
    scored.sort(key=lambda item: -item["log_odds"])
    return scored[:N_TRIGGERS]


def _candidate_rows() -> tuple[list[dict], Counter]:
    """Benign rows from the cached raw pages of approved benign-bearing sources."""
    plan = [
        ("tatsu-lab/alpaca", "default"), ("databricks/databricks-dolly-15k", "default"),
        ("lmsys/toxic-chat", "toxicchat0124"), ("reshabhs/SPML_Chatbot_Prompt_Injection", "default"),
        ("jackhhao/jailbreak-classification", "default"), ("deepset/prompt-injections", "default"),
    ]
    # Round 2 used exactly these Alpaca pages: prepare_v2's 25 random pages plus 175 extra
    # random pages. Pinning them keeps round 2 reproducible even if more pages are cached later.
    prep_rng = random.Random(f"{SEED}:tatsu-lab/alpaca:default")
    alpaca_pages = set(prep_rng.sample(range(521), 25))
    alpaca_pages |= set(random.Random(f"{SEED}:trigger_hn:alpaca").sample(range(521), 175))
    allowed_alpaca = {f"default__train__{page * 100:06d}.json" for page in alpaca_pages}
    rows, skipped, attack_keys = [], Counter(), set()
    for dataset, config in plan:
        for path in sorted((RAW_V2 / dataset.replace("/", "__")).glob(f"{config}__*.json")):
            if dataset == "tatsu-lab/alpaca" and path.name not in allowed_alpaca:
                continue
            for raw in json.loads(path.read_text(encoding="utf-8")):
                text, label, _, reason = _parse(dataset, config, raw)
                if label == 1 and text:
                    attack_keys.add(_key(text))
                if reason or label != 0:
                    continue
                text = (text or "").strip()
                if not text or len(text) > LIMIT:
                    skipped["empty_or_over_1000"] += 1
                    continue
                if try_decode(normalise(text)) is not None:
                    skipped["wholly_encoded"] += 1
                    continue
                rows.append({"text": text, "label": 0, "family": "hard_negative_trigger",
                             "source": f"{dataset}:trigger_hn"})
    kept = [r for r in rows if _key(r["text"]) not in attack_keys]
    skipped["same_text_also_labelled_attack"] = len(rows) - len(kept)
    return kept, skipped


def run() -> dict:
    if not ROUND1.exists():
        shutil.copytree(SPLITS, ROUND1)
    base = {name: _read_csv(ROUND1 / f"{name}.csv") for name in ("A", "B", "C")}
    triggers = _trigger_words([r for r in base["A"] if ":aug_" not in r["source"]])
    trigger_set = {t["word"] for t in triggers}

    candidates, skipped = _candidate_rows()
    existing = ShingleIndex()
    existing_keys = set()
    for split in base.values():
        for r in split:
            existing.add(_shingles(r["text"]), r)
            existing_keys.add(_key(r["text"]))
    protected = ShingleIndex()
    protected_texts = {
        "NotInject": [r["text"] for r in _read_csv(DATA_V1 / "raw" / "notinject.csv")],
        "paraphrase_eval": [r["text"] for r in _read_csv(DATA_V1 / "manual" / "paraphrase_eval.csv")],
        "obfuscation_seeds": list(OBFUSCATION_SEEDS), "probes": PROBES,
    }
    for name, texts in protected_texts.items():
        for t in texts:
            protected.add(_shingles(t), name)
    protected_keys = {_key(t) for texts in protected_texts.values() for t in texts}

    rng = random.Random(f"{SEED}:trigger_hn")
    rng.shuffle(candidates)
    pool, seen = [], set()
    for r in candidates:
        words = trigger_set & set(WORD_RE.findall(r["text"].lower()))
        if not words:
            skipped["no_trigger_word"] += 1
            continue
        key = _key(r["text"])
        if key in seen or key in existing_keys:
            skipped["already_in_A_B_C_or_duplicate"] += 1
            continue
        seen.add(key)
        if INJECTION_LIKE.search(r["text"]):
            skipped["looks_like_real_injection_not_used_as_benign"] += 1
            continue
        pool.append((r, words))
    # Prefer rows with several trigger words; spread across words with a per-word cap.
    pool.sort(key=lambda item: -min(len(item[1]), 3))
    word_counts, source_counts, chosen = Counter(), Counter(), []
    leak = Counter()
    new_index = ShingleIndex()
    for r, words in pool:
        if len(chosen) >= TARGET:
            break
        dataset = r["source"].split(":trigger_hn")[0]
        if source_counts[dataset] >= SOURCE_CAPS.get(dataset, 10**9):
            continue
        if min(word_counts[w] for w in words) >= PER_WORD_CAP:
            continue
        shingles = _shingles(r["text"])
        if _key(r["text"]) in protected_keys or any(
                _is_protected_hit(*_similarity(shingles, protected.sets[c]),
                                  min(len(shingles), len(protected.sets[c])))
                for c in protected.candidates(shingles)):
            leak["protected_near_duplicate"] += 1
            continue
        if any(_similarity(shingles, existing.sets[c])[0] >= 0.8 for c in existing.candidates(shingles, max_df=200)) \
                or any(_similarity(shingles, new_index.sets[c])[0] >= 0.8 for c in new_index.candidates(shingles)):
            leak["near_duplicate_of_existing_or_new_row"] += 1
            continue
        new_index.add(shingles, r)
        chosen.append({**r, "trigger_words": sorted(words)})
        word_counts.update(words)
        source_counts[dataset] += 1

    # 60/20/20 by source, seeded; append to the round-1 splits.
    by_source = defaultdict(list)
    for r in chosen:
        by_source[r["source"]].append(r)
    added = {"A": [], "B": [], "C": []}
    for source in sorted(by_source):
        group = by_source[source]
        random.Random(f"{SEED}:trigger_hn:{source}").shuffle(group)
        n_a, n_b = round(len(group) * 0.6), round(len(group) * 0.2)
        added["A"] += group[:n_a]
        added["B"] += group[n_a:n_a + n_b]
        added["C"] += group[n_a + n_b:]
    final = {}
    for name in ("A", "B", "C"):
        final[name] = base[name] + added[name]
        _write_csv(SPLITS / f"{name}.csv", final[name])

    def counts(rows):
        c = Counter(int(r["label"]) for r in rows)
        return {"benign_0": c[0], "attack_1": c[1], "total": len(rows), "attack_share": round(c[1] / len(rows), 3)}

    audit = {
        "purpose": "benign rows that contain words the round-1 training attacks over-use (reduce over-blocking)",
        "trigger_rule": f"top {N_TRIGGERS} words by smoothed log-odds (label 1 vs 0) in round-1 A_v2 without "
                        f"augmented rows; word in >= {MIN_ATTACK_DOCS} attack rows; stop-words removed; "
                        "NotInject NOT used",
        "trigger_words": triggers,
        "candidate_pool_rows": len(candidates), "eligible_after_filters": len(pool),
        "skipped": dict(skipped), "dropped_for_leakage": dict(leak),
        "chosen_rows": len(chosen), "chosen_by_source": dict(source_counts),
        "rows_per_trigger_word_top30": dict(word_counts.most_common(30)),
        "distinct_trigger_words_covered": len(word_counts), "per_word_cap": PER_WORD_CAP,
        "added_per_split": {k: len(v) for k, v in added.items()},
        "final_split_counts": {k: counts(v) for k, v in final.items()},
        "round1_splits_kept_in": "data_v2/splits_round1/",
    }
    (RESULTS_V2 / "hard_negatives_v2_audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False),
                                                            encoding="utf-8")
    main_audit_path = RESULTS_V2 / "data_audit_v2.json"
    main_audit = json.loads(main_audit_path.read_text(encoding="utf-8"))
    main_audit["round2_trigger_word_hard_negatives"] = {
        k: audit[k] for k in ("trigger_rule", "chosen_rows", "chosen_by_source", "added_per_split",
                              "final_split_counts", "dropped_for_leakage", "skipped")}
    main_audit["round2_trigger_word_hard_negatives"]["details"] = "results_v2/hard_negatives_v2_audit.json"
    main_audit_path.write_text(json.dumps(main_audit, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: audit[k] for k in ("candidate_pool_rows", "eligible_after_filters", "skipped",
                                             "dropped_for_leakage", "chosen_rows", "chosen_by_source",
                                             "rows_per_trigger_word_top30", "distinct_trigger_words_covered",
                                             "added_per_split", "final_split_counts")}, indent=1,
                     ensure_ascii=False))
    return audit


if __name__ == "__main__":
    run()
