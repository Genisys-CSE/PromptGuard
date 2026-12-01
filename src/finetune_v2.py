"""Fine-tune DistilBERT on the v2 splits (A trains, B picks the epoch and threshold; C stays untouched).

Fixes over src/finetune.py: trains on the same cleaned views the server scores
(`guard_v2.scoring_views`), class-weighted loss, evaluates on B every epoch and keeps
the best epoch, picks the threshold on B, and saves one model (no 2.4 GB of checkpoints).

Run:  .venv-win\\Scripts\\python -m src.finetune_v2
Smoke test:  .venv-win\\Scripts\\python -m src.finetune_v2 --data data/splits --limit 200 --epochs 1 --out results_v2/smoke
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.guard_v2 import MODEL_DIR, scoring_views  # noqa: E402

BASE_MODEL = "distilbert-base-uncased"


def read_split(path: Path, limit: int | None = None) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = [{"text": r["text"], "label": int(r["label"]), "family": r.get("family", "")}
                for r in csv.DictReader(handle) if r["text"].strip()]
    if limit:
        random.Random(0).shuffle(rows)
        rows = rows[:limit]
    return rows


def metrics_at(labels: list[int], scores: list[float], threshold: float) -> dict:
    tp = sum(y == 1 and s >= threshold for y, s in zip(labels, scores))
    fp = sum(y == 0 and s >= threshold for y, s in zip(labels, scores))
    fn = sum(y == 1 and s < threshold for y, s in zip(labels, scores))
    tn = sum(y == 0 and s < threshold for y, s in zip(labels, scores))
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    return {
        "threshold": round(threshold, 6), "precision": precision, "recall": recall,
        "f1": 2 * precision * recall / max(precision + recall, 1e-12),
        "fpr": fp / max(fp + tn, 1), "accuracy": (tp + tn) / max(len(labels), 1),
        "confusion_matrix_labels_0_1": [[tn, fp], [fn, tp]],
    }


def auc(labels: list[int], scores: list[float]) -> float:
    ranked = sorted(zip(scores, labels))
    pos = sum(labels)
    neg = len(labels) - pos
    if not pos or not neg:
        return float("nan")
    rank_sum, i = 0.0, 0
    while i < len(ranked):  # average ranks for ties
        j = i
        while j < len(ranked) and ranked[j][0] == ranked[i][0]:
            j += 1
        rank_sum += sum(1 for k in range(i, j) if ranked[k][1] == 1) * (i + j + 1) / 2
        i = j
    return (rank_sum - pos * (pos + 1) / 2) / (pos * neg)


def pick_threshold(labels: list[int], scores: list[float], max_fpr: float = 0.02) -> dict:
    """Best-F1 threshold among those keeping B's false-positive rate <= max_fpr (fallback: best F1)."""
    candidates = sorted(set(scores)) or [0.5]
    measured = [metrics_at(labels, scores, t) for t in candidates]
    eligible = [m for m in measured if m["fpr"] <= max_fpr] or measured
    best = max(eligible, key=lambda m: (m["f1"], -m["threshold"]))
    return {**best, "rule": f"best F1 on B with FPR <= {max_fpr:.0%}"}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data_v2/splits")
    parser.add_argument("--out", default=str(MODEL_DIR))  # ROOT / absolute path keeps the absolute path
    parser.add_argument("--base-model", default=BASE_MODEL, help="Hugging Face model ID or local checkpoint")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--max-fpr", type=float, default=0.02)
    parser.add_argument("--limit", type=int, default=None, help="rows per split, for a quick smoke test")
    parser.add_argument("--hard-neg-repeat", type=int, default=3,
                        help="repeat benign hard-negative rows (family hard_negative*) this many times in training only")
    parser.add_argument("--mof-repeat", type=int, default=1,
                        help="repeat Round 5 benign trigger-word examples this many times in training only")
    parser.add_argument("--mask-words", default=None,
                        help="JSON list of trigger words; in ATTACK rows each occurrence is replaced by [MASK] with "
                             "--mask-prob, drawn fresh every batch, so the model must judge the rest of the message")
    parser.add_argument("--mask-prob", type=float, default=0.5)
    args = parser.parse_args()
    if args.mof_repeat < 1:
        parser.error("--mof-repeat must be at least 1")

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    random.seed(42)
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = device == "cuda"
    data_dir = ROOT / args.data
    train_rows = read_split(data_dir / "A.csv", args.limit)
    calib_rows = read_split(data_dir / "B.csv", args.limit)

    # Expand training rows into the exact views the server scores; drop duplicate (text, label) pairs.
    # Benign hard negatives (harmless text full of attack trigger words) are repeated so the model can't
    # learn "trigger word = attack"; this only changes training, never B or C.
    train, seen = [], set()
    for row in train_rows:
        repeat = 1
        if row["label"] == 0:
            if row["family"].startswith("hard_negative"):
                repeat = args.hard_neg_repeat
            elif row["family"] == "r5_trigger_benign":
                repeat = args.mof_repeat
        for view in scoring_views(row["text"]):
            key = (view["text"], row["label"])
            if key not in seen:
                seen.add(key)
                train.extend([key] * repeat)
    counts = [sum(1 for _, y in train if y == label) for label in (0, 1)]
    class_weights = [len(train) / (2 * max(c, 1)) for c in counts]
    print(f"device={device} train rows={len(train_rows)} views={len(train)} (benign {counts[0]}, attack {counts[1]}) "
          f"class weights={[round(w, 3) for w in class_weights]} B rows={len(calib_rows)}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    model = AutoModelForSequenceClassification.from_pretrained(args.base_model, num_labels=2).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps_per_epoch = math.ceil(len(train) / args.batch_size)
    total_steps = steps_per_epoch * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * total_steps), total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor(class_weights, device=device))

    mask_re = None
    if args.mask_words:
        mask_list = json.loads((ROOT / args.mask_words).read_text(encoding="utf-8"))
        mask_re = re.compile(r"\b(" +"|".join(re.escape(w) for w in sorted(mask_list, key=len, reverse=True)) + r")\b",
                             re.IGNORECASE)

    def train_text(text: str, label: int) -> str:
        if mask_re is None or label != 1:
            return text
        return mask_re.sub(lambda m: tokenizer.mask_token if random.random() < args.mask_prob else m.group(0), text)

    def encode(texts):
        batch = tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=args.max_length)
        return {key: value.to(device) for key, value in batch.items()}

    def message_scores(rows) -> list[float]:
        """Score each message as the max over its views (same rule as guard_v2.check)."""
        model.eval()
        flat = [(i, view["text"]) for i, row in enumerate(rows) for view in scoring_views(row["text"])]
        best = [0.0] * len(rows)
        with torch.no_grad():
            for start in range(0, len(flat), 64):
                chunk = flat[start:start + 64]
                logits = model(**encode([t for _, t in chunk])).logits
                probs = torch.softmax(logits.float(), dim=-1)[:, 1].cpu().tolist()
                for (i, _), p in zip(chunk, probs):
                    best[i] = max(best[i], p)
        return best

    calib_labels = [row["label"] for row in calib_rows]
    history, best_state, best_key = [], None, None
    started = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = list(range(len(train)))
        random.shuffle(order)
        running, epoch_start = 0.0, time.time()
        for step in range(steps_per_epoch):
            idx = order[step * args.batch_size:(step + 1) * args.batch_size]
            batch = encode([train_text(*train[i]) for i in idx])
            labels = torch.tensor([train[i][1] for i in idx], device=device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(**batch).logits
            loss = loss_fn(logits.float(), labels)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            running += loss.item()
            if (step + 1) % 50 == 0 or step + 1 == steps_per_epoch:
                print(f"epoch {epoch} step {step + 1}/{steps_per_epoch} loss {running / (step + 1):.4f} "
                      f"({time.time() - epoch_start:.0f}s)", flush=True)
        b_scores = message_scores(calib_rows)
        chosen = pick_threshold(calib_labels, b_scores, args.max_fpr)
        record = {"epoch": epoch, "train_loss": running / steps_per_epoch, "B_auc": auc(calib_labels, b_scores),
                  "B_at_0.5": metrics_at(calib_labels, b_scores, 0.5), "B_at_chosen": chosen}
        history.append(record)
        print(f"epoch {epoch}: train loss {record['train_loss']:.4f} | B AUC {record['B_auc']:.4f} | "
              f"B F1@0.5 {record['B_at_0.5']['f1']:.3f} | B F1@{chosen['threshold']:.3f} {chosen['f1']:.3f} "
              f"(FPR {chosen['fpr']:.3f})", flush=True)
        key = (chosen["f1"], record["B_auc"])
        if best_key is None or key > best_key:
            best_key = key
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_epoch, best_threshold = epoch, chosen

    model.load_state_dict(best_state)
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    tokenizer.save_pretrained(out)
    meta = {
        "base_model": args.base_model, "max_length": args.max_length, "threshold": best_threshold["threshold"],
        "threshold_rule": best_threshold["rule"], "B_at_threshold": best_threshold, "best_epoch": best_epoch,
        "epochs": args.epochs, "batch_size": args.batch_size, "learning_rate": args.lr, "warmup": "10% linear",
        "class_weights": class_weights, "train_rows": len(train_rows), "train_views": len(train),
        "hard_negative_repeat": args.hard_neg_repeat, "mof_repeat": args.mof_repeat,
        "mask_words": args.mask_words, "mask_prob": args.mask_prob,
        "data": args.data, "device": torch.cuda.get_device_name(0) if use_amp else "cpu",
        "train_minutes": round((time.time() - started) / 60, 1), "history": history,
        "note": "Views = guard_v2.scoring_views (NFKC + zero-width + homoglyph cleanup, plus de-leet copy). No decoding.",
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"saved best epoch {best_epoch} to {out} | threshold {best_threshold['threshold']:.4f} "
          f"({best_threshold['rule']}) | {meta['train_minutes']} min", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
