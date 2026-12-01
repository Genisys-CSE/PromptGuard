"""Fine-tune DistilBERT on split A; requires a CUDA GPU for this project run."""

from __future__ import annotations

import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
MODEL_NAME = "distilbert-base-uncased"


def _status(payload: dict) -> dict:
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "finetune_status.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return payload


def run() -> dict:
    try:
        import torch
    except ImportError as exc:
        return _status({"status": "not_run", "reason": f"PyTorch is not installed: {exc}"})
    if not torch.cuda.is_available():
        return _status({"status": "not_run", "reason": "no CUDA GPU in this environment"})
    try:
        from datasets import Dataset
        from transformers import AutoModelForSequenceClassification, AutoTokenizer, Trainer, TrainingArguments
    except ImportError as exc:
        return _status({"status": "not_run", "reason": f"Optional training dependencies are missing: {exc}"})

    split_path = ROOT / "data" / "splits" / "A.csv"
    if not split_path.exists():
        return _status({"status": "not_run", "reason": "Run python -m src.prepare first."})
    with split_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if len({int(row["label"]) for row in rows}) < 2:
        return _status({"status": "not_run", "reason": "Split A does not contain both classes."})

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    dataset = Dataset.from_list([{"text": row["text"], "labels": int(row["label"])} for row in rows])

    def tokenize(batch):
        return tokenizer(batch["text"], truncation=True, max_length=256)

    dataset = dataset.map(tokenize, batched=True)
    dataset = dataset.remove_columns(["text"])
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)
    output_dir = RESULTS / "encoder"
    args = TrainingArguments(
        output_dir=str(RESULTS / "encoder_checkpoints"),
        num_train_epochs=3,
        per_device_train_batch_size=16,
        learning_rate=2e-5,
        warmup_ratio=0.1,
        eval_strategy="no",
        save_strategy="epoch",
        logging_steps=25,
        report_to=[],
        fp16=torch.cuda.is_available(),
    )
    trainer = Trainer(model=model, args=args, train_dataset=dataset, processing_class=tokenizer)
    result = trainer.train()
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    return _status({
        "status": "executed",
        "model": MODEL_NAME,
        "hidden_size": 768,
        "parameters": 66_000_000,
        "train_rows": len(rows),
        "epochs": 3,
        "batch_size": 16,
        "learning_rate": 2e-5,
        "max_length": 256,
        "train_loss": float(result.training_loss),
        "model_path": str(output_dir.relative_to(ROOT)),
    })


if __name__ == "__main__":
    run()
