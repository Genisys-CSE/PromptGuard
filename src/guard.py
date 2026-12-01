"""Single inference entry point shared by CLI and Flask demo."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from src.candidates import candidate_layers
from src.features import fusion_features
from src.normalise import deleet_candidate, normalise


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
INPUT_LIMIT = 1000
DECODER_DEPTH = 3
DECODER_MAX_LENGTH = 20_000

_tfidf = None
_fusion = None
_encoder = None
_tokenizer = None


def _load_tfidf():
    global _tfidf
    if _tfidf is not None:
        return _tfidf
    artifact = RESULTS / "tfidf.joblib"
    json_artifact = RESULTS / "tfidf.json"
    if artifact.exists():
        try:
            from joblib import load
            _tfidf = load(artifact)
            return _tfidf
        except Exception:
            pass
    if json_artifact.exists():
        try:
            from src.simple_ml import SimpleTfidfLogisticRegression
            _tfidf = {"simple": SimpleTfidfLogisticRegression.from_state(json.loads(json_artifact.read_text(encoding="utf-8")))}
        except Exception:
            return None
    return _tfidf


def _load_fusion():
    global _fusion, _encoder, _tokenizer
    if _fusion is not None:
        return _fusion
    artifact = RESULTS / "fusion.joblib"
    model_dir = RESULTS / "encoder"
    if not artifact.exists() or not model_dir.exists():
        return None
    try:
        import torch
        from joblib import load
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        _fusion = load(artifact)
        _encoder = AutoModelForSequenceClassification.from_pretrained(model_dir).distilbert
        _tokenizer = AutoTokenizer.from_pretrained(model_dir)
        _encoder.eval()
        _encoder.to("cuda" if torch.cuda.is_available() else "cpu")
    except Exception:
        _fusion = _encoder = _tokenizer = None
        return None
    return _fusion


def _embedding(text: str):
    import torch
    device = next(_encoder.parameters()).device
    batch = _tokenizer(text, return_tensors="pt", truncation=True, max_length=256)
    batch = {key: value.to(device) for key, value in batch.items()}
    with torch.no_grad():
        hidden = _encoder(**batch).last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
    return pooled[0].detach().cpu().numpy()


def _candidate_texts(raw: str) -> tuple[str, str, list[dict]]:
    return candidate_layers(raw, max_depth=DECODER_DEPTH, max_len=DECODER_MAX_LENGTH)


def check(text: str, threshold: float | None = None) -> dict:
    """Score all normalized/de-leet decode layers and return an auditable decision."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    caller_threshold = threshold
    threshold = float(threshold if threshold is not None else 0.5)
    if len(text) > INPUT_LIMIT:
        normalised = normalise(text)
        return {
            "blocked": True, "score": 1.0, "threshold": threshold, "depth": 0,
            "layers": [{"candidate": "normalised", "layer": 0, "text": normalised[:2000], "depth": 0}],
            "normalised": normalised, "de_leet_candidate": deleet_candidate(normalised),
            "mode": "input-cap-policy", "reasons": [f"input exceeds {INPUT_LIMIT} characters"],
        }
    normalised, de_leet, candidates = _candidate_texts(text)
    max_depth = max((entry["depth"] for entry in candidates), default=0)
    public_layers = [
        {"candidate": item["candidate"], "layer": item["layer"], "text": item["text"][:2000], "depth": item["depth"]}
        for item in candidates
    ]

    fusion = _load_fusion()
    if caller_threshold is None and fusion is not None:
        threshold = float(fusion.get("threshold", 0.5))
    tfidf = None if fusion is not None else _load_tfidf()
    mode = "fusion" if fusion is not None else "tfidf" if tfidf is not None else "preprocess-only"
    scored = []
    for item in candidates:
        try:
            if fusion is not None:
                vector = fusion_features(_embedding(item["text"]), item["depth"], item["text"]).reshape(1, -1)
                probability = float(fusion["classifier"].predict_proba(vector)[0][1])
            elif tfidf is not None:
                if "simple" in tfidf:
                    probability = float(tfidf["simple"].predict_proba_text(item["text"]))
                else:
                    vector = tfidf["vectorizer"].transform([item["text"]])
                    probability = float(tfidf["classifier"].predict_proba(vector)[0][1])
            else:
                probability = None
            if probability is not None:
                scored.append(probability)
        except Exception:
            probability = None
    if mode == "fusion" and not scored:
        mode = "preprocess-only"
        tfidf = _load_tfidf()
        if tfidf is not None:
            mode = "tfidf"
            for item in candidates:
                try:
                    if "simple" in tfidf:
                        scored.append(float(tfidf["simple"].predict_proba_text(item["text"])))
                    else:
                        vector = tfidf["vectorizer"].transform([item["text"]])
                        scored.append(float(tfidf["classifier"].predict_proba(vector)[0][1]))
                except Exception:
                    pass
    score = max(scored) if scored else None
    blocked = bool(score is not None and score >= threshold)
    reasons = [f"maximum candidate score >= threshold ({threshold:.2f})"] if blocked else []
    if max_depth:
        reasons.append(f"decoded depth {max_depth}")
    return {
        "blocked": blocked, "score": round(score, 6) if score is not None else None,
        "threshold": threshold, "depth": max_depth, "layers": public_layers,
        "normalised": normalised, "de_leet_candidate": de_leet, "mode": mode, "reasons": reasons,
    }


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        print('Usage: python -m src.guard "text to inspect"', file=sys.stderr)
        return 2
    print(json.dumps(check(" ".join(argv)), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
