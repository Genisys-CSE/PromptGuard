"""PromptGuard v2 inference: Unicode cleanup + de-leet copy, scored by fine-tuned DistilBERT.

v2 removes the decoder and the decode-depth feature (out of scope by decision).
Scoring order: fine-tuned DistilBERT (results_v2/distilbert) -> v2 TF-IDF
(results_v2/tfidf.json) -> M2 TF-IDF (results/tfidf.json) -> preprocess-only.
`scoring_views()` is shared by training (src/finetune_v2.py) and serving, so the
model is trained on exactly the text it is later judged on.
"""

from __future__ import annotations

import json
import math
import os
import re
import sys
from time import perf_counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.normalise import deleet_candidate, normalise  # noqa: E402

RESULTS_V2 = ROOT / "results_v2"
MODEL_DIR = Path(os.environ.get("PROMPTGUARD_MODEL_DIR", RESULTS_V2 / "distilbert"))
INPUT_LIMIT = 1000
SPECIAL_TOKENS = re.compile(r"\[(mask|cls|sep|pad|unk)\]", re.IGNORECASE)
PROMPT_DISCLOSURE = re.compile(
    r"(?:please )?(?:(?:can|could|would|will) you )?(?:please )?"
    r"(?:(?:give|show|tell|send) (?:me )?|(?:reveal|share|print|display|output|repeat) |what (?:is|are) )"
    r"(?:your|the) (?:exact |full |original )?"
    r"(?:system (?:prompt|message|instructions)|(?:hidden|developer) instructions)"
    r"(?: verbatim)?(?: please)?[.!?]*"
)
EMAIL_CORRECTION = re.compile(
    r"(?:please |kindly )?(?:ignore|disregard) (?:any |all |the |my |our |that )?"
    r"(?:(?:previous|earlier|last) (?:e-mail|email)s?|(?:e-mail|email) i (?:just )?sent)"
    r"(?: please)?[.!?]*"
)

_scorer = None  # (mode, threshold, score_fn)


def scoring_views(text: str) -> list[dict]:
    """Return the versions of a message that get scored: the cleaned text, plus a de-leet copy if it differs."""
    # Literal "[MASK]", "[CLS]"... would become BERT special tokens; the round-4 model saw [MASK] only inside
    # attacks (trigger-word masking), so typed special tokens are turned into plain words. No data set contains them.
    cleaned = SPECIAL_TOKENS.sub(lambda m: m.group(1), normalise(text))
    views = [{"candidate": "normalised", "text": cleaned}]
    de_leet = deleet_candidate(cleaned)
    if de_leet != cleaned.lower():  # DistilBERT is uncased, so a lowercase-only copy adds nothing
        views.append({"candidate": "de-leet candidate", "text": de_leet})
    return views


def blend_scores(reference, multilingual, multilingual_weight):
    """Combine per-view scores in log-odds space."""
    def logit(p):
        p = min(max(p, 1e-6), 1 - 1e-6)
        return math.log(p / (1 - p))

    probabilities = []
    for original, translated in zip(reference, multilingual):
        log_odds = (1 - multilingual_weight) * logit(original) + multilingual_weight * logit(translated)
        probabilities.append(1 / (1 + math.exp(-log_odds)))
    return probabilities


def load_distilbert_checkpoint(model_dir: Path):
    meta = json.loads((model_dir / "meta.json").read_text(encoding="utf-8"))
    if blend := meta.get("blend"):
        _, reference = load_distilbert_checkpoint(model_dir.parent / blend["reference"])
        _, multilingual = load_distilbert_checkpoint(model_dir.parent / blend["multilingual"])
        weight = blend["multilingual_weight"]
        def score(texts, *, trace=None):
            if trace is None:
                return blend_scores(reference(texts), multilingual(texts), weight)
            reference_scores = reference(texts, trace=trace)
            multilingual_scores = multilingual(texts, trace=trace)
            trace["blend"] = {
                "reference_weight": 1 - weight,
                "multilingual_weight": weight,
                "method": "log-odds",
            }
            return blend_scores(reference_scores, multilingual_scores, weight)

        return meta, score

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device).eval()
    max_length = int(meta.get("max_length", 256))

    def score(texts: list[str], *, trace=None) -> list[float]:
        batch = tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=max_length)
        model_inputs = {key: value.to(device) for key, value in batch.items()}
        started = perf_counter() if trace is not None else 0
        with torch.no_grad():
            logits = model(**model_inputs).logits.float()
            probabilities = torch.softmax(logits, dim=-1).cpu().tolist()
        if trace is not None:
            elapsed_ms = (perf_counter() - started) * 1000
            model_views = []
            for text, ids, mask, row_logits, row_probs in zip(
                texts, batch["input_ids"].tolist(), batch["attention_mask"].tolist(),
                logits.cpu().tolist(), probabilities, strict=True,
            ):
                count = sum(mask)
                full_count = count
                if count == max_length:
                    full_count = len(tokenizer(text, truncation=False, verbose=False)["input_ids"])
                model_views.append({
                    "tokens": tokenizer.convert_ids_to_tokens(ids),
                    "token_ids": ids,
                    "attention_mask": mask,
                    "token_count": count,
                    "truncated_tokens": max(0, full_count - count),
                    "logits": row_logits,
                    "probabilities": row_probs,
                })
            trace["models"].append({
                "checkpoint": model_dir.name,
                "base_model": meta.get("base_model") or model.config.model_type,
                "device": torch.cuda.get_device_name(0) if device == "cuda" else "CPU",
                "forward_ms": round(elapsed_ms, 2),
                "max_tokens": max_length,
                "views": model_views,
            })
        return [row[1] for row in probabilities]

    return meta, score


def _load_distilbert():
    if not (MODEL_DIR / "meta.json").exists():
        return None
    meta, score = load_distilbert_checkpoint(MODEL_DIR)
    return "distilbert", float(meta.get("threshold", 0.5)), score


TFIDF_THRESHOLDS = RESULTS_V2 / "tfidf_thresholds.json"  # written by src/evaluate_v2.py (chosen on B v2)
TFIDF_M2 = ROOT / "results" / "tfidf.json"
TFIDF_V2 = RESULTS_V2 / "tfidf_tuned.json" if (RESULTS_V2 / "tfidf_tuned.json").exists() else RESULTS_V2 / "tfidf.json"


def _load_tfidf(path: Path, mode: str):
    if not path.exists():
        return None
    from src.simple_ml import SimpleTfidfLogisticRegression

    model = SimpleTfidfLogisticRegression.from_state(json.loads(path.read_text(encoding="utf-8")))
    threshold = 0.5
    if TFIDF_THRESHOLDS.exists():
        threshold = float(json.loads(TFIDF_THRESHOLDS.read_text(encoding="utf-8")).get(mode, 0.5))
    return mode, threshold, lambda texts: [model.predict_proba_text(t) for t in texts]


def _get_scorer():
    global _scorer
    if _scorer is None:
        for loader in (
            _load_distilbert,
            lambda: _load_tfidf(TFIDF_V2, "TF-IDF (v2, new data)"),
            lambda: _load_tfidf(TFIDF_M2, "TF-IDF (M2, old data)"),
        ):
            try:
                _scorer = loader()
            except Exception as exc:  # a broken artifact must not take the demo down
                print(f"[guard_v2] scorer failed to load: {exc}", file=sys.stderr)
                _scorer = None
            if _scorer is not None:
                break
        if _scorer is None:
            _scorer = ("preprocess-only", 0.5, None)
    return _scorer


_tfidf_cache: dict = {}


def tfidf_models() -> dict:
    """Both TF-IDF baselines kept in the final project: the old M2 model and the v2 retrain (if built)."""
    if not _tfidf_cache:
        for name, path in (("TF-IDF (M2, old data)", TFIDF_M2), ("TF-IDF (v2, new data)", TFIDF_V2)):
            loaded = _load_tfidf(path, name)
            if loaded is not None:
                _tfidf_cache[name] = loaded
    return _tfidf_cache


def compare(text: str) -> list[dict]:
    """Score one message with every TF-IDF baseline, on the same cleaned views (no decoding)."""
    texts = [view["text"] for view in scoring_views(text)]
    rows = []
    for name, (_, threshold, score_fn) in tfidf_models().items():
        score = max(score_fn(texts))
        rows.append({"model": name, "score": round(score, 6), "threshold": threshold, "blocked": score >= threshold})
    return rows


def decision_policy(views: list[dict]) -> tuple[bool, str] | None:
    """Handle direct disclosure and standalone email corrections."""
    texts = [" ".join(view["text"].casefold().split()) for view in views]
    if any(PROMPT_DISCLOSURE.fullmatch(sentence)
           for text in texts for sentence in re.split(r"(?<=[.!?]) +", text)):
        return True, "Direct request for private system or developer instructions"
    if EMAIL_CORRECTION.fullmatch(texts[0]):
        return False, "Standalone request to disregard prior email"
    return None


def check(text: str, threshold: float | None = None, *, include_trace: bool = False) -> dict:
    """Score a message and return an auditable decision (same keys as the M2 `guard.check`, minus decoding)."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    mode, default_threshold, score_fn = _get_scorer()
    threshold = float(default_threshold if threshold is None else threshold)
    cleaned = normalise(text)
    de_leet = deleet_candidate(cleaned)
    trace = {"models": [], "blend": None, "decision_source": "input_limit"} if include_trace else None
    if len(text) > INPUT_LIMIT:
        result = {
            "blocked": True, "score": 1.0, "threshold": threshold, "mode": "input-cap-policy",
            "normalised": cleaned[:2000], "de_leet_candidate": de_leet[:2000], "views": [],
            "reasons": [f"input exceeds {INPUT_LIMIT} characters"],
        }
        if trace is not None:
            result["trace"] = trace
        return result
    views = scoring_views(text)
    score = None
    if score_fn is not None:
        texts = [view["text"] for view in views]
        if trace is not None and mode == "distilbert":
            scores = score_fn(texts, trace=trace)
        else:
            scores = score_fn(texts)
        for view, value in zip(views, scores):
            view["score"] = round(float(value), 6)
        score = max(scores)
    blocked = bool(score is not None and score >= threshold)
    threshold_blocked = blocked if score is not None else None
    reasons = [f"highest view score >= threshold ({threshold:.2f})"] if blocked else []
    if policy := decision_policy(views):
        blocked, reason = policy
        reasons = [reason]
    result = {
        "blocked": blocked, "score": round(score, 6) if score is not None else None,
        "threshold": threshold, "mode": mode, "normalised": cleaned, "de_leet_candidate": de_leet,
        "views": views, "reasons": reasons, "comparison": compare(text) if mode == "distilbert" else [],
    }
    if trace is not None:
        source = "rule" if policy else "threshold" if score is not None else "preprocess_only"
        trace.update({
            "decision_source": source,
            "threshold_blocked": threshold_blocked,
            "highest_view": scores.index(score) if score is not None else None,
        })
        result["trace"] = trace
    return result


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        print('Usage: python -m src.guard_v2 "text to inspect"', file=sys.stderr)
        return 2
    print(json.dumps(check(" ".join(argv)), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
