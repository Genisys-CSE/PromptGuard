"""Small deterministic TF-IDF + binary logistic-regression fallback.

This keeps the M2 baseline runnable without SciPy/scikit-learn. The standard
scikit-learn pipeline remains the preferred path when that dependency exists.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path


TOKEN_RE = re.compile(r"(?u)\b\w+\b")


def _tokens(text: str) -> list[str]:
    words = TOKEN_RE.findall(text.lower())
    return words + [f"{left} {right}" for left, right in zip(words, words[1:])]


def _sigmoid(value: float) -> float:
    if value >= 0:
        exp_value = math.exp(-min(value, 60.0))
        return 1.0 / (1.0 + exp_value)
    exp_value = math.exp(max(value, -60.0))
    return exp_value / (1.0 + exp_value)


class SimpleTfidfLogisticRegression:
    """L2-normalized unigram/bigram TF-IDF followed by balanced logistic regression."""

    def __init__(self, epochs: int = 180, learning_rate: float = 0.45, l2: float = 0.03):
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.l2 = l2
        self.vocabulary: dict[str, int] = {}
        self.idf: list[float] = []
        self.weights: list[float] = []
        self.bias = 0.0

    def _vectorize(self, text: str) -> dict[int, float]:
        counts = Counter(_tokens(text))
        values = {}
        for token, count in counts.items():
            index = self.vocabulary.get(token)
            if index is not None:
                values[index] = count * self.idf[index]
        norm = math.sqrt(sum(value * value for value in values.values()))
        if norm:
            values = {index: value / norm for index, value in values.items()}
        return values

    def fit(self, texts: list[str], labels: list[int]):
        if len(texts) != len(labels) or not texts:
            raise ValueError("texts and labels must have the same non-zero length")
        if len(set(labels)) != 2:
            raise ValueError("binary logistic regression requires both classes")
        document_frequency = Counter()
        tokenized = []
        for text in texts:
            tokens = _tokens(text)
            tokenized.append(tokens)
            document_frequency.update(set(tokens))
        vocabulary = sorted(document_frequency)
        self.vocabulary = {token: index for index, token in enumerate(vocabulary)}
        n_rows = len(texts)
        self.idf = [math.log((1 + n_rows) / (1 + document_frequency[token])) + 1.0 for token in vocabulary]
        features = [self._vectorize(text) for text in texts]

        counts = Counter(labels)
        class_weights = {label: n_rows / (2.0 * counts[label]) for label in counts}
        self.weights = [0.0] * len(self.vocabulary)
        self.bias = 0.0
        for epoch in range(self.epochs):
            gradient = [self.l2 * weight for weight in self.weights]
            bias_gradient = 0.0
            for row, label in zip(features, labels):
                logit = self.bias + sum(self.weights[index] * value for index, value in row.items())
                error = (_sigmoid(logit) - label) * class_weights[label]
                bias_gradient += error
                for index, value in row.items():
                    gradient[index] += error * value
            rate = self.learning_rate / math.sqrt(1.0 + epoch * 0.04)
            scale = rate / n_rows
            self.weights = [weight - scale * grad for weight, grad in zip(self.weights, gradient)]
            self.bias -= scale * bias_gradient
        return self

    def predict_proba_text(self, text: str) -> float:
        row = self._vectorize(text)
        logit = self.bias + sum(self.weights[index] * value for index, value in row.items())
        return _sigmoid(logit)

    def state(self) -> dict:
        ordered_vocab = [None] * len(self.vocabulary)
        for token, index in self.vocabulary.items():
            ordered_vocab[index] = token
        return {
            "format": "promptguard-simple-tfidf-logreg-v1",
            "epochs": self.epochs,
            "learning_rate": self.learning_rate,
            "l2": self.l2,
            "vocabulary": ordered_vocab,
            "idf": self.idf,
            "weights": self.weights,
            "bias": self.bias,
        }

    @classmethod
    def from_state(cls, state: dict):
        if state.get("format") != "promptguard-simple-tfidf-logreg-v1":
            raise ValueError("unsupported serialized baseline format")
        model = cls(state["epochs"], state["learning_rate"], state["l2"])
        model.vocabulary = {token: index for index, token in enumerate(state["vocabulary"])}
        model.idf = list(state["idf"])
        model.weights = list(state["weights"])
        model.bias = float(state["bias"])
        return model

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(self.state()), encoding="utf-8")
