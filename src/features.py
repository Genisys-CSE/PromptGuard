"""Structural feature helpers for the later semantic-fusion model."""

from __future__ import annotations

import numpy as np


ENCODER_DIM = 768

def structural_features(depth: int, text: str) -> list[float]:
    """Return [original-message decode depth, current layer character length]."""
    if depth < 0:
        raise ValueError("depth must be non-negative")
    return [float(depth), float(len(text))]


def fusion_features(embedding, depth: int, text: str):
    """Concatenate a DistilBERT 768-vector with depth and layer length."""
    vector = np.asarray(embedding, dtype=float).reshape(-1)
    if vector.size != ENCODER_DIM:
        raise ValueError(f"expected a {ENCODER_DIM}-dimensional encoder vector, got {vector.size}")
    return np.concatenate((vector, np.asarray(structural_features(depth, text), dtype=float)))
