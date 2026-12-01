"""Shared training/serving candidate generation for preprocessing consistency."""

from __future__ import annotations

from src.decode import decode_chain
from src.normalise import deleet_candidate, normalise


def candidate_layers(text: str, max_depth: int = 3, max_len: int = 20_000) -> tuple[str, str, list[dict]]:
    """Return normalised text, its de-leet view, and all bounded decode layers."""
    normalized = normalise(text)
    de_leet = deleet_candidate(normalized)
    candidates = [("normalised", normalized)]
    if de_leet != normalized:
        candidates.append(("de-leet candidate", de_leet))
    entries, seen = [], set()
    for name, candidate in candidates:
        layers = decode_chain(candidate, max_depth=max_depth, max_len=max_len)
        depth = len(layers) - 1
        for index, layer in enumerate(layers):
            key = (name, layer)
            if key in seen:
                continue
            seen.add(key)
            entries.append({"candidate": name, "text": layer, "layer": index, "depth": depth})
    return normalized, de_leet, entries
