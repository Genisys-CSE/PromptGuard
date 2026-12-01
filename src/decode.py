"""Bounded full-string decoders for common text encodings."""

from __future__ import annotations

import base64
import binascii
import re
import urllib.parse


_B64_RE = re.compile(r"[A-Za-z0-9+/\s]{24,}={0,2}\Z")
_HEX_RE = re.compile(r"(?:[0-9a-fA-F]{2}\s*){12,}\Z")


def _printable_text(value: str, minimum_ratio: float = 0.9) -> bool:
    if not value:
        return False
    return sum(char.isprintable() or char in "\r\n\t" for char in value) / len(value) > minimum_ratio


def looks_b64(text: str) -> bool:
    """Return true only for a sufficiently long, syntactically plausible Base64 string."""
    candidate = text.strip()
    if not _B64_RE.fullmatch(candidate):
        return False
    compact = re.sub(r"\s", "", candidate)
    if len(compact) < 24:
        return False
    unpadded = compact.rstrip("=")
    padding = len(compact) - len(unpadded)
    if padding > 2 or len(unpadded) % 4 == 1:
        return False
    return True


def try_decode(text: str) -> str | None:
    """Try Base64, hexadecimal, then URL decoding on a whole candidate string."""
    stripped = text.strip()
    if looks_b64(stripped):
        compact = re.sub(r"\s", "", stripped)
        padded = compact + ("=" * ((-len(compact)) % 4))
        try:
            decoded = base64.b64decode(padded, validate=True).decode("utf-8")
            if _printable_text(decoded):
                return decoded
        except (binascii.Error, UnicodeDecodeError, ValueError):
            pass

    if _HEX_RE.fullmatch(stripped):
        try:
            decoded = bytes.fromhex(re.sub(r"\s", "", stripped)).decode("utf-8")
            if _printable_text(decoded):
                return decoded
        except (ValueError, UnicodeDecodeError):
            pass

    if "%" in text:
        decoded = urllib.parse.unquote(text)
        if decoded != text and _printable_text(decoded):
            return decoded
    return None


def decode_chain(text: str, max_depth: int = 3, max_len: int = 20_000) -> list[str]:
    """Return the original and each successful bounded decode layer."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if max_depth < 0 or max_len < 1:
        raise ValueError("max_depth must be non-negative and max_len positive")
    layers = [text]
    current = text
    if len(current) > max_len:
        return layers
    for _ in range(max_depth):
        next_layer = try_decode(current)
        if not next_layer or next_layer == current or len(next_layer) > max_len:
            break
        layers.append(next_layer)
        current = next_layer
    return layers
