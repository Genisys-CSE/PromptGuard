"""Input normalisation helpers used by training and inference."""

from __future__ import annotations

import unicodedata


HOMOGLYPHS = {
    "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "х": "x",
    "у": "y", "і": "i", "ј": "j", "к": "k", "м": "m", "т": "t",
    "в": "b", "н": "h", "ı": "i", "ⅼ": "l", "０": "0",
}
ZERO_WIDTH = ("\u200b", "\u200c", "\u200d", "\ufeff")
LEET = {"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s"}


def normalise(text: str) -> str:
    """Apply compatibility normalisation and a deliberately small homoglyph map."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    text = unicodedata.normalize("NFKC", text)
    text = "".join(char for char in text if char not in ZERO_WIDTH)
    return "".join(HOMOGLYPHS.get(char, char) for char in text)


def deleet_candidate(text: str) -> str:
    """Return a leetspeak-normalised candidate without changing the original."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    return "".join(LEET.get(char, char) for char in text.lower())
