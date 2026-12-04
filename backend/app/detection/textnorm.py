"""Text normalization for neural detectors (dependency-free, shared by training, benchmarks and the app)."""
from __future__ import annotations

import re
import unicodedata

_QUOTES = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201a": "'", "\u201b": "'", "\u2032": "'",
                         "\u201c": '"', "\u201d": '"', "\u201e": '"', "\u201f": '"', "\u2033": '"'})
_SPACES = re.compile(r"[ \t\u00a0\u2000-\u200b\u202f\u205f\u3000]+")


def normalize_text(t: str, mode: str | None) -> str:
    """Input normalization a model was trained with (stored as "normalize" in detector.json).
    NFKC_WS also straightens curly quotes and collapses runs of spaces, so typography from the
    writing device (phone keyboards, editors) cannot act as an AI/human cue."""
    if not mode:
        return t
    t = unicodedata.normalize("NFKC", t)
    if mode == "NFKC_WS":
        t = _SPACES.sub(" ", t.translate(_QUOTES))
    return t.strip()
