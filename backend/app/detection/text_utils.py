"""Text normalisation, paragraph and sentence segmentation with character offsets.

Offsets always refer to the *normalised* text returned by ``normalize_document``;
the extraction layer keeps a mapping back to document blocks.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

_ABBREV = {
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc", "e.g", "i.e", "fig", "figs",
    "eq", "eqs", "al", "approx", "dept", "est", "inc", "ltd", "co", "corp", "no", "vol", "pp",
    "ch", "sec", "cf", "ca", "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept",
    "oct", "nov", "dec", "u.s", "u.k", "ph.d", "b.sc", "m.sc", "a.m", "p.m", "resp", "ref", "refs",
}

WORD_RE = re.compile(r"[A-Za-zÀ-ɏ]+(?:['’][A-Za-z]+)?|\d+(?:[.,]\d+)*")


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    text: str


def clean_text(text: str) -> str:
    """Unicode-normalise and unify whitespace without changing words."""
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace(" ", " ")
    text = text.replace("​", "").replace("﻿", "")
    text = re.sub(r"[ \t]+", " ", text)
    return text


def unwrap_hard_breaks(text: str) -> str:
    """Join hard-wrapped lines inside paragraphs (common in PDFs / arXiv dumps).

    Blank lines remain paragraph boundaries.
    """
    text = clean_text(text)
    paras = re.split(r"\n\s*\n", text)
    out = []
    for p in paras:
        lines = [ln.strip() for ln in p.split("\n") if ln.strip()]
        if not lines:
            continue
        joined = lines[0]
        for ln in lines[1:]:
            if joined.endswith("-") and ln[:1].islower():
                joined = joined[:-1] + ln
            else:
                joined += " " + ln
        out.append(joined)
    return "\n\n".join(out)


def normalize_for_model(text: str) -> str:
    """Canonical form used for both training and inference (removes layout artefacts
    that would otherwise be learnt as shortcuts)."""
    t = unwrap_hard_breaks(text)
    t = t.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    t = re.sub(r" +([,.;:!?])", r"\1", t)
    return t.strip()


def paragraphs(text: str) -> list[Span]:
    spans = []
    for m in re.finditer(r"[^\n]+(?:\n(?!\s*\n)[^\n]+)*", text):
        s, e = m.start(), m.end()
        seg = text[s:e]
        lead = len(seg) - len(seg.lstrip())
        trail = len(seg) - len(seg.rstrip())
        if seg.strip():
            spans.append(Span(s + lead, e - trail, seg.strip()))
    return spans


_SENT_END = re.compile(r"[.!?]+[\"')\]]*(?=\s+|$)")


def sentences(text: str, offset: int = 0) -> list[Span]:
    """Rule-based sentence splitter that keeps character offsets.

    Handles common abbreviations, initials, decimals and citation brackets.
    """
    spans: list[Span] = []
    start = 0
    n = len(text)
    for m in _SENT_END.finditer(text):
        end = m.end()
        token_m = re.search(r"(\S+)$", text[start:m.start() + 1])
        tok = token_m.group(1).lower().rstrip(".!?") if token_m else ""
        tok = tok.lstrip("([\"'")
        punct = m.group(0)
        if punct.startswith(".") and (tok in _ABBREV or re.fullmatch(r"[a-z]", tok) or re.fullmatch(r"(?:[a-z]\.)+[a-z]", tok)):
            continue
        # next char must start a plausible sentence
        nxt = re.match(r"\s+(\S)", text[end:])
        if nxt and punct.startswith(".") and nxt.group(1).islower():
            continue
        seg = text[start:end]
        if seg.strip():
            lead = len(seg) - len(seg.lstrip())
            spans.append(Span(offset + start + lead, offset + end, seg.strip()))
        start = end
    if start < n and text[start:].strip():
        seg = text[start:]
        lead = len(seg) - len(seg.lstrip())
        trail = len(seg) - len(seg.rstrip())
        spans.append(Span(offset + start + lead, offset + n - trail, seg.strip()))
    return spans


def words(text: str) -> list[str]:
    return WORD_RE.findall(text)


def word_count(text: str) -> int:
    return len(words(text))


def is_probably_english(text: str) -> bool:
    """Cheap language check using function-word coverage (detector is English-only)."""
    ws = [w.lower() for w in words(text)]
    if len(ws) < 20:
        return True
    common = {"the", "of", "and", "to", "a", "in", "is", "that", "for", "it", "as", "with", "was",
              "on", "be", "by", "this", "are", "or", "an", "not", "from", "at", "which", "have"}
    return sum(w in common for w in ws) / len(ws) > 0.08
