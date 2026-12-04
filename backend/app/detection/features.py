"""Hand-crafted stylometric, burstiness and lexical-pattern features.

Every feature is computed from the span text alone so it can be applied to documents,
paragraphs and sentence windows. Names are kept so the engine can explain decisions.
"""
from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np

from .text_utils import sentences, words

FUNCTION_WORDS = (
    "a about above after again against all also although am among an and another any are as at be "
    "because been before being below between both but by can could did do does doing down during each "
    "either enough even every few for from further had has have having he her here hers herself him "
    "himself his how however i if in into is it its itself just less like may me might mine more most "
    "much must my myself neither no nor not now of off often on once one only or other our ours "
    "ourselves out over own perhaps quite rather same shall she should since so some such than that "
    "the their theirs them themselves then there therefore these they this those though through thus "
    "to too under until up upon us very was we were what whatever when where whereas whether which "
    "while who whom whose why will with within without would yet you your yours yourself"
).split()
FW_INDEX = {w: i for i, w in enumerate(FUNCTION_WORDS)}

# Words and phrases over-represented in instruction-tuned LLM output in published analyses
# (e.g. Liang et al. 2024 "Mapping the increasing use of LLMs in scientific papers").
# They are *weak* signals that the model may weight; they are never used on their own.
LLM_MARKERS = [
    "additionally", "furthermore", "moreover", "overall", "in conclusion", "delve", "delves",
    "crucial", "pivotal", "comprehensive", "notably", "significantly", "enhance", "enhancing",
    "foster", "fostering", "leverage", "leveraging", "seamless", "seamlessly", "robust", "intricate",
    "tapestry", "realm", "landscape", "underscore", "underscores", "showcase", "showcasing",
    "valuable", "vital", "ensure", "ensuring", "various", "diverse", "potential", "insights",
    "it is important to note", "it is worth noting", "plays a crucial role", "in today's",
    "a testament to", "navigate", "navigating", "embark", "commendable", "meticulous", "invaluable",
    "multifaceted", "nuanced", "holistic", "paramount", "ultimately", "in summary", "this paper",
    "we propose", "novel", "utilize", "utilizing", "facilitate", "furthermore,", "however,",
]
_MARKER_RES = [re.compile(r"\b" + re.escape(m) + r"\b") for m in LLM_MARKERS]

CONTRACTION_RE = re.compile(r"\b\w+'(?:t|s|re|ve|ll|d|m)\b", re.I)
SUFFIXES = ("tion", "sion", "ment", "ness", "ity", "ing", "ly", "ed", "al", "ive", "ous", "able", "ible", "er", "est", "s")


def word_class(tok: str) -> str:
    """Topic-independent token class used by the syntactic n-gram model."""
    low = tok.lower()
    if low in FW_INDEX:
        return low
    if tok[0].isdigit():
        return "<NUM>"
    if not tok[0].isalpha():
        return tok
    cap = "C" if tok[0].isupper() else "w"
    for s in SUFFIXES:
        if low.endswith(s) and len(low) > len(s) + 2:
            return f"{cap}-{s}"
    return cap + ("L" if len(low) > 7 else "S")


TOKEN_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?|\d+(?:[.,]\d+)*|[.,;:!?\"()\-—–…]")


def class_tokens(text: str) -> list[str]:
    return [word_class(t) for t in TOKEN_RE.findall(text)]


def word_tokens(text: str) -> list[str]:
    return [t.lower() for t in TOKEN_RE.findall(text)]


def _mattr(ws: list[str], window: int = 50) -> float:
    if len(ws) < window:
        return len(set(ws)) / max(1, len(ws))
    vals = []
    c = Counter(ws[:window])
    vals.append(len(c) / window)
    for i in range(window, len(ws), 5):
        seg = ws[i - window + 1:i + 1]
        vals.append(len(set(seg)) / window)
    return float(np.mean(vals))


DENSE_NAMES: list[str] = []


def _names():
    base = [
        "log_words", "n_sents", "sent_len_mean", "sent_len_std", "sent_len_cv", "sent_len_max_ratio",
        "sent_len_min", "word_len_mean", "word_len_std", "long_word_rate", "mattr", "hapax_rate",
        "oov_rate", "comma_rate", "semicolon_rate", "colon_rate", "excl_rate", "question_rate",
        "quote_rate", "paren_rate", "dash_rate", "ellipsis_rate", "digit_rate", "upper_word_rate",
        "contraction_rate", "first_person_sing", "first_person_plur", "second_person",
        "marker_rate", "marker_types", "sent_start_diversity", "lower_sent_start", "repeat_bigram_rate",
        "para_count", "para_len_cv", "avg_commas_per_sent", "and_start_rate", "but_start_rate",
        "the_start_rate", "transition_start_rate",
    ]
    return base + [f"fw_{w}" for w in FUNCTION_WORDS]


DENSE_NAMES = _names()
TRANSITIONS = {"additionally", "furthermore", "moreover", "however", "therefore", "thus", "overall",
               "consequently", "nevertheless", "similarly", "finally", "firstly", "secondly", "lastly",
               "ultimately", "importantly", "notably", "hence", "besides"}


def dense_features(text: str, vocab: set[str] | None = None) -> np.ndarray:
    ws = words(text)
    wl = [w.lower() for w in ws]
    n = max(1, len(ws))
    sents = [s.text for s in sentences(text)] or [text]
    slens = np.array([max(1, len(words(s))) for s in sents], dtype=float)
    wlen = np.array([len(w) for w in ws] or [0], dtype=float)
    counts = Counter(wl)
    paras = [p for p in re.split(r"\n\s*\n", text) if p.strip()]
    plens = np.array([max(1, len(words(p))) for p in paras], dtype=float)
    low = text.lower()
    markers = [len(r.findall(low)) for r in _MARKER_RES]
    starts = [words(s)[0].lower() for s in sents if words(s)]
    bigrams = list(zip(wl, wl[1:]))
    bc = Counter(bigrams)
    f = [
        math.log1p(len(ws)), float(len(sents)), slens.mean(), slens.std(),
        slens.std() / max(1e-6, slens.mean()), slens.max() / max(1e-6, slens.mean()), slens.min(),
        wlen.mean(), wlen.std(), float(np.mean(wlen >= 7)), _mattr(wl),
        sum(1 for c in counts.values() if c == 1) / n,
        (sum(1 for w in wl if w not in vocab) / n) if vocab else 0.0,
        text.count(",") / n, text.count(";") / n, text.count(":") / n, text.count("!") / n,
        text.count("?") / n, (text.count('"')) / n, text.count("(") / n,
        (text.count(" - ") + text.count("—") + text.count("–")) / n, (text.count("...") + text.count("…")) / n,
        sum(ch.isdigit() for ch in text) / max(1, len(text)),
        sum(1 for w in ws if w.isupper() and len(w) > 1) / n,
        len(CONTRACTION_RE.findall(text)) / n,
        sum(counts[w] for w in ("i", "me", "my", "mine", "myself")) / n,
        sum(counts[w] for w in ("we", "us", "our", "ours")) / n,
        sum(counts[w] for w in ("you", "your", "yours")) / n,
        sum(markers) / n, float(sum(1 for m in markers if m)),
        len(set(starts)) / max(1, len(starts)),
        sum(1 for s in sents if s[:1].islower()) / len(sents),
        sum(c - 1 for c in bc.values() if c > 1) / max(1, len(bigrams)),
        float(len(paras)), plens.std() / max(1e-6, plens.mean()),
        text.count(",") / len(sents),
        sum(1 for s in starts if s == "and") / max(1, len(starts)),
        sum(1 for s in starts if s == "but") / max(1, len(starts)),
        sum(1 for s in starts if s == "the") / max(1, len(starts)),
        sum(1 for s in starts if s in TRANSITIONS) / max(1, len(starts)),
    ]
    fw = np.zeros(len(FUNCTION_WORDS))
    for w, c in counts.items():
        i = FW_INDEX.get(w)
        if i is not None:
            fw[i] = c / n
    return np.concatenate([np.array(f, dtype=float), fw])


def explain_signals(text: str, vocab: set[str] | None = None) -> dict:
    """Human-readable signal summary for the UI (descriptive, not causal)."""
    v = dense_features(text, vocab)
    d = dict(zip(DENSE_NAMES, v))
    low = text.lower()
    found = [m for m, r in zip(LLM_MARKERS, _MARKER_RES) if r.search(low)]
    return {
        "sentence_length_mean": round(d["sent_len_mean"], 1),
        "sentence_length_variation": round(d["sent_len_cv"], 2),
        "vocabulary_diversity": round(d["mattr"], 3),
        "contraction_rate": round(d["contraction_rate"], 4),
        "out_of_vocabulary_rate": round(d["oov_rate"], 4),
        "llm_associated_phrases": found[:8],
        "transition_sentence_starts": round(d["transition_start_rate"], 2),
    }
