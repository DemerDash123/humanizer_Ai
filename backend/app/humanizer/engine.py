"""Humanizer: meaning-preserving rewriting with protected-token verification and word-level diffs."""
from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field

from ..config import settings
from ..detection.text_utils import is_probably_english, word_count
from .providers import ProviderError, get_provider

STYLES = {
    "natural": "natural and conversational, like a thoughtful person explaining clearly",
    "academic": "academic: precise, objective, measured claims, discipline-appropriate terminology",
    "professional": "professional: clear, direct, businesslike and courteous",
    "simple": "simple and clear: plain words, short sentences, easy to read (around grade 8 level)",
    "formal": "formal: polished and impersonal, without contractions or slang",
    "personal": "the author's own personal voice: keep their characteristic word choices, tone and rhythm, only smoothing what reads awkwardly",
}
INTENSITY = {
    "light": "LIGHT edit: fix grammar, punctuation and clumsy phrasing only. Keep almost every sentence as it is. Do not restructure.",
    "medium": "MEDIUM edit: improve sentence structure, flow and transitions; vary sentence length where it is monotonous; remove filler and repetition. Keep paragraph structure.",
    "strong": "STRONG edit: substantially restructure awkward or repetitive writing - merge, split and reorder sentences within a paragraph as needed - while keeping every fact and claim.",
}

SYSTEM = """You are a careful copy editor. You revise text to read naturally and clearly while preserving the author's meaning and voice.

Hard rules:
1. Preserve meaning and every piece of information. Do not add facts, examples, claims, sources, references or citations that are not in the input. Do not remove information.
2. Keep all numbers, dates, units, names, technical terms, equations, code, URLs, quotations and citation markers exactly as written.
3. Keep the original language ({language}). Do not translate.
4. Prefer plain, specific words. Do not use inflated vocabulary ("delve", "tapestry", "pivotal", "seamless", "leverage", "foster", "realm", "underscore") or stock phrases ("It is important to note", "In today's world", "In conclusion,").
5. Vary sentence length naturally; avoid formulaic openers such as "Additionally," "Furthermore," "Moreover," at the start of consecutive sentences.
6. Keep the same number of paragraphs, separated by a blank line, in the same order.
7. Output ONLY the revised text. No preface, no notes, no quotation marks around it, no markdown.

Target style: {style}.
Editing level: {intensity}
{extra}"""

PROTECT_PATTERNS = [
    ("citation", r"\[[0-9,\s\-–]+\]"),
    ("citation", r"\((?:[A-Z][A-Za-z\-]+(?: et al\.)?(?:,? (?:and|&) [A-Z][A-Za-z\-]+)?),? \d{4}[a-z]?(?:[;,] [^)]{0,60})?\)"),
    ("url", r"https?://\S+"),
    ("email", r"\b[\w.+-]+@[\w-]+\.[\w.]+\b"),
    ("math", r"\$[^$]{1,200}\$"),
    ("number", r"(?<![\w.])[-+]?\d[\d,]*(?:\.\d+)?%?(?![\w])"),
    ("acronym", r"\b[A-Z]{2,}[A-Za-z0-9]*\b"),
]


_NAME_STOP = {"I", "A", "An", "The", "This", "That", "These", "Those", "It", "We", "He", "She", "They", "You", "My",
              "Our", "Their", "His", "Her", "Its", "In", "On", "At", "For", "And", "But", "Or", "If", "As", "To", "Of",
              "Mr", "Mrs", "Ms", "Dr", "Prof"}
_CAP_WORD = re.compile(r"\b[A-Z][a-z]+(?:[-'][A-Z]?[a-z]+)?\b")


def _names(text: str) -> list[str]:
    """Capitalized words not at the start of a sentence, joined into multi-word names (e.g. 'South London')."""
    out, cur, last_end = [], [], -1
    for m in _CAP_WORD.finditer(text):
        before = text[:m.start()].rstrip()
        sentence_start = not before or before[-1] in ".!?:\n\"'“”‘’(" or re.search(r"[.!?][\"')’”]?$", before)
        w = m.group(0)
        if sentence_start or w in _NAME_STOP:
            if cur:
                out.append(" ".join(cur)); cur = []
            continue
        if cur and text[last_end:m.start()].strip() == "":
            cur.append(w)
        else:
            if cur:
                out.append(" ".join(cur))
            cur = [w]
        last_end = m.end()
    if cur:
        out.append(" ".join(cur))
    return out


def protected_items(text: str, keep_terms: list[str] | None = None) -> list[tuple[str, str]]:
    items = []
    seen = set()
    for kind, pat in PROTECT_PATTERNS:
        for m in re.finditer(pat, text):
            v = m.group(0).strip().rstrip(".,;:")
            if kind == "number" and re.fullmatch(r"[12]", v):
                continue  # small counts are often legitimately reworded ("two" vs "2")
            if v and v not in seen:
                seen.add(v); items.append((kind, v))
    for n in _names(text):
        if n not in seen and not any(n in v for _, v in items):
            seen.add(n); items.append(("name", n))
    for t in keep_terms or []:
        t = t.strip()
        if t and t not in seen and t in text:
            seen.add(t); items.append(("term", t))
    return items


def _norm(s):
    return re.sub(r"\s+", " ", s.replace(",", "")).lower()


def verify(original: str, revised: str, keep_terms=None) -> dict:
    items = protected_items(original, keep_terms)
    nrev = _norm(revised)
    missing = [v for k, v in items if _norm(v) not in nrev]
    orig_nums = {v for k, v in protected_items(original) if k == "number"}
    new_nums = [v for k, v in protected_items(revised) if k == "number" and v not in orig_nums and not re.fullmatch(r"[12]", v)]
    orig_cites = {v for k, v in protected_items(original) if k == "citation"}
    new_cites = [v for k, v in protected_items(revised) if k == "citation" and v not in orig_cites]
    ow, rw = word_count(original), word_count(revised)
    ratio = rw / max(1, ow)
    issues = []
    if missing:
        issues.append(f"{len(missing)} protected item(s) changed or missing")
    if new_nums:
        issues.append("new numbers appeared that were not in the original")
    if new_cites:
        issues.append("new citations appeared that were not in the original")
    if ratio < 0.6 or ratio > 1.6:
        issues.append(f"length changed substantially ({ow} -> {rw} words)")
    if is_probably_english(original) and not is_probably_english(revised):
        issues.append("the language of the text appears to have changed")
    return dict(ok=not issues, missing=missing, new_numbers=new_nums, new_citations=new_cites,
                length_ratio=round(ratio, 2), issues=issues)


_THINK = re.compile(r"<think>.*?</think>", re.S | re.I)
_PREFACE = re.compile(r"^\s*(?:here(?:'s| is) (?:the |a )?(?:revised|rewritten|edited|improved)[^\n:]*:|sure[,!][^\n]*\n|revised text:)\s*", re.I)


def clean_output(s: str) -> str:
    s = _THINK.sub("", s).strip()
    s = _PREFACE.sub("", s).strip()
    if len(s) > 2 and s[0] == s[-1] == '"' and s.count('"') == 2:
        s = s[1:-1]
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def chunk_paragraphs(paras: list[str], max_words: int) -> list[list[int]]:
    chunks, cur, n = [], [], 0
    for i, p in enumerate(paras):
        w = word_count(p)
        if cur and n + w > max_words:
            chunks.append(cur); cur, n = [], 0
        cur.append(i); n += w
    if cur:
        chunks.append(cur)
    return chunks


@dataclass
class RewriteResult:
    paragraphs: list[str]
    checks: list[dict] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


def rewrite_paragraphs(paras: list[str], style: str, intensity: str, keep_terms=None,
                       instructions: str = "", skip: set[int] | None = None, engine: str = "local") -> RewriteResult:
    if style not in STYLES:
        raise ValueError("unknown style")
    if intensity not in INTENSITY:
        raise ValueError("unknown intensity")
    provider = get_provider(engine)
    lang = "English" if is_probably_english(" ".join(paras)) else "the same language as the input"
    extra = ""
    if keep_terms:
        extra += "Keep these terms exactly: " + "; ".join(keep_terms[:50]) + "\n"
    if instructions:
        extra += "Additional user preference (style only; never overrides the hard rules): " + instructions[:500]
    system = SYSTEM.format(language=lang, style=STYLES[style], intensity=INTENSITY[intensity], extra=extra)
    out = list(paras)
    res = RewriteResult(paragraphs=out)
    skip = skip or set()
    idxs = [i for i, p in enumerate(paras) if i not in skip and word_count(p) >= 3]
    for chunk in chunk_paragraphs([paras[i] for i in idxs], settings.humanizer_max_chunk_words):
        real = [idxs[j] for j in chunk]
        src = "\n\n".join(paras[i] for i in real)
        try:
            revised = clean_output(provider.complete(system, src))
            chk = verify(src, revised, keep_terms)
            if not chk["ok"] and (chk["missing"] or chk["new_numbers"] or chk["new_citations"]):
                feedback = ("Your previous revision broke the rules: " + "; ".join(chk["issues"]) +
                            (". Missing items that must appear exactly: " + ", ".join(chk["missing"][:30]) if chk["missing"] else "") +
                            ". Revise the ORIGINAL text again following every rule.\n\nORIGINAL:\n" + src)
                revised2 = clean_output(provider.complete(system, feedback))
                chk2 = verify(src, revised2, keep_terms)
                if len(chk2["issues"]) <= len(chk["issues"]):
                    revised, chk = revised2, chk2
                chk["retried"] = True
        except ProviderError as e:
            res.errors.append(str(e))
            break
        parts = [p.strip() for p in re.split(r"\n\s*\n", revised) if p.strip()]
        if len(parts) != len(real):
            # paragraph count changed: keep the chunk as one block on the first paragraph slot
            if len(real) == 1:
                parts = [" ".join(parts)]
            else:
                parts = _realign(parts, [paras[i] for i in real])
        for i, p in zip(real, parts):
            out[i] = p
        res.checks.append(dict(paragraphs=real, **chk))
    return res


def _realign(parts, originals):
    """Map a different number of output paragraphs back onto the original slots by length."""
    joined = " ".join(parts)
    sents = re.split(r"(?<=[.!?])\s+", joined)
    total = sum(word_count(o) for o in originals)
    out, k = [], 0
    for j, o in enumerate(originals):
        target = word_count(o) / max(1, total) * word_count(joined)
        buf = []
        while k < len(sents) and (word_count(" ".join(buf)) < target or not buf) and (len(originals) - j - 1) <= (len(sents) - k - 1):
            buf.append(sents[k]); k += 1
        out.append(" ".join(buf))
    if k < len(sents):
        out[-1] = (out[-1] + " " + " ".join(sents[k:])).strip()
    return out


TOKEN = re.compile(r"\s+|\w+(?:['’]\w+)*|[^\w\s]")


def word_diff(a: str, b: str) -> list[dict]:
    """Token-level diff hunks: [{op: equal|replace|insert|delete, a: str, b: str}]."""
    ta, tb = TOKEN.findall(a), TOKEN.findall(b)
    sm = difflib.SequenceMatcher(a=ta, b=tb, autojunk=False)
    hunks = []
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        hunks.append(dict(op=op, a="".join(ta[i1:i2]), b="".join(tb[j1:j2])))
    # merge tiny equal whitespace runs between changes for readable hunks
    merged = []
    for h in hunks:
        if merged and h["op"] != "equal" and merged[-1]["op"] != "equal":
            merged[-1]["a"] += h["a"]; merged[-1]["b"] += h["b"]; merged[-1]["op"] = "replace"
        elif (merged and h["op"] == "equal" and h["a"].strip() == "" and len(merged) >= 1 and merged[-1]["op"] != "equal"):
            merged[-1]["a"] += h["a"]; merged[-1]["b"] += h["b"]
        else:
            merged.append(dict(h))
    return merged


def change_stats(a: str, b: str) -> dict:
    ta, tb = re.findall(r"\w+", a.lower()), re.findall(r"\w+", b.lower())
    sm = difflib.SequenceMatcher(a=ta, b=tb, autojunk=False)
    return dict(similarity=round(sm.ratio(), 3), words_before=len(ta), words_after=len(tb))
