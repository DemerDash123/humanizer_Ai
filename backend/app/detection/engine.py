"""Document-level detection engine: segmentation, batched scoring, aggregation, explanations.

Scores are outputs of a logistic stacker fit on held-out validation data. They are calibrated
*on the benchmark distribution* only; the UI calls them "AI-indicator scores", not probabilities
of authorship.
"""
from __future__ import annotations

import math
import threading
from dataclasses import dataclass

import numpy as np

from .features import DENSE_NAMES, explain_signals
from .model import DetectorModel, word_vec
from .neural import get_neural
from .text_utils import is_probably_english, normalize_for_model, sentences, word_count

MIN_DOC_WORDS = 80          # below this the overall verdict is "insufficient text"
MIN_UNIT_WORDS = 40         # minimum words for a scored paragraph unit / sentence window
MIN_BLOCK_WORDS = 8         # headings, captions, list stubs below this are not scored
MAX_WINDOW_SENTS = 6
SENT_UNIT_BLEND = 0.5      # weight of the paragraph-unit logit in a sentence score (tuned on validation mixed docs)
DOC_CHUNK_WORDS = 600

_lock = threading.Lock()
_model: DetectorModel | None = None


def get_model() -> DetectorModel:
    global _model
    with _lock:
        if _model is None:
            _model = DetectorModel.load()
        return _model


def _logit(p):
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


def bucket(n):
    return "lt40" if n < 40 else "40-100" if n < 100 else "100-250" if n < 250 else "250+"


def thresholds(model, nwords, table=None):
    thr = table or model.meta["thresholds"]
    b = bucket(nwords)
    if b not in thr:
        b = "40-100" if b == "lt40" else b
    return thr[b]


def band(model, score, nwords, table=None):
    t = thresholds(model, nwords, table)
    if score >= t["high"]:
        return "ai"
    if score <= t["low"]:
        return "human"
    return "uncertain"


@dataclass
class Block:
    id: str
    text: str
    kind: str = "paragraph"   # paragraph | heading | list_item | table_cell | footnote | furniture
    page: int | None = None
    ocr: bool = False


def _chunks_by_words(sent_texts, max_words):
    out, buf, n = [], [], 0
    for s in sent_texts:
        w = word_count(s)
        if buf and n + w > max_words:
            out.append(" ".join(buf)); buf, n = [], 0
        buf.append(s); n += w
    if buf:
        out.append(" ".join(buf))
    return out


def _top_ngram_terms(model, text, k=6):
    """Word n-grams in this passage with the largest positive (AI) / negative (human) weight."""
    try:
        coef = model.ngram_clf.coef_[0][: 2 ** 20]
        X = model.tfidf_w.transform(word_vec.transform([text]))
        row = X.tocsr()
        contrib = {int(j): float(v * coef[j]) for j, v in zip(row.indices, row.data)}
        analyzer = word_vec.build_analyzer()
        uniq = sorted(set(analyzer(text)))[:5000]
        if not uniq:
            return [], []
        M = word_vec.transform(uniq).tocsr()
        terms = {}
        for t, k in zip(uniq, range(M.shape[0])):
            idx = M.indices[M.indptr[k]:M.indptr[k + 1]]
            if len(idx) and int(idx[0]) in contrib and any(ch.isalnum() for ch in t):
                terms[t] = contrib[int(idx[0])]
        ranked = sorted(terms.items(), key=lambda x: x[1])
        ai = [t for t, v in ranked[::-1][:k] if v > 0]
        hu = [t for t, v in ranked[:k] if v < 0]
        return ai, hu
    except Exception:  # explanation is best-effort, never fatal
        return [], []


def _signal_reasons(model, text):
    """Compare a few interpretable features with class reference ranges from training data."""
    ref = model.meta.get("feature_reference", {})
    sig = explain_signals(text, model.vocab_words)
    reasons = []
    try:
        dv = dict(zip(DENSE_NAMES, model.dense_matrix([text])[0]))
    except Exception:
        dv = {}
    readable = {
        "sent_len_cv": "sentence-length variation (burstiness)",
        "mattr": "vocabulary diversity",
        "contraction_rate": "use of contractions",
        "oov_rate": "rare/misspelled words",
        "marker_rate": "LLM-associated phrases",
        "transition_start_rate": "sentences opening with formal transitions",
        "comma_rate": "comma density",
        "first_person_sing": "first-person singular voice",
        "word_len_mean": "average word length",
    }
    for name, label in readable.items():
        if name not in ref or name not in dv:
            continue
        h, a = ref[name]["human_median"], ref[name]["ai_median"]
        x = dv[name]
        if abs(a - h) < 1e-9:
            continue
        pos = (x - h) / (a - h)  # 0 = typical human, 1 = typical AI
        if pos >= 0.8:
            reasons.append(dict(feature=label, direction="ai", value=round(float(x), 4),
                                human_typical=round(h, 4), ai_typical=round(a, 4)))
        elif pos <= 0.2:
            reasons.append(dict(feature=label, direction="human", value=round(float(x), 4),
                                human_typical=round(h, 4), ai_typical=round(a, 4)))
    return sig, reasons


def analyze_blocks(blocks: list[Block], explain: bool = True) -> dict:
    model = get_model()
    warnings: list[str] = []
    full_text = "\n\n".join(b.text for b in blocks if b.kind != "furniture")
    total_words = word_count(full_text)

    if not is_probably_english(full_text):
        warnings.append("The text does not appear to be English. The detector was trained on English "
                        "only, so no verdict is given.")
        lang_ok = False
    else:
        lang_ok = True
    if any(b.ocr for b in blocks):
        warnings.append("Some text was recovered with OCR. Recognition errors can shift scores; "
                        "check highlighted passages against the original page.")

    # ---------- build scoring units ----------
    scorable = [b for b in blocks if b.kind not in ("furniture", "heading") and word_count(b.text) >= MIN_BLOCK_WORDS]
    # paragraph units: merge short consecutive blocks until MIN_UNIT_WORDS
    units, cur = [], []
    for b in scorable:
        cur.append(b)
        if sum(word_count(x.text) for x in cur) >= MIN_UNIT_WORDS:
            units.append(cur); cur = []
    if cur:
        if units and sum(word_count(x.text) for x in cur) < MIN_UNIT_WORDS:
            units[-1].extend(cur)
        else:
            units.append(cur)

    texts: list[str] = []
    index: dict[str, int] = {}

    def need(t):
        if t not in index:
            index[t] = len(texts); texts.append(t)
        return index[t]

    unit_ids = [need(" ".join(b.text for b in u)) for u in units]
    sent_records = []  # (block, span, window_text_idx or None)
    for b in scorable:
        ss = sentences(b.text)
        st = [s.text for s in ss]
        for i, s in enumerate(ss):
            lo, hi = i, i + 1
            while word_count(" ".join(st[lo:hi])) < MIN_UNIT_WORDS and (hi - lo) < MAX_WINDOW_SENTS and (lo > 0 or hi < len(st)):
                if hi < len(st):
                    hi += 1
                if word_count(" ".join(st[lo:hi])) < MIN_UNIT_WORDS and lo > 0 and (hi - lo) < MAX_WINDOW_SENTS:
                    lo -= 1
            win = " ".join(st[lo:hi])
            wid = need(win) if word_count(win) >= 25 else None
            sent_records.append((b, s, wid))
    all_sents = [s.text for b in scorable for s in sentences(b.text)]
    doc_chunks = _chunks_by_words(all_sents, DOC_CHUNK_WORDS) if all_sents else []
    chunk_ids = [need(c) for c in doc_chunks]

    scores = np.zeros(0)
    thr_table = None            # None = the ensemble's own thresholds
    neural_used = False
    neural_ids: set[int] = set()
    if texts:
        scorer, combiner = get_neural()
        if getattr(scorer, "variant", "") == "collect":   # research pass: segmentation only
            scores = np.full(len(texts), 0.5)
        else:
            scores, _ = model.predict_proba([normalize_for_model(t) or t for t in texts])
        if combiner is not None and lang_ok:
            try:
                # The transformer scores paragraph units and document chunks only (sentence windows
                # inherit it through SENT_UNIT_BLEND); this keeps CPU-only laptops responsive.
                nidx = sorted(set(unit_ids) | set(chunk_ids))
                if nidx:
                    nl = scorer.logits([texts[i] for i in nidx])
                    comb = combiner.combine(scores[nidx], nl, [word_count(texts[i]) for i in nidx])
                    scores = np.array(scores, dtype=np.float64)
                    scores[nidx] = comb
                    neural_ids = set(nidx)
                thr_table = combiner.thresholds
                neural_used = thr_table is not None and bool(nidx)
            except Exception as e:  # never fail an analysis because of the optional model
                warnings.append(f"The transformer detector could not run ({e.__class__.__name__}); "
                                "results use the classical detector only.")

    # ---------- paragraph (unit) results ----------
    block_unit = {}
    unit_results = []
    for k, (u, tid) in enumerate(zip(units, unit_ids)):
        nw = word_count(texts[tid])
        sc = float(scores[tid])
        lab = band(model, sc, nw, thr_table)
        for b in u:
            block_unit[b.id] = k
        unit_results.append(dict(index=k, block_ids=[b.id for b in u], words=nw, score=round(sc, 4), label=lab))

    # ---------- sentence results ----------
    sent_out = []
    for b, s, wid in sent_records:
        nw = word_count(s.text)
        uk = block_unit.get(b.id)
        if wid is None:
            # not enough local context: inherit the paragraph-unit decision but mark it
            if uk is None:
                continue
            ur = unit_results[uk]
            sc, lab, evidence = ur["score"], ur["label"], "paragraph"
        else:
            sc = float(scores[wid])
            wnw = word_count(texts[wid])
            if uk is not None and SENT_UNIT_BLEND > 0:
                us = unit_results[uk]["score"]
                lg = (1 - SENT_UNIT_BLEND) * _logit(sc) + SENT_UNIT_BLEND * _logit(us)
                sc = 1 / (1 + math.exp(-lg))
            lab = band(model, sc, wnw, thr_table if wid in neural_ids else None)
            evidence = "window"
            # a sentence is flagged only if its paragraph is not confidently human
            if uk is not None and unit_results[uk]["label"] == "human" and lab == "ai":
                lab = "uncertain"
        sent_out.append(dict(block_id=b.id, start=s.start, end=s.end, words=nw, score=round(sc, 4),
                             label=lab, evidence=evidence))

    # ---------- overall ----------
    analysed_words = sum(x["words"] for x in sent_out) or 0
    w_ai = sum(x["words"] for x in sent_out if x["label"] == "ai")
    w_unc = sum(x["words"] for x in sent_out if x["label"] == "uncertain")
    w_hum = sum(x["words"] for x in sent_out if x["label"] == "human")
    if chunk_ids:
        logits = [math.log(max(1e-6, scores[i]) / max(1e-6, 1 - scores[i])) for i in chunk_ids]
        wts = [word_count(texts[i]) for i in chunk_ids]
        doc_logit = float(np.average(logits, weights=wts))
        doc_score = 1 / (1 + math.exp(-doc_logit))
    else:
        doc_score = 0.0
    frac_ai = w_ai / analysed_words if analysed_words else 0.0
    frac_unc = w_unc / analysed_words if analysed_words else 0.0
    frac_h = w_hum / analysed_words if analysed_words else 0.0

    doc_band = band(model, doc_score, min(total_words, DOC_CHUNK_WORDS), thr_table) if chunk_ids else "uncertain"
    if not lang_ok:
        verdict = "unsupported_language"
    elif total_words < MIN_DOC_WORDS:
        verdict = "insufficient_text"
    elif frac_ai >= 0.15 and frac_h >= 0.15:
        verdict = "mixed"
    elif doc_band == "ai" and frac_ai >= 0.5:
        verdict = "likely_ai"
    elif doc_band == "human" and frac_ai < 0.15:
        verdict = "likely_human"
    elif frac_ai >= 0.15 and frac_unc >= 0.3:
        verdict = "mixed"
    else:
        verdict = "uncertain"

    explanation = _overall_explanation(verdict, doc_score, frac_ai, frac_unc, total_words)
    reasons_doc = {}
    if explain and full_text.strip():
        sig, reasons = _signal_reasons(model, " ".join(all_sents[:400]) or full_text)
        ai_terms, hu_terms = _top_ngram_terms(model, full_text[:20000])
        reasons_doc = dict(signals=sig, feature_reasons=reasons, ai_leaning_terms=ai_terms,
                           human_leaning_terms=hu_terms)
    if explain:
        for ur in unit_results:
            if ur["label"] != "human":
                t = texts[unit_ids[ur["index"]]]
                sig, reasons = _signal_reasons(model, t)
                ai_terms, hu_terms = _top_ngram_terms(model, t)
                ur["signals"] = sig
                ur["feature_reasons"] = reasons
                ur["ai_leaning_terms"] = ai_terms
                ur["human_leaning_terms"] = hu_terms
    if total_words < 250 and verdict not in ("insufficient_text", "unsupported_language"):
        warnings.append("Short text: results on fewer than ~250 words are considerably less reliable.")

    return dict(
        model_version=model.meta.get("version") + ("+desklib" if neural_used else ""),
        detectors=["classical ensemble"] + (["desklib DeBERTa-v3-large"] if neural_used else []),
        verdict=verdict,
        ai_score=round(doc_score * 100, 1),
        ai_fraction=round(frac_ai * 100, 1),
        uncertain_fraction=round(frac_unc * 100, 1),
        human_fraction=round(frac_h * 100, 1),
        total_words=total_words,
        analysed_words=analysed_words,
        counts=dict(
            paragraphs=len(unit_results),
            ai_paragraphs=sum(1 for u in unit_results if u["label"] == "ai"),
            uncertain_paragraphs=sum(1 for u in unit_results if u["label"] == "uncertain"),
            sentences=len(sent_out),
            ai_sentences=sum(1 for s in sent_out if s["label"] == "ai"),
            uncertain_sentences=sum(1 for s in sent_out if s["label"] == "uncertain"),
        ),
        reliability=_reliability(total_words, any(b.ocr for b in blocks), lang_ok),
        explanation=explanation,
        reasons=reasons_doc,
        warnings=warnings,
        paragraphs=unit_results,
        sentences=sent_out,
    )


def _reliability(words, ocr, lang_ok):
    if not lang_ok:
        return dict(level="none", note="Unsupported language.")
    if words < MIN_DOC_WORDS:
        return dict(level="very_low", note="Too little text for a document-level judgement.")
    if words < 250 or ocr:
        return dict(level="low", note="Short or OCR-derived text; treat results as weak indicators.")
    if words < 600:
        return dict(level="moderate", note="Medium-length text.")
    return dict(level="higher", note="Long text; still not proof of authorship.")


def _overall_explanation(verdict, score, frac_ai, frac_unc, words):
    pct = f"{frac_ai*100:.0f}%"
    base = {
        "likely_ai": f"Most of the analysed text ({pct} of words) shows patterns that, in our benchmark data, were typical of AI-generated writing.",
        "likely_human": "The text mostly shows patterns that, in our benchmark data, were typical of human writing. No passage crossed the AI threshold with enough evidence.",
        "mixed": f"Some passages ({pct} of words) show strong AI-text indicators while others look human-written. This pattern is consistent with mixed or heavily edited text.",
        "uncertain": "The indicators are inconclusive. The text sits between the human and AI patterns seen in our benchmark data.",
        "insufficient_text": f"Only {words} words were found. That is too little text for a meaningful document-level judgement.",
        "unsupported_language": "The detector only supports English text.",
    }[verdict]
    return base + " This is a statistical indicator, not proof of authorship. Human-written text can be flagged, especially formulaic, heavily edited, or non-native writing."
