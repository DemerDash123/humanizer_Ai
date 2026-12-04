"""The trained detection ensemble.

Components
  A  ngram_clf   - hashed word 1-2gram + char 3-5gram TF-IDF, logistic regression
  B  style_clf   - stylometric/burstiness/function-word features, gradient-boosted trees
  C  lm_llr      - human-vs-AI n-gram LM log-likelihood ratios over words and over
                   topic-independent word classes (syntactic "perplexity" signal)
  Stacker        - logistic regression over component outputs + log(length), fit on the
                   validation split (out-of-sample for A/B/C) -> calibrated span score
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer

from .features import DENSE_NAMES, class_tokens, dense_features, word_tokens
from .ngram_lm import LLR_NAMES, NGramLM, Vocab, llr_features

ARTIFACT_DIR = Path(__file__).resolve().parent / "artifacts"

word_vec = HashingVectorizer(analyzer="word", ngram_range=(1, 2), n_features=2**20, alternate_sign=False,
                             norm=None, lowercase=True, token_pattern=r"(?u)\b\w+\b|[^\w\s]")
char_vec = HashingVectorizer(analyzer="char_wb", ngram_range=(3, 5), n_features=2**20, alternate_sign=False,
                             norm=None, lowercase=False)


@dataclass
class DetectorModel:
    tfidf_w: TfidfTransformer
    tfidf_c: TfidfTransformer
    ngram_clf: object
    style_clf: object
    vocab_words: set
    word_vocab: Vocab
    class_vocab: Vocab
    lm_word_h: NGramLM
    lm_word_a: NGramLM
    lm_cls_h: NGramLM
    lm_cls_a: NGramLM
    stacker: object = None
    meta: dict = field(default_factory=dict)

    # ---------- component outputs ----------
    def ngram_matrix(self, texts):
        W = self.tfidf_w.transform(word_vec.transform(texts))
        C = self.tfidf_c.transform(char_vec.transform(texts))
        return sparse.hstack([W, C]).tocsr()

    def dense_matrix(self, texts):
        return np.vstack([dense_features(t, self.vocab_words) for t in texts])

    def llr_matrix(self, texts):
        rows = []
        for t in texts:
            wi = self.word_vocab.encode(word_tokens(t))
            ci = self.class_vocab.encode(class_tokens(t))
            rows.append(np.concatenate([llr_features(self.lm_word_h, self.lm_word_a, wi),
                                        llr_features(self.lm_cls_h, self.lm_cls_a, ci)]))
        return np.vstack(rows)

    def component_scores(self, texts):
        """Returns dict of component outputs (logits / features)."""
        X = self.ngram_matrix(texts)
        a = self.ngram_clf.decision_function(X)
        D = self.dense_matrix(texts)
        pb = np.clip(self.style_clf.predict_proba(D)[:, 1], 1e-4, 1 - 1e-4)
        b = np.log(pb / (1 - pb))
        L = self.llr_matrix(texts)
        nwords = np.array([max(1, len(word_tokens(t))) for t in texts], dtype=float)
        return dict(ngram=a, style=b, llr=L, nwords=nwords, dense=D)

    @staticmethod
    def stack_features(comp, use=("ngram", "style", "llr")):
        loglen = np.log(comp["nwords"])
        cols = []
        if "ngram" in use:
            cols += [comp["ngram"], comp["ngram"] * loglen]
        if "style" in use:
            cols += [comp["style"], comp["style"] * loglen]
        if "llr" in use:
            cols += [comp["llr"][:, i] for i in range(comp["llr"].shape[1])]
            cols += [comp["llr"][:, 0] * loglen, comp["llr"][:, 8] * loglen]
        cols += [loglen]
        return np.column_stack(cols)

    def predict_proba(self, texts, comp=None):
        comp = comp or self.component_scores(texts)
        Z = self.stack_features(comp, self.meta.get("stack_use", ("ngram", "style", "llr")))
        return self.stacker.predict_proba(Z)[:, 1], comp

    # ---------- persistence ----------
    def save(self, path: Path | None = None):
        path = path or ARTIFACT_DIR / "detector.joblib"
        path.parent.mkdir(parents=True, exist_ok=True)
        state = dict(self.__dict__)
        for k in ("lm_word_h", "lm_word_a", "lm_cls_h", "lm_cls_a"):
            state[k] = state[k].state()
        state["word_vocab"] = self.word_vocab.itos[2:]
        state["class_vocab"] = self.class_vocab.itos[2:]
        joblib.dump(state, path, compress=3)

    @classmethod
    def load(cls, path: Path | None = None) -> "DetectorModel":
        path = path or ARTIFACT_DIR / "detector.joblib"
        s = joblib.load(path)
        for k in ("lm_word_h", "lm_word_a", "lm_cls_h", "lm_cls_a"):
            s[k] = NGramLM.from_state(s[k])
        s["word_vocab"] = Vocab(s["word_vocab"])
        s["class_vocab"] = Vocab(s["class_vocab"])
        return cls(**s)


FEATURE_NAMES = DENSE_NAMES
LLR_ALL_NAMES = [f"word_{n}" for n in LLR_NAMES] + [f"class_{n}" for n in LLR_NAMES]
