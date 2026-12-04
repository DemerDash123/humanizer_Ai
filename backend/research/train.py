"""Train the detection ensemble. Usage: python research/train.py"""
import json
import random
import time
from collections import Counter

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from common import DATA, length_bucket, load_corpus, sample_spans
from app.detection.features import class_tokens, word_tokens
from app.detection.model import DetectorModel, char_vec, word_vec
from app.detection.ngram_lm import NGramLM, Vocab

t0 = time.time()
rng = random.Random(7)
corpus = load_corpus()
train_docs = [r for r in corpus if r["split"] == "train"]
val_docs = [r for r in corpus if r["split"] == "val"]
print("train docs", len(train_docs), "val docs", len(val_docs))


def spans_of(docs):
    S = []
    for r in docs:
        for kind, t in sample_spans(r, rng):
            S.append(dict(text=t, label=r["label"], kind=kind, group=r["group"], domain=r["domain"]))
    return S


tr = spans_of(train_docs)
va = spans_of(val_docs)
print("train spans", len(tr), Counter(s["kind"] for s in tr), "val spans", len(va))
ytr = np.array([s["label"] for s in tr])
yva = np.array([s["label"] for s in va])
Ttr = [s["text"] for s in tr]
Tva = [s["text"] for s in va]

# ---- vocabularies & LMs (fit on training documents only) ----
wc = Counter()
for r in train_docs:
    wc.update(word_tokens(r["text"]))
vocab_words = {w for w, c in wc.items() if c >= 3}
word_vocab = Vocab([w for w, _ in wc.most_common(50000)])
cc = Counter()
for r in train_docs:
    cc.update(class_tokens(r["text"]))
class_vocab = Vocab(sorted(cc))
print("vocab", len(word_vocab), "classes", len(class_vocab), f"{time.time()-t0:.0f}s")


def fit_lm(docs, vocab, tok, order, min_count):
    seqs = [vocab.encode(tok(r["text"])) for r in docs]
    return NGramLM(order, len(vocab)).fit(seqs, min_count=min_count)


H = [r for r in train_docs if r["label"] == 0]
A = [r for r in train_docs if r["label"] == 1]
lm_word_h = fit_lm(H, word_vocab, word_tokens, 3, 2)
lm_word_a = fit_lm(A, word_vocab, word_tokens, 3, 2)
lm_cls_h = fit_lm(H, class_vocab, class_tokens, 4, 1)
lm_cls_a = fit_lm(A, class_vocab, class_tokens, 4, 1)
print("LMs fit", f"{time.time()-t0:.0f}s")

# ---- A: n-gram linear model ----
tfidf_w = TfidfTransformer(sublinear_tf=True).fit(word_vec.transform(Ttr))
tfidf_c = TfidfTransformer(sublinear_tf=True).fit(char_vec.transform(Ttr))
m = DetectorModel(tfidf_w, tfidf_c, None, None, vocab_words, word_vocab, class_vocab,
                  lm_word_h, lm_word_a, lm_cls_h, lm_cls_a)
Xtr = m.ngram_matrix(Ttr)
Xva = m.ngram_matrix(Tva)
best = None
for alpha in (3e-6, 1e-5, 3e-5):
    clf = SGDClassifier(loss="log_loss", alpha=alpha, max_iter=30, tol=1e-4, class_weight="balanced", random_state=0)
    clf.fit(Xtr, ytr)
    auc = roc_auc_score(yva, clf.decision_function(Xva))
    print(f"  ngram alpha={alpha} val AUC={auc:.4f}")
    if best is None or auc > best[0]:
        best = (auc, clf, alpha)
m.ngram_clf = best[1]
print("A done", f"{time.time()-t0:.0f}s")

# ---- B: stylometric GBDT ----
Dtr = m.dense_matrix(Ttr)
Dva = m.dense_matrix(Tva)
sw = np.where(ytr == 1, 0.5 / ytr.mean(), 0.5 / (1 - ytr.mean()))
m.style_clf = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.08, max_leaf_nodes=48,
                                             l2_regularization=1.0, random_state=0)
m.style_clf.fit(Dtr, ytr, sample_weight=sw)
print("  style val AUC", round(roc_auc_score(yva, m.style_clf.predict_proba(Dva)[:, 1]), 4), f"{time.time()-t0:.0f}s")

# ---- stacker on validation (out-of-sample for components) ----
comp = m.component_scores(Tva)
groups = np.array([s["group"] for s in va])
ablation = {}
for name, use in {"ngram": ("ngram",), "style": ("style",), "llr": ("llr",),
                  "ngram+style": ("ngram", "style"), "all": ("ngram", "style", "llr")}.items():
    Z = DetectorModel.stack_features(comp, use)
    oof = np.zeros(len(yva))
    for trn, tst in GroupKFold(n_splits=5).split(Z, yva, groups):
        lr = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced").fit(Z[trn], yva[trn])
        oof[tst] = lr.predict_proba(Z[tst])[:, 1]
    ablation[name] = round(float(roc_auc_score(yva, oof)), 4)
print("val OOF AUC by component set:", ablation)
use = max(ablation, key=ablation.get)
use_t = {"ngram": ("ngram",), "style": ("style",), "llr": ("llr",), "ngram+style": ("ngram", "style"),
         "all": ("ngram", "style", "llr")}[use]
Z = DetectorModel.stack_features(comp, use_t)
# no class_weight here: we want probabilities calibrated to the (approx. balanced) prior
m.stacker = LogisticRegression(C=1.0, max_iter=3000).fit(Z, yva)
pva = m.stacker.predict_proba(Z)[:, 1]

# ---- thresholds per length bucket (from validation) ----
nw = comp["nwords"]
thr = {}
for b in ("lt40", "40-100", "100-250", "250+"):
    msk = np.array([length_bucket(x) == b for x in nw])
    hum = pva[msk & (yva == 0)]
    ai = pva[msk & (yva == 1)]
    if len(hum) < 30 or len(ai) < 30:
        continue
    t_high = float(np.quantile(hum, 0.99))      # <=1% of validation human spans above
    t_low = float(min(np.quantile(ai, 0.10), np.quantile(hum, 0.95), t_high))  # <=10% AI below; top 5% of human -> uncertain
    thr[b] = dict(high=round(t_high, 4), low=round(t_low, 4), n_h=int(len(hum)), n_ai=int(len(ai)))
print("thresholds", json.dumps(thr, indent=1))

m.meta = dict(stack_use=use_t, ablation_val_auc=ablation, thresholds=thr, ngram_alpha=best[2],
              trained_on=dict(train_docs=len(train_docs), val_docs=len(val_docs), train_spans=len(tr)),
              version="1.0.0")
m.save()
print("saved", f"{time.time()-t0:.0f}s")
