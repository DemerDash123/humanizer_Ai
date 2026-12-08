"""Step 3 of the transformer experiment (CPU): fit the ensemble+transformer combiner on VALIDATION spans,
set length-bucket thresholds with the same rule as calibrate.py, and report validation evidence.

Writes app/detection/artifacts/neural_combiner.json and research/results/neural_val.json.
"""
import json
import random
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve

from common import length_bucket, load_corpus, sample_spans
from app.detection.model import DetectorModel
from app.detection.neural import COMBINER_PATH, HF_ID, CachedScorer, Combiner

HERE = Path(__file__).resolve().parent
rng = random.Random(7)
m = DetectorModel.load()
val = [r for r in load_corpus() if r["split"] == "val"]
S = [(t, r["label"]) for r in val for _, t in sample_spans(r, rng)]
texts = [t for t, _ in S]
y = np.array([l for _, l in S])
p, comp = m.predict_proba(texts)
nl = CachedScorer(HERE / "neural" / "logits.npz").logits(texts)
ok = np.isfinite(nl)
print(f"val spans {len(S)}, with transformer score {ok.sum()}")
le = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
nw = comp["nwords"]


def tpr1(yy, ss):
    f, t, _ = roc_curve(yy, ss)
    return round(float(t[f <= 0.01].max()), 4)


weights, thr, report = {}, {}, {}
for b in ("lt40", "40-100", "100-250", "250+"):
    msk = ok & np.array([length_bucket(x) == b for x in nw])
    X = np.column_stack([le[msk], nl[msk]])
    yy = y[msk]
    # 5-fold out-of-fold estimate for an honest validation comparison, then refit on all of the bucket
    oof = np.zeros(len(yy))
    idx = np.arange(len(yy)); np.random.default_rng(0).shuffle(idx)
    for k in range(5):
        te = idx[k::5]; tr = np.setdiff1d(idx, te)
        oof[te] = LogisticRegression(C=1.0).fit(X[tr], yy[tr]).decision_function(X[te])
    lr = LogisticRegression(C=1.0).fit(X, yy)
    weights[b] = [round(float(lr.intercept_[0]), 5), round(float(lr.coef_[0][0]), 5), round(float(lr.coef_[0][1]), 5)]
    report[b] = dict(n=int(msk.sum()),
                     auc=dict(ensemble=round(float(roc_auc_score(yy, le[msk])), 4),
                              transformer=round(float(roc_auc_score(yy, nl[msk])), 4),
                              combined_oof=round(float(roc_auc_score(yy, oof)), 4)),
                     tpr_at_1pct_fpr=dict(ensemble=tpr1(yy, le[msk]), transformer=tpr1(yy, nl[msk]), combined_oof=tpr1(yy, oof)))
cb = Combiner(dict(weights=weights, thresholds={}))
pc = cb.combine(p, nl, nw)
for b in ("lt40", "40-100", "100-250", "250+"):
    msk = np.array([length_bucket(x) == b for x in nw])
    hum, ai = pc[msk & (y == 0)], pc[msk & (y == 1)]
    t_high = float(np.quantile(hum, 0.99))
    t_low = float(min(np.quantile(ai, 0.10), np.quantile(hum, 0.95), t_high))
    thr[b] = dict(high=round(t_high, 4), low=round(t_low, 4), n_h=int(len(hum)), n_ai=int(len(ai)))
spec = dict(model=HF_ID, weights=weights, thresholds=thr,
            rule="per-bucket logistic regression on [ensemble logit, transformer logit] fit on validation spans; "
                 "thresholds: high = 99th pct of human validation scores, low = min(10th pct AI, 95th pct human)",
            validation=report)
COMBINER_PATH.write_text(json.dumps(spec, indent=1))
(HERE / "results").mkdir(exist_ok=True)
(HERE / "results" / "neural_val.json").write_text(json.dumps(report, indent=1))
print(json.dumps(report, indent=1))
print("weights", weights)
print("thresholds", thr)
