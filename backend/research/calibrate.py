"""Recompute length-bucket decision thresholds on validation spans (same rule as train.py)."""
import json
import random
import numpy as np
from common import length_bucket, load_corpus, sample_spans
from app.detection.model import DetectorModel

rng = random.Random(7)
m = DetectorModel.load()
val = [r for r in load_corpus() if r["split"] == "val"]
S = [(t, r["label"]) for r in val for _, t in sample_spans(r, rng)]
p, comp = m.predict_proba([t for t, _ in S])
y = np.array([l for _, l in S])
thr = {}
for b in ("lt40", "40-100", "100-250", "250+"):
    msk = np.array([length_bucket(x) == b for x in comp["nwords"]])
    hum, ai = p[msk & (y == 0)], p[msk & (y == 1)]
    t_high = float(np.quantile(hum, 0.99))
    t_low = float(min(np.quantile(ai, 0.10), np.quantile(hum, 0.95), t_high))
    thr[b] = dict(high=round(t_high, 4), low=round(t_low, 4), n_h=int(len(hum)), n_ai=int(len(ai)))
m.meta["thresholds"] = thr
m.meta["threshold_rule"] = "high = 99th percentile of validation human span scores (<=1% FPR per length bucket); low = min(10th pct of AI, 95th pct of human)"
m.save()
print(json.dumps(thr, indent=1))
