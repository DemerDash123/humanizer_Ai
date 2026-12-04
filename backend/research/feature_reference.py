"""Store per-class medians of interpretable features (validation docs) for UI explanations."""
import random
import numpy as np
from common import load_corpus, truncate_words
from app.detection.model import DetectorModel
from app.detection.features import DENSE_NAMES

m = DetectorModel.load()
val = [r for r in load_corpus() if r["split"] == "val"]
random.Random(3).shuffle(val)
val = val[:3000]
D = m.dense_matrix([truncate_words(r["text"]) for r in val])
y = np.array([r["label"] for r in val])
ref = {}
for i, n in enumerate(DENSE_NAMES):
    ref[n] = dict(human_median=float(np.median(D[y == 0, i])), ai_median=float(np.median(D[y == 1, i])))
m.meta["feature_reference"] = ref
m.save()
print({k: ref[k] for k in ["sent_len_cv", "mattr", "contraction_rate", "oov_rate", "marker_rate", "transition_start_rate"]})
