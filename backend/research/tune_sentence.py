"""Tune sentence-level aggregation on VALIDATION mixed documents (never on test)."""
import random
from collections import defaultdict
import numpy as np
from joblib import Parallel, delayed
from common import load_corpus
import app.detection.engine as E
from app.detection.engine import Block
from app.detection.text_utils import sentences

rng = random.Random(9)
val = [r for r in load_corpus() if r["split"] == "val"]
g = defaultdict(dict)
for r in val:
    if r["domain"] in ("essay", "reuter", "arxiv", "peerread", "reddit", "wikihow", "wikipedia"):
        g[r["group"]].setdefault(r["label"], r)
pairs = [(x[0], x[1]) for x in g.values() if 0 in x and 1 in x]
rng.shuffle(pairs)
pairs = pairs[:300]


def mk(h, a, i):
    hs = [s.text for s in sentences(h["text"])]; as_ = [s.text for s in sentences(a["text"])]
    k = max(2, min(len(hs), len(as_)) // 2)
    parts = [(hs[:k], 0), (as_[:2 * k], 1), (hs[k:2 * k], 0)] if i % 3 == 0 else [(as_[:2 * k], 1), (hs[:2 * k], 0)] if i % 3 == 1 else [(hs[:2 * k], 0), (as_[:2 * k], 1)]
    bl, tr = [], {}
    for ss, lab in parts:
        if ss:
            b = Block(id=f"b{len(bl)}", text=" ".join(ss)); bl.append(b); tr[b.id] = lab
    return bl, tr


def run(blend, i, h, a):
    E.SENT_UNIT_BLEND = blend
    bl, tr = mk(h, a, i)
    r = E.analyze_blocks(bl, explain=False)
    return [(tr[s["block_id"]], s["label"], s["words"]) for s in r["sentences"]]


for blend in (0.0, 0.25, 0.5, 0.75):
    out = Parallel(n_jobs=4)(delayed(run)(blend, i, h, a) for i, (h, a) in enumerate(pairs))
    S = [x for o in out for x in o]
    y = np.array([x[0] for x in S]); lab = np.array([x[1] for x in S])
    print(f"blend={blend}: yellow_recall={np.mean(lab[y==1]=='ai'):.3f} yellow_prec={np.mean(y[lab=='ai']==1):.3f} "
          f"human_yellow={np.mean(lab[y==0]=='ai'):.4f} human_orange={np.mean(lab[y==0]=='uncertain'):.3f} ai_orange={np.mean(lab[y==1]=='uncertain'):.3f}")
