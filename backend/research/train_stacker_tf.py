"""Add a neural component to the shipped detector: new stacker + thresholds, classic stack kept as fallback.

The n-gram, stylometric and LM components (A/B/C) are reused unchanged. On validation spans (and on spans
of AI text from 2026 chatbots, where the classic components are weakest) we compare by grouped
out-of-fold AUC:  classic | neural only | classic + neural, then fit the chosen stacker on everything.

Thresholds follow the original rule per length bucket: "high" (yellow / likely AI) = 99th percentile of
validation HUMAN span scores, so the human false-positive budget stays ~1%; "low" (likely human) =
min(10th percentile of AI spans, 95th percentile of human spans).

Usage (Colab, TextLens environment):
  TEXTLENS_RESEARCH_NEURAL=torch:/content/bench/onnx/<name> \\
      python research/train_stacker_tf.py --tf-dir /content/bench/onnx/<name>
Writes app/detection/artifacts/detector.joblib (classic model kept inside as fallback) and copies the
ONNX model, tokenizer and detector.json into app/detection/artifacts/transformer/.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import time
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

import neural_research
from common import DATA, length_bucket, load_corpus, sample_spans
from app.detection import transformer as tfm
from app.detection.model import ARTIFACT_DIR, DetectorModel


def in_ft_val_group(g: str, frac=0.1) -> bool:
    """Same rule as finetune_neural.in_val_group: questions the fine-tuned model never trained on."""
    return int(hashlib.sha1(("ftval:" + g).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF < frac


def spans(docs, rng):
    out = []
    for r in docs:
        for kind, t in sample_spans(r, rng):
            out.append(dict(text=t, label=r["label"], kind=kind, group=r["group"], src=r.get("src", "val"),
                            domain=r.get("domain") or r.get("generator", "")))
    return out


def tpr_at(y, s, fpr=0.01):
    h = np.sort(s[y == 0])
    t = h[int(np.ceil((1 - fpr) * len(h))) - 1]
    return float((s[y == 1] > t).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tf-dir", required=True)
    ap.add_argument("--modern-weight", type=float, default=1.0, help="sample weight of 2026-chatbot spans")
    ap.add_argument("--version", default="2.0.0")
    ap.add_argument("--force-neural", action="store_true", help="use classic+neural even if it does not win (tests)")
    ap.add_argument("--modern-subset", choices=("ftval", "all"), default="ftval",
                    help="ftval: only 2026-chatbot questions held out from fine-tuning (no train/score leak)")
    ap.add_argument("--cautious-cap", type=float, default=None,
                    help="also store a second, stricter threshold set (TEXTLENS_DETECTOR_CAUTIOUS=true) that keeps every "
                         "validation domain's human false-positive rate at or below this, e.g. 0.03")
    ap.add_argument("--domain-fpr-cap", type=float, default=None,
                    help="also keep the human false-positive rate of EVERY validation domain at or below this "
                         "(e.g. 0.03), not only the overall 1%%; raises the 'likely AI' threshold where needed")
    a = ap.parse_args()
    t0 = time.time()
    tf_dir = Path(a.tf_dir)
    det = neural_research.from_env() or neural_research.install("onnx", tf_dir)
    print("neural backend:", type(det).__name__, det.cfg.get("name"))

    m = DetectorModel.load()
    assert not m.neural_in_stack(), "start from the classic model (git checkout the 1.x detector.joblib)"
    rng = random.Random(7)
    corpus = load_corpus()
    val = [r for r in corpus if r["split"] == "val"]
    modern = [json.loads(l) for l in open(DATA / "modern_train.jsonl", encoding="utf-8")]
    if a.modern_subset == "ftval":
        modern = [r for r in modern if in_ft_val_group(r["group"])]
    for r in modern:
        r["src"] = "modern"
    S = spans(val, rng) + spans(modern, rng)
    y = np.array([s["label"] for s in S])
    src = np.array([s["src"] for s in S])
    dom = np.array([s["domain"] for s in S])
    groups = np.array([s["group"] for s in S])
    T = [s["text"] for s in S]
    print("spans", len(S), Counter(src), Counter(s["kind"] for s in S), f"{time.time()-t0:.0f}s")

    comp = m.component_scores(T)
    comp["tf"] = det.logits(T)
    print("components scored", f"{time.time()-t0:.0f}s")
    w = np.where(src == "modern", a.modern_weight, 1.0)
    classic_use = tuple(m.meta["stack_use"])
    options = {"classic": classic_use, "neural_only": ("tf",), "classic+neural": classic_use + ("tf",)}
    report = {}
    for name, use in options.items():
        Z = DetectorModel.stack_features(comp, use)
        oof = np.zeros(len(y))
        for trn, tst in GroupKFold(n_splits=5).split(Z, y, groups):
            lr = LogisticRegression(C=1.0, max_iter=4000, class_weight="balanced")
            lr.fit(Z[trn], y[trn], sample_weight=w[trn])
            oof[tst] = lr.predict_proba(Z[tst])[:, 1]
        vm = src == "val"
        mm = (src == "modern") | ((src == "val") & (y == 0))   # modern AI vs validation humans
        report[name] = dict(oof_auc_val=round(float(roc_auc_score(y[vm], oof[vm])), 4),
                            oof_auc_modern_vs_human=round(float(roc_auc_score(y[mm], oof[mm])), 4),
                            tpr_at_1pct_fpr_val=round(tpr_at(y[vm], oof[vm]), 4),
                            tpr_at_1pct_fpr_modern=round(tpr_at(y[mm], oof[mm]), 4))
        print(name, report[name])
    # choose: best modern recall at 1% FPR without losing more than 0.002 validation AUC vs classic
    ok = [k for k in options if report[k]["oof_auc_val"] >= report["classic"]["oof_auc_val"] - 0.002]
    best = max(ok, key=lambda k: (report[k]["tpr_at_1pct_fpr_modern"], report[k]["oof_auc_val"]))
    if a.force_neural:
        best = "classic+neural"
    use = options[best]
    print("chosen stack:", best, use)
    if "tf" not in use:
        print("The neural component did not help on validation: keeping the classic model.")
        (Path(__file__).parent / "results" / "stacker_tf_report.json").write_text(json.dumps(dict(report=report, chosen=best), indent=1))
        return

    Z = DetectorModel.stack_features(comp, use)
    stacker = LogisticRegression(C=1.0, max_iter=4000).fit(Z, y, sample_weight=w)
    p = stacker.predict_proba(Z)[:, 1]
    def make_thresholds(cap):
        """Per length bucket. high: 99th percentile of validation human scores, raised where needed so that no
        validation domain has more than `cap` of its human spans above it (cap=None: no per-domain limit)."""
        out = {}
        for b in ("lt40", "40-100", "100-250", "250+"):
            msk = np.array([length_bucket(x) == b for x in comp["nwords"]])
            hum = p[msk & (y == 0) & (src == "val")]
            ai = p[msk & (y == 1)]
            if len(hum) < 30 or len(ai) < 30:
                continue
            t_high, capped_by = float(np.quantile(hum, 0.99)), None
            if cap is not None:
                for d in sorted(set(dom[msk & (y == 0) & (src == "val")])):
                    hd = p[msk & (y == 0) & (src == "val") & (dom == d)]
                    if len(hd) >= 50 and float(np.quantile(hd, 1 - cap)) > t_high:
                        t_high, capped_by = float(np.quantile(hd, 1 - cap)), d
            t_low = float(min(np.quantile(ai, 0.10), np.quantile(hum, 0.95), t_high))
            out[b] = dict(high=round(t_high, 4), low=round(t_low, 4), n_h=int(len(hum)), n_ai=int(len(ai)))
            if capped_by:
                out[b]["raised_for_domain"] = capped_by
        return out

    # human false positives (score above "high") per validation domain, and AI caught, at given thresholds
    vh = (y == 0) & (src == "val")

    def at(th):
        hi = np.array([th.get(length_bucket(n), {}).get("high", 1.1) for n in comp["nwords"]])
        flag = p > hi
        fd = {d: round(float(flag[vh & (dom == d)].mean()), 4) for d in sorted(set(dom[vh])) if (vh & (dom == d)).sum() >= 50}
        ca = dict(val=round(float(flag[(y == 1) & (src == "val")].mean()), 4), human_overall=round(float(flag[vh].mean()), 4),
                  modern=round(float(flag[(y == 1) & (src == "modern")].mean()), 4) if (src == "modern").any() else None,
                  worst_domain=max(fd.values()) if fd else None)
        return fd, ca

    thr = make_thresholds(a.domain_fpr_cap)
    fpr_dom, caught = at(thr)
    print("thresholds", json.dumps(thr))
    print("validation human flagged by domain", json.dumps(fpr_dom), "AI caught", json.dumps(caught))
    thr_cautious, cautious = None, None
    if a.cautious_cap is not None:
        thr_cautious = make_thresholds(a.cautious_cap)
        fd_c, ca_c = at(thr_cautious)
        cautious = dict(ca_c, by_domain=fd_c, cap=a.cautious_cap)
        print("cautious thresholds", json.dumps(thr_cautious))
        print("cautious: human flagged by domain", json.dumps(fd_c), "AI caught", json.dumps(ca_c))

    m.stacker_classic = m.stacker
    m.meta["classic"] = dict(stack_use=list(classic_use), thresholds=m.meta["thresholds"], version=m.meta.get("version"))
    m.stacker = stacker
    m.meta.update(stack_use=list(use), thresholds=thr, version=a.version,
                  neural=dict(name=det.cfg.get("name"), source=det.cfg.get("source"), max_len=det.cfg.get("max_len")),
                  stacker_tf_report=report, trained_on_modern=len(modern),
                  threshold_rule="high = 99th percentile of validation human span scores" +
                                 (f", raised where needed so that no validation domain has more than "
                                  f"{a.domain_fpr_cap:.0%} of its human spans above it" if a.domain_fpr_cap is not None else "") +
                                 "; low = min(10th pct of AI spans incl. 2026 chatbots, 95th pct of human)",
                  validation_fpr_by_domain=fpr_dom, validation_ai_caught=caught,
                  thresholds_cautious=thr_cautious, validation_cautious=cautious)
    m.save()
    dest = ARTIFACT_DIR / "transformer"
    dest.mkdir(parents=True, exist_ok=True)
    for f in ("model.onnx", "tokenizer.json", "detector.json"):
        shutil.copy(tf_dir / f, dest / f)
    (Path(__file__).parent / "results").mkdir(exist_ok=True)
    (Path(__file__).parent / "results" / "stacker_tf_report.json").write_text(
        json.dumps(dict(report=report, chosen=best, thresholds=thr, domain_fpr_cap=a.domain_fpr_cap,
                        validation_fpr_by_domain=fpr_dom, validation_ai_caught=caught,
                        thresholds_cautious=thr_cautious, validation_cautious=cautious), indent=1))
    tfm.reset_for_tests(None, tried=False)
    print("saved", f"{time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
