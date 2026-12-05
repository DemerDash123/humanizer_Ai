"""Full evaluation of the shipped detection pipeline (the same code path the app uses).

Writes research/results/*.json and prints a summary. Usage: python research/evaluate.py
"""
import json
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score

import neural_research
from common import DATA, load_corpus
from app.detection.engine import Block, analyze_blocks, get_model
from app.detection.text_utils import sentences, word_count
from app.services.extraction import blocks_from_plain

OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)
rng = random.Random(42)
import os
LI = Path(os.environ.get("DATA_ROOT", "/home/user")) / "weixin-liang/chatgpt-detector-bias/Data_and_Results"
# Research runs may score the neural component on a GPU (same tokenization/piecing as the shipped int8 model);
# then documents run in threads of one process so they share the GPU model.
RESEARCH_DET = neural_research.from_env()
PAR = dict(n_jobs=3, backend="threading") if RESEARCH_DET is not None else dict(n_jobs=4)
PERTURB_LEVELS = {0, 2, 5, 10}


def to_blocks(text):
    return [Block(id=b.id, text=b.text, kind=b.kind) for b in blocks_from_plain(text)]


def run_doc(text):
    r = analyze_blocks(to_blocks(text), explain=False)
    return dict(score=r["ai_score"] / 100, verdict=r["verdict"], ai_frac=r["ai_fraction"] / 100, words=r["total_words"])


def batch(texts):
    return Parallel(batch_size=16, **PAR)(delayed(run_doc)(t) for t in texts)


def binary_metrics(y, s, thr):
    y, s = np.asarray(y), np.asarray(s)
    p = s >= thr
    tp, fp = int(((p == 1) & (y == 1)).sum()), int(((p == 1) & (y == 0)).sum())
    tn, fn = int(((p == 0) & (y == 0)).sum()), int(((p == 0) & (y == 1)).sum())
    prec = tp / max(1, tp + fp); rec = tp / max(1, tp + fn)
    return dict(n=len(y), accuracy=round((tp + tn) / max(1, len(y)), 4), precision=round(prec, 4), recall=round(rec, 4),
                f1=round(2 * prec * rec / max(1e-9, prec + rec), 4), fpr=round(fp / max(1, fp + tn), 4),
                fnr=round(fn / max(1, fn + tp), 4), tp=tp, fp=fp, tn=tn, fn=fn,
                auc=round(float(roc_auc_score(y, s)), 4) if len(set(y)) == 2 else None)


def verdict_metrics(y, verdicts):
    """Three-way (abstaining) evaluation: AI flag = likely_ai or mixed."""
    y = np.asarray(y)
    v = np.asarray(verdicts)
    flag = np.isin(v, ["likely_ai", "mixed"])
    human = v == "likely_human"
    decided = flag | human
    out = dict(distribution={k: int(c) for k, c in Counter(verdicts).items()})
    if (y == 0).any():
        out["human_flagged_rate"] = round(float(flag[y == 0].mean()), 4)          # false accusation rate
        out["human_flagged_likely_ai_rate"] = round(float((v[y == 0] == "likely_ai").mean()), 4)
        out["human_cleared_rate"] = round(float(human[y == 0].mean()), 4)
    if (y == 1).any():
        out["ai_flagged_rate"] = round(float(flag[y == 1].mean()), 4)
        out["ai_cleared_as_human_rate"] = round(float(human[y == 1].mean()), 4)
    out["coverage"] = round(float(decided.mean()), 4)
    if decided.any() and len(set(y)) == 2:
        out["accuracy_on_decided"] = round(float(((flag & (y == 1)) | (human & (y == 0)))[decided].mean()), 4)
    return out


def ece(y, s, bins=10):
    y, s = np.asarray(y), np.asarray(s)
    edges = np.linspace(0, 1, bins + 1)
    e, rows = 0.0, []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (s >= lo) & (s < hi if hi < 1 else s <= hi)
        if m.sum() == 0:
            continue
        conf, acc = s[m].mean(), y[m].mean()
        e += m.mean() * abs(conf - acc)
        rows.append(dict(bin=f"{lo:.1f}-{hi:.1f}", n=int(m.sum()), mean_score=round(float(conf), 3), frac_ai=round(float(acc), 3)))
    return round(float(e), 4), rows


t0 = time.time()
model = get_model()
corpus = load_corpus()
results = {}
DOC_THR = 0.5  # used only for threshold-based binary metrics; product verdicts use the length-aware bands

# ------------------------------------------------------------------ 1. in-distribution test split
test = [r for r in corpus if r["split"] == "test"]
print("test docs", len(test))
preds = batch([r["text"] for r in test])
y = [r["label"] for r in test]
s = [p["score"] for p in preds]
results["test_overall"] = dict(binary_at_0_5=binary_metrics(y, s, DOC_THR), verdicts=verdict_metrics(y, [p["verdict"] for p in preds]))
e, rows = ece(y, s)
results["test_calibration"] = dict(ece=e, bins=rows)
# breakdowns
by = defaultdict(list)
for r, p in zip(test, preds):
    by[("domain", r["domain"])].append((r["label"], p))
    if r["label"] == 1:
        by[("generator", r["generator"])].append((r["label"], p))
    nb = "<100" if p["words"] < 100 else "100-250" if p["words"] < 250 else "250+"
    by[("length", nb)].append((r["label"], p))
br = {}
for (kind, key), items in sorted(by.items()):
    yy = [a for a, _ in items]; pp = [b for _, b in items]
    br[f"{kind}:{key}"] = dict(n=len(items), n_human=yy.count(0), n_ai=yy.count(1),
                              binary=binary_metrics(yy, [x["score"] for x in pp], DOC_THR),
                              verdicts=verdict_metrics(yy, [x["verdict"] for x in pp]))
results["test_breakdown"] = br
print("test done", f"{time.time()-t0:.0f}s", results["test_overall"]["binary_at_0_5"])

# ------------------------------------------------------------------ 2. held-out sets
def eval_set(name, recs, cap=None):
    recs = list(recs)
    rng.shuffle(recs)
    if cap:
        recs = recs[:cap]
    pr = batch([r["text"] for r in recs])
    yy = [r["label"] for r in recs]
    out = dict(n=len(recs), n_human=yy.count(0), n_ai=yy.count(1),
               mean_score=round(float(np.mean([p["score"] for p in pr])), 4),
               binary_at_0_5=binary_metrics(yy, [p["score"] for p in pr], DOC_THR),
               verdicts=verdict_metrics(yy, [p["verdict"] for p in pr]))
    results.setdefault("heldout", {})[name] = out
    print(name, out["n"], out["verdicts"], f"{time.time()-t0:.0f}s")
    return recs, pr


for split in ["ood_generator", "ood_domain"]:
    recs = [r for r in corpus if r["split"] == split]
    # per generator / mixed sample
    gens = defaultdict(list)
    for r in recs:
        gens[r["generator"] if r["label"] == 1 else "human"].append(r)
    for g, rr in gens.items():
        eval_set(f"{split}:{g}", rr, cap=800)
for split in ["heldout_nonnative", "heldout_humanized", "heldout_liang", "heldout_ai_polished", "heldout_ai_selfedit", "heldout_gptzero"]:
    recs = [r for r in corpus if r["split"] == split]
    eval_set(split, recs)
# AI text from 2026 chatbots (questions never used for training the stacker) + a few texts by Claude Opus 5.5
mt = DATA / "modern_test.jsonl"
if mt.exists():
    modern = [json.loads(l) for l in open(mt, encoding="utf-8")]
    eval_set("modern_2026:all_seven_chatbots", modern)
    for g in sorted({r["generator"] for r in modern}):
        eval_set(f"modern_2026:{g}", [r for r in modern if r["generator"] == g])
probe = Path(__file__).resolve().parent / "probe_texts.json"
if probe.exists():
    eval_set("claude_opus_5.5_probe", [dict(text=x["text"], label=x["label"]) for x in json.loads(probe.read_text())])
# learner-English human docs inside the regular test split
for dom in ["ets", "pelic", "lang8", "bawe"]:
    eval_set(f"test_human:{dom}", [r for r in test if r["domain"] == dom])

# ------------------------------------------------------------------ 3. commercial baselines on Liang et al. sets (scores recorded by Liang et al., 2023)
base = {}
for sub, lab in [("Human_Data/TOEFL_real_91", 0), ("Human_Data/CollegeEssay_real_70", 0), ("Human_Data/CS224N_real_145", 0),
                 ("Human_Data/HewlettStudentEssay_real_88", 0), ("GPT_Data/CollegeEssay_gpt3_31", 1), ("GPT_Data/CS224N_gpt3_145", 1),
                 ("GPT_Data/CollegeEssay_gpt3PromptEng_31", 1), ("GPT_Data/CS224N_gpt3PromptEng_145", 1)]:
    d = LI / sub
    texts = [x["document"] for x in json.load(open(d / "data.json"))]
    ours = batch(texts)
    row = {"TextLens (ours) flag rate": round(float(np.mean([p["verdict"] in ("likely_ai", "mixed") for p in ours])), 4),
           "TextLens (ours) score>=0.5 rate": round(float(np.mean([p["score"] >= 0.5 for p in ours])), 4)}
    for det in ["GPTZero", "OriginalityAI", "HFOpenAI", "Crossplag", "Quil", "Sapling", "ZeroGPT"]:
        f = d / f"{det}.json"
        if f.exists():
            sc = []
            for x in json.load(open(f)):
                try:
                    sc.append(float(x["score"]))
                except (KeyError, TypeError, ValueError):
                    pass
            if sc:
                row[f"{det} (2023) score>=0.5 rate"] = round(float(np.mean([v >= 0.5 for v in sc])), 4)
    base[f"{sub} [{'human' if lab == 0 else 'AI'}] n={len(texts)}"] = row
results["liang_baselines"] = base
print("baselines done", f"{time.time()-t0:.0f}s")

# ------------------------------------------------------------------ 4. component ablation on test docs (single-model baselines)
from app.detection.model import DetectorModel
from common import truncate_words
sub = rng.sample(test, min(2500, len(test)))
T = [truncate_words(r["text"]) for r in sub]
yy = np.array([r["label"] for r in sub])
comp = model.component_scores(T)
abl = {}
abl["ngram_only (logit)"] = round(float(roc_auc_score(yy, comp["ngram"])), 4)
abl["stylometric_only"] = round(float(roc_auc_score(yy, comp["style"])), 4)
abl["ngram_LM_llr_mean_only (perplexity-style)"] = round(float(roc_auc_score(yy, comp["llr"][:, 0])), 4)
abl["word_class_LM_llr_mean_only (syntactic)"] = round(float(roc_auc_score(yy, comp["llr"][:, 8])), 4)
abl["human_LM_perplexity_only"] = round(float(roc_auc_score(yy, -comp["llr"][:, 5])), 4)
p, _ = model.predict_proba(T, comp)
abl["ensemble (shipped)"] = round(float(roc_auc_score(yy, p)), 4)
results["ablation_test_doc_auc"] = abl
print("ablation", abl)

# ------------------------------------------------------------------ 5. robustness: Ghostbuster perturbations
pert = [x for x in (json.loads(l) for l in open(DATA / "perturb.jsonl")) if x["level"] in PERTURB_LEVELS]
pr = batch([x["text"] for x in pert])
pb = defaultdict(lambda: defaultdict(list))
for x, p in zip(pert, pr):
    pb[x["ptype"]][x["level"]].append((x["label"], p))
rob = {}
for pt, lv in pb.items():
    rob[pt] = {}
    for L in sorted(lv):
        items = lv[L]
        yy = [a for a, _ in items]
        sc = [b["score"] for _, b in items]
        rob[pt][L] = dict(auc=round(float(roc_auc_score(yy, sc)), 4) if len(set(yy)) == 2 else None,
                          ai_flagged=round(float(np.mean([b["verdict"] in ("likely_ai", "mixed") for a, b in items if a == 1])), 4),
                          human_flagged=round(float(np.mean([b["verdict"] in ("likely_ai", "mixed") for a, b in items if a == 0])), 4))
results["perturbation_robustness"] = rob
print("perturb done", f"{time.time()-t0:.0f}s")

# ------------------------------------------------------------------ 6. mixed documents: sentence / paragraph localisation
groups = defaultdict(dict)
for r in test:
    if r["domain"] in ("essay", "reuter", "arxiv", "peerread", "reddit", "wikihow", "wikipedia"):
        groups[r["group"]].setdefault(r["label"], r)
pairs = [(g[0], g[1]) for g in groups.values() if 0 in g and 1 in g]
rng.shuffle(pairs)
pairs = pairs[:600]


def make_mixed(h, a, pattern):
    hs = [s.text for s in sentences(h["text"])]
    as_ = [s.text for s in sentences(a["text"])]
    blocks, truth = [], []
    def para(sents, lab, idx):
        if not sents:
            return
        t = " ".join(sents)
        blocks.append(Block(id=f"b{len(blocks)}", text=t, kind="paragraph"))
        truth.append(lab)
    k = max(2, min(len(hs), len(as_)) // 2)
    if pattern == "H-A-H":
        para(hs[:k], 0, 0); para(as_[:2 * k], 1, 1); para(hs[k:2 * k], 0, 2)
    elif pattern == "A-H":
        para(as_[:2 * k], 1, 0); para(hs[:2 * k], 0, 1)
    else:  # H-A
        para(hs[:2 * k], 0, 0); para(as_[:2 * k], 1, 1)
    return blocks, truth


def run_mixed(args):
    h, a, pat = args
    blocks, truth = make_mixed(h, a, pat)
    r = analyze_blocks(blocks, explain=False)
    tb = {b.id: t for b, t in zip(blocks, truth)}
    sent = [(tb[s["block_id"]], s["score"], s["label"], s["words"], s["evidence"]) for s in r["sentences"]]
    return dict(verdict=r["verdict"], sent=sent, ai_frac=r["ai_fraction"] / 100,
                true_frac=sum(word_count(b.text) for b, t in zip(blocks, truth) if t) / max(1, sum(word_count(b.text) for b in blocks)))


pats = ["H-A-H", "A-H", "H-A"]
mixed = Parallel(batch_size=8, **PAR)(delayed(run_mixed)((h, a, pats[i % 3])) for i, (h, a) in enumerate(pairs))
S = [x for m in mixed for x in m["sent"]]
yt = np.array([x[0] for x in S]); sc = np.array([x[1] for x in S]); lab = np.array([x[2] for x in S]); ww = np.array([x[3] for x in S])
flag = lab == "ai"
results["mixed_documents"] = dict(
    n_docs=len(mixed),
    verdicts=dict(Counter(m["verdict"] for m in mixed)),
    sentence_auc=round(float(roc_auc_score(yt, sc)), 4),
    sentence_word_weighted_auc=round(float(roc_auc_score(yt, sc, sample_weight=ww)), 4),
    sentence_yellow_precision=round(float(yt[flag].mean()), 4) if flag.any() else None,
    sentence_yellow_recall=round(float(flag[yt == 1].mean()), 4),
    sentence_human_false_flag_rate=round(float(flag[yt == 0].mean()), 4),
    sentence_orange_rate_human=round(float((lab[yt == 0] == "uncertain").mean()), 4),
    sentence_orange_rate_ai=round(float((lab[yt == 1] == "uncertain").mean()), 4),
    ai_fraction_mae=round(float(np.mean([abs(m["ai_frac"] - m["true_frac"]) for m in mixed])), 4),
)
print("mixed", results["mixed_documents"])

# pure documents: sentence-level false-flag rate in fully human test docs
results["meta"] = dict(model_version=model.meta.get("version"), thresholds=model.active_meta().get("thresholds"),
                       val_ablation=model.meta.get("ablation_val_auc"), seconds=round(time.time() - t0),
                       neural=dict(model.meta.get("neural") or {}, active=model.neural_active(),
                                   backend=type(RESEARCH_DET).__name__ if RESEARCH_DET is not None else "int8 ONNX on CPU"),
                       stacker_tf_report=model.meta.get("stacker_tf_report"),
                       classic_thresholds=(model.meta.get("classic") or {}).get("thresholds"),
                       threshold_rule=model.meta.get("threshold_rule"),
                       validation_fpr_by_domain=model.meta.get("validation_fpr_by_domain"),
                       validation_ai_caught=model.meta.get("validation_ai_caught"),
                       thresholds_cautious=model.meta.get("thresholds_cautious"),
                       validation_cautious=model.meta.get("validation_cautious"))
json.dump(results, open(OUT / "evaluation.json", "w"), indent=1)
print("saved", f"{time.time()-t0:.0f}s")
