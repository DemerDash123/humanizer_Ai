"""Fine-tune a small transformer detector on TextLens's training split + AI text from 2026 chatbots (GPU).

Training data
  * TextLens corpus, split == "train" only (human + 2023-era AI; same leak-free groups as the classic model)
  * research/data/modern_train.jsonl (eli5 2026 chatbots, train+validation questions) minus held-out generators
Spans of every length the app scores (sentence windows, paragraphs, documents) via common.sample_spans.
Validation: TextLens validation split + 10% of the modern questions (by question group), for picking the
checkpoint. --holdout-gens removes whole chatbots from training so the benchmark can measure how the model
handles chatbots it has never seen.

Usage (Colab):  python research/finetune_neural.py --base tabularisai/ai-text-detection --out /content/ft/tabularis_ft \
                    --holdout-gens x-ai/grok-4.6,openai/gpt-5.6-luna-pro
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import time
import unicodedata
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from common import DATA, load_corpus, sample_spans  # noqa: E402
from app.detection.textnorm import normalize_text  # noqa: E402

NORMALIZE = "NFKC_WS"


def nfkc(t):
    return normalize_text(t, NORMALIZE)


def in_val_group(g: str, frac=0.1) -> bool:
    return int(hashlib.sha1(("ftval:" + g).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF < frac


ML_CATS = ("cs.CL", "cs.LG", "cs.AI", "stat.ML", "cs.CV", "cs.IR", "cs.NE")


def _key(t: str) -> str:
    return " ".join(t.lower().split())[:150]


def arxiv_human(n: int, corpus) -> list[dict]:
    """Human-written machine-learning abstracts (arXiv, 2020 or earlier: before chatbots), CC0.
    Teaches that the *topic* (ML/NLP abstracts) is not itself a sign of AI. Deduplicated against every
    TextLens text, including all evaluation sets, so nothing leaks into testing."""
    if n <= 0:
        return []
    from datasets import load_dataset
    seen = {_key(r["text"]) for r in corpus}
    out = []
    ds = load_dataset("gfissore/arxiv-abstracts-2021", split="train", streaming=True)
    for row in ds:
        rid = str(row.get("id") or "")
        yymm = rid.split(".")[0] if "." in rid and rid[:4].isdigit() else ""
        if not yymm or int(yymm[:2]) > 20:          # new-style ids only, 2020 or earlier
            continue
        cats = row.get("categories") or ""
        cats = cats if isinstance(cats, str) else " ".join(cats)
        if not any(c in cats.split() for c in ML_CATS):
            continue
        text = " ".join((row.get("abstract") or "").split())
        if len(text.split()) < 60 or _key(text) in seen:
            continue
        seen.add(_key(text))
        out.append(dict(text=text, label=0, group=f"arxivml:{rid}"))
        if len(out) >= n:
            break
    print(f"arxiv human ML abstracts: {len(out)}", flush=True)
    return out


def build(holdout: set[str], seed=11, short_cap=None, n_arxiv=0):
    rng = random.Random(seed)
    corpus = load_corpus()
    modern = [json.loads(l) for l in open(DATA / "modern_train.jsonl", encoding="utf-8")]
    tr, va = [], []
    for r in arxiv_human(n_arxiv, corpus):
        dest = va if in_val_group(r["group"]) else tr
        for kind, t in sample_spans(r, rng):
            dest.append((t, 0, "arxivml", kind, "arxivml"))
    for r in corpus:
        if r["split"] not in ("train", "val"):
            continue
        dest = tr if r["split"] == "train" else va
        for kind, t in sample_spans(r, rng):
            dest.append((t, r["label"], "classic", kind, r.get("domain", "")))
    for r in modern:
        if r["generator"] in holdout:
            continue
        dest = va if in_val_group(r["group"]) else tr
        for kind, t in sample_spans(r, rng):
            dest.append((t, 1, "modern", kind, r["generator"]))
    rng.shuffle(tr)
    return tr, va


class Head(torch.nn.Module):
    """Wraps any sequence classifier so that it returns one AI logit."""

    def __init__(self, base: str, ai_index: int | None):
        super().__init__()
        cfg = AutoConfig.from_pretrained(base)
        kw = dict(reference_compile=False) if getattr(cfg, "model_type", "") == "modernbert" and hasattr(cfg, "reference_compile") else {}
        if getattr(cfg, "num_labels", 2) in (1, 2) and getattr(cfg, "architectures", None) and \
                any("SequenceClassification" in a for a in cfg.architectures):
            self.m = AutoModelForSequenceClassification.from_pretrained(base, **kw)
        else:  # plain encoder: new single-logit head
            self.m = AutoModelForSequenceClassification.from_pretrained(base, num_labels=1, **kw)
        n = self.m.config.num_labels
        self.ai_index = None if n == 1 else (1 if ai_index is None else ai_index)

    def forward(self, input_ids, attention_mask):
        lg = self.m(input_ids=input_ids, attention_mask=attention_mask).logits.float()
        if self.ai_index is None:
            return lg.squeeze(-1)
        ai = self.ai_index
        lp = torch.log_softmax(lg, -1)
        return lp[:, ai] - torch.logsumexp(torch.cat([lp[:, :ai], lp[:, ai + 1:]], -1), -1)


def batches(items, tok, bs, max_len, shuffle_rng=None):
    idx = list(range(len(items)))
    # bucket by length for speed, keep randomness between buckets
    idx.sort(key=lambda i: len(items[i][0]))
    chunks = [idx[i:i + bs] for i in range(0, len(idx), bs)]
    if shuffle_rng:
        shuffle_rng.shuffle(chunks)
    for ch in chunks:
        enc = tok([nfkc(items[i][0]) for i in ch], truncation=True, max_length=max_len, padding=True, return_tensors="pt")
        y = torch.tensor([float(items[i][1]) for i in ch])
        yield ch, enc, y


@torch.no_grad()
def predict(model, items, tok, bs, max_len, dev):
    model.eval()
    out = np.zeros(len(items), dtype=np.float32)
    for ch, enc, _ in batches(items, tok, bs * 2, max_len):
        with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
            lg = model(enc["input_ids"].to(dev), enc["attention_mask"].to(dev))
        out[ch] = lg.float().cpu().numpy()
    model.train()
    return out


def tpr_at_1pct(y, s):
    h = np.sort(s[y == 0])
    t = h[int(math.ceil(0.99 * len(h))) - 1]
    return float((s[y == 1] > t).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ai-index", type=int, default=None)
    ap.add_argument("--holdout-gens", default="")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--modern-weight", type=float, default=3.0, help="loss weight of 2026-chatbot spans")
    ap.add_argument("--human-domain-weight", default="",
                    help="loss weights for HUMAN spans of some domains, e.g. 'essay=3' (domains a model over-flags)")
    ap.add_argument("--eval-every", type=int, default=1500)
    ap.add_argument("--arxiv-human", type=int, default=0, help="add N human ML abstracts (arXiv <=2020)")
    ap.add_argument("--select", choices=["best", "final"], default="best",
                    help="keep the checkpoint with the best validation score, or simply the last one")
    a = ap.parse_args()
    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    holdout = {g for g in a.holdout_gens.split(",") if g}
    tr, va = build(holdout, n_arxiv=a.arxiv_human)
    print(f"train spans {len(tr)}  val spans {len(va)}  holdout {sorted(holdout)}", flush=True)
    tok = AutoTokenizer.from_pretrained(a.base)
    model = Head(a.base, a.ai_index).to(dev)
    hdw = {k: float(v) for k, v in (x.split("=") for x in a.human_domain_weight.split(",") if x)}
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    steps = int(math.ceil(len(tr) / a.bs) * a.epochs)
    sch = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    scaler = torch.amp.GradScaler(enabled=dev == "cuda")
    yv = np.array([x[1] for x in va]); sv = np.array([x[2] for x in va]); dv = np.array([x[4] for x in va])
    mod_mask = (sv == "modern") | ((sv == "classic") & (yv == 0))
    cls_mask = sv == "classic"
    acad_mask = sv == "arxivml"
    best, step, rng = None, 0, random.Random(5)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    def evaluate():
        p = predict(model, va, tok, a.bs, a.max_len, dev)
        r = dict(step=step, auc_classic=round(float(roc_auc_score(yv[cls_mask], p[cls_mask])), 4),
                 tpr1_classic=round(tpr_at_1pct(yv[cls_mask], p[cls_mask]), 4),
                 tpr1_modern=round(tpr_at_1pct(yv[mod_mask], p[mod_mask]), 4), minutes=round((time.time() - t0) / 60, 1))
        h = np.sort(p[cls_mask & (yv == 0)])
        thr = h[int(math.ceil(0.99 * len(h))) - 1]
        if acad_mask.any():
            # share of held-out human ML abstracts above the classic 1%-FPR threshold: should stay near 1%
            r["fpr_ml_abstracts"] = round(float((p[acad_mask] > thr).mean()), 4)
        # human false positives per validation domain at that threshold (the overall rate is 1% by construction)
        per = {d: round(float((p[cls_mask & (yv == 0) & (dv == d)] > thr).mean()), 4)
               for d in sorted(set(dv[cls_mask & (yv == 0)])) if (cls_mask & (yv == 0) & (dv == d)).sum() >= 100}
        r["fpr_by_domain"] = per
        r["worst_domain_fpr"] = max(per.values()) if per else None
        r["score"] = round(r["tpr1_classic"] + r["tpr1_modern"] - 2 * r.get("fpr_ml_abstracts", 0.0), 4)
        print("eval", json.dumps(r), flush=True)
        return r

    model.train()
    epoch = 0
    while step < steps:
        for ch, enc, y in batches(tr, tok, a.bs, a.max_len, rng):
            w = torch.tensor([a.modern_weight if tr[i][2] == "modern" else
                              hdw.get(tr[i][4], 1.0) if tr[i][1] == 0 else 1.0 for i in ch], device=dev)
            with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
                lg = model(enc["input_ids"].to(dev), enc["attention_mask"].to(dev))
            loss = (torch.nn.functional.binary_cross_entropy_with_logits(lg.float(), y.to(dev), reduction="none") * w).mean()
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sch.step()
            step += 1
            if step % 200 == 0:
                print(f"step {step}/{steps} loss {loss.item():.4f} {((time.time()-t0)/60):.1f} min", flush=True)
            if step % a.eval_every == 0 or step >= steps:
                r = evaluate()
                if a.select == "final" and step < steps:
                    continue
                if a.select == "final" or best is None or r["score"] > best["score"]:
                    best = r
                    model.m.save_pretrained(out)
                    tok.save_pretrained(out)
                    (out / "textlens_finetune.json").write_text(json.dumps(dict(
                        base=a.base, holdout=sorted(holdout), best=best, args=vars(a), ai_index=model.ai_index,
                        normalize=NORMALIZE), indent=1))
            if step >= steps:
                break
        epoch += 1
    print("best", json.dumps(best), f"{(time.time()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
