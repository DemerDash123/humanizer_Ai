"""Benchmark open transformer AI-text detectors against the TextLens benchmark (run on a GPU, e.g. Colab).

For every candidate it scores, at document level:
  * the TextLens validation split   -> a per-model threshold at 1% false positives on human docs
  * the TextLens test split          -> in-distribution accuracy (some candidates may have trained on M4/Ghostbuster!)
  * every held-out set               -> unseen generators, unseen domains, non-native writers, humanized text...
  * modern_2026                      -> AI answers from seven 2026 chatbots (mild-rgb/eli5-human-vs-ai, AI rows only)
  * the current TextLens model       -> same texts, so the comparison is like for like

Usage (Colab):  python research/bench_transformers.py --out /content/drive/MyDrive/textlens_bench
Scores are cached per model in --out, so a rerun only scores what is missing.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import random
import subprocess
import sys
import time
import unicodedata
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from common import load_corpus, truncate_words  # noqa: E402

CANDIDATES = {
    # name: (hf id, kind, max tokens)
    "desklib_deberta_large": ("desklib/ai-text-detector-v1.01", "desklib", 768),
    "tabularis_modernbert_base": ("tabularisai/ai-text-detection", "seqcls", 512),
    "vanguard_modernbert_large": ("ShantanuT01/vanguard-ai-text-detector", "seqcls", 512),
    "fakespot_roberta_base": ("fakespot-ai/roberta-base-ai-text-detection-v1", "seqcls", 512),
    "jaspai_modernbert_raidmix": ("jaspai/modernbert-ai-text-detector-raid-mix", "seqcls", 512),
    "ettin_68m_onnx": ("Deckard618/textdet:ettin-68m", "onnx", 512),
    "ettin_150m_onnx": ("Deckard618/textdet:ettin-150m", "onnx", 512),
    "meld_1b": ("anon-review-meld-2026/meld", "meld", 2048),   # gated: needs HF_TOKEN and accepted terms
}
AI_WORDS = ("ai", "machine", "generated", "fake", "llm", "gpt", "synthetic")


def register_extra(spec: str):
    """--extra name=path_or_hf_id:kind:max_len[,name2=...]  (e.g. a fine-tuned model saved locally)."""
    for item in filter(None, (spec or "").split(",")):
        name, rest = item.split("=", 1)
        path, kind, ml = rest.rsplit(":", 2)
        CANDIDATES[name] = (path, kind, int(ml))


def nfkc(t: str) -> str:
    return unicodedata.normalize("NFKC", t).strip()


def model_normalize_mode(hf_id: str) -> str:
    """Fine-tuned TextLens models record their training normalization; others get plain NFKC."""
    f = Path(hf_id) / "textlens_finetune.json"
    if f.exists():
        return json.loads(f.read_text()).get("normalize", "NFKC")
    return "NFKC"


# ------------------------------------------------------------------ data
def build_sets(cap_role: int, cap_modern: int, seed: int = 42):
    rng = random.Random(seed)
    corpus = load_corpus()
    sets = defaultdict(list)          # name -> list of (text, label, meta)
    for r in corpus:
        sp = r["split"]
        if sp == "train":
            continue
        doc = truncate_words(r["text"], 600)
        meta = dict(domain=r["domain"], generator=r["generator"])
        if sp in ("val", "test"):
            sets[sp].append((doc, r["label"], meta))
        else:
            key = sp if sp not in ("ood_generator", "ood_domain") else f"{sp}:{r['generator']}"
            sets[key].append((doc, r["label"], meta))
    # validation: all human docs (threshold) + a sample of AI docs (AUC)
    vh = [x for x in sets["val"] if x[1] == 0]
    va = [x for x in sets["val"] if x[1] == 1]
    rng.shuffle(va)
    sets["val"] = vh + va[:1500]
    for k in list(sets):
        if k not in ("val", "test") and len(sets[k]) > cap_role:
            rng.shuffle(sets[k])
            sets[k] = sets[k][:cap_role]
    # modern chatbots (2026)
    try:
        from datasets import load_dataset
        ds = load_dataset("mild-rgb/eli5-human-vs-ai")
        rows = [row for split in ds for row in ds[split] if row["label"] == "ai" and row["text"]]
        rng.shuffle(rows)
        per_model = defaultdict(int)
        for row in rows:
            if per_model[row["model"]] >= cap_modern // 7 + 1:
                continue
            per_model[row["model"]] += 1
            sets["modern_2026"].append((truncate_words(row["text"], 600), 1, dict(domain="eli5", generator=row["model"])))
        print("modern_2026 per generator:", dict(per_model))
    except Exception as e:  # noqa: BLE001
        print("WARN modern set unavailable:", repr(e))
    probe = HERE / "probe_texts.json"
    if probe.exists():
        for item in json.loads(probe.read_text()):
            sets["claude_probe"].append((item["text"], item["label"], dict(domain=item["genre"], generator=item["source"])))
    # (appended last so earlier score caches stay valid) the eli5 2026 TEST questions only: fair for models
    # fine-tuned on that dataset's train/validation questions
    try:
        from datasets import load_dataset
        ds = load_dataset("mild-rgb/eli5-human-vs-ai", split="test")
        for row in ds:
            if row["label"] == "ai" and row["text"]:
                sets["modern_2026_test"].append((truncate_words(row["text"], 600), 1,
                                                 dict(domain="eli5", generator=row["model"])))
    except Exception as e:  # noqa: BLE001
        print("WARN modern test split unavailable:", repr(e))
    return dict(sets)


# ------------------------------------------------------------------ scorers
class TorchScorer:
    def __init__(self, hf_id, kind, max_len, device):
        import torch
        from transformers import AutoConfig, AutoModel, AutoModelForSequenceClassification, AutoTokenizer
        self.torch, self.device, self.max_len, self.kind = torch, device, max_len, kind
        from app.detection.transformer import normalize_text
        self.norm = model_normalize_mode(hf_id)
        self._normalize = lambda t: normalize_text(t, self.norm)
        self.tok = AutoTokenizer.from_pretrained(hf_id)
        if kind == "desklib":
            import torch.nn as nn
            from transformers import PreTrainedModel

            class DesklibAIDetectionModel(PreTrainedModel):
                config_class = AutoConfig

                def __init__(self, config):
                    super().__init__(config)
                    self.model = AutoModel.from_config(config)
                    self.classifier = nn.Linear(config.hidden_size, 1)
                    self.post_init()

                def forward(self, input_ids, attention_mask=None):
                    h = self.model(input_ids, attention_mask=attention_mask)[0]
                    m = attention_mask.unsqueeze(-1).to(h.dtype)
                    pooled = (h * m).sum(1) / m.sum(1).clamp(min=1e-4)
                    return self.classifier(pooled)

            self.model = DesklibAIDetectionModel.from_pretrained(hf_id)
            self.ai_index = None
        else:
            cfg = AutoConfig.from_pretrained(hf_id)
            kw = {}
            if getattr(cfg, "model_type", "") == "modernbert" and hasattr(cfg, "reference_compile"):
                kw = dict(reference_compile=False)   # older transformers: torch.compile recompiles per batch shape
            self.model = AutoModelForSequenceClassification.from_pretrained(hf_id, **kw)
            n = self.model.config.num_labels
            id2l = {int(k): str(v).lower() for k, v in self.model.config.id2label.items()}
            print("  id2label:", id2l)
            if n == 1:
                self.ai_index = None
            else:
                hits = [i for i, l in id2l.items() if any(w in l for w in AI_WORDS) and "human" not in l]
                self.ai_index = hits[0] if hits else 1
        self.model.to(device).eval()
        if device == "cuda":
            self.model.half()
        self.n_params = sum(p.numel() for p in self.model.parameters())

    def __call__(self, texts, bs=32):
        torch = self.torch
        order = np.argsort([len(t) for t in texts])
        out = np.zeros(len(texts), dtype=np.float32)
        with torch.no_grad():
            for i in range(0, len(texts), bs):
                idx = order[i:i + bs]
                enc = self.tok([self._normalize(texts[j]) for j in idx], truncation=True, max_length=self.max_len,
                               padding=True, return_tensors="pt").to(self.device)
                if self.kind == "desklib":
                    logit = self.model(enc["input_ids"], enc["attention_mask"]).float().squeeze(-1)
                else:
                    logits = self.model(**enc).logits.float()
                    if self.ai_index is None:
                        logit = logits.squeeze(-1)
                    else:
                        lp = torch.log_softmax(logits, -1)
                        logit = lp[:, self.ai_index] - torch.logsumexp(
                            torch.cat([lp[:, :self.ai_index], lp[:, self.ai_index + 1:]], -1), -1)
                out[idx] = logit.cpu().numpy()
        return 1 / (1 + np.exp(-out))


class OnnxScorer:
    def __init__(self, hf_id, max_len):
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer
        repo, sub = hf_id.split(":")
        mpath = hf_hub_download(repo, f"{sub}/model.onnx")
        tpath = hf_hub_download(repo, f"{sub}/tokenizer.json")
        self.tok = Tokenizer.from_file(tpath)
        self.tok.enable_truncation(max_length=max_len)
        prov = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in ort.get_available_providers()]
        self.sess = ort.InferenceSession(mpath, providers=prov)
        self.n_params = None
        self.size_mb = round(os.path.getsize(mpath) / 1e6, 1)

    def __call__(self, texts, bs=16):
        order = np.argsort([len(t) for t in texts])
        out = np.zeros(len(texts), dtype=np.float32)
        for i in range(0, len(texts), bs):
            idx = order[i:i + bs]
            encs = [self.tok.encode(texts[j]) for j in idx]
            L = max(len(e.ids) for e in encs)
            ids = np.zeros((len(encs), L), dtype=np.int64)
            am = np.zeros((len(encs), L), dtype=np.int64)
            for k, e in enumerate(encs):
                ids[k, :len(e.ids)] = e.ids
                am[k, :len(e.ids)] = 1
            logits = self.sess.run(None, {"input_ids": ids, "attention_mask": am})[0]
            out[idx] = logits[:, 1] - logits[:, 0]
        return 1 / (1 + np.exp(-out))


class MeldScorer:
    """Uses the meld.py shipped in the (gated) model repo."""

    def __init__(self, hf_id, device):
        from huggingface_hub import snapshot_download
        d = snapshot_download(hf_id, token=os.environ.get("HF_TOKEN"))
        sys.path.insert(0, d)
        import meld  # type: ignore
        self.m = meld
        self.scorer = meld.Scorer(d, device=device) if hasattr(meld, "Scorer") else None
        if self.scorer is None:
            raise RuntimeError("meld.py has no Scorer class; inspect it: " + str(dir(meld)))
        self.n_params = None

    def __call__(self, texts, bs=8):
        res = self.scorer.score(texts) if hasattr(self.scorer, "score") else self.scorer(texts)
        vals = [r["p_ai"] if isinstance(r, dict) else float(r) for r in res]
        return np.asarray(vals, dtype=np.float32)


def make_scorer(name, device):
    hf_id, kind, max_len = CANDIDATES[name]
    if kind == "onnx":
        return OnnxScorer(hf_id, max_len)
    if kind == "meld":
        return MeldScorer(hf_id, device)
    return TorchScorer(hf_id, kind, max_len, device)


# ------------------------------------------------------------------ current TextLens model (separate venv)
def textlens_scores(texts, out_dir: Path):
    py = os.environ.get("TEXTLENS_PY", sys.executable)
    inp, outp = out_dir / "_tl_in.json", out_dir / "_tl_out.npy"
    inp.write_text(json.dumps(texts))
    code = (
        "import json,sys,numpy as np;sys.path.insert(0,%r);"
        "from app.detection.model import DetectorModel;m=DetectorModel.load();"
        "T=json.load(open(%r));out=[]\n"
        "for i in range(0,len(T),256): out.extend(m.predict_proba(T[i:i+256])[0].tolist())\n"
        "np.save(%r,np.array(out,dtype=np.float32))"
    ) % (str(HERE.parent), str(inp), str(outp))
    subprocess.run([py, "-c", code], check=True, cwd=str(HERE.parent))
    return np.load(outp)


# ------------------------------------------------------------------ metrics
def metrics(sets, scores, thr):
    res = {}
    for name, items in sets.items():
        y = np.array([x[1] for x in items])
        s = scores[name]
        if np.isnan(s).any():          # set not scored (quick subset run)
            continue
        r = dict(n_human=int((y == 0).sum()), n_ai=int((y == 1).sum()))
        if (y == 0).any():
            r["human_flagged"] = round(float((s[y == 0] >= thr).mean()), 4)
        if (y == 1).any():
            r["ai_caught"] = round(float((s[y == 1] >= thr).mean()), 4)
        if len(set(y)) == 2:
            r["auc"] = round(float(roc_auc_score(y, s)), 4)
            hs = np.sort(s[y == 0])
            t1 = hs[int(np.ceil(0.99 * len(hs))) - 1]
            r["ai_caught_at_1pct_fpr_oracle"] = round(float((s[y == 1] > t1).mean()), 4)
        res[name] = r
    # per-domain human false positives in the test split + per generator in modern set
    for name, key in (("test", "domain"), ("modern_2026", "generator"), ("modern_2026_test", "generator")):
        if name not in sets:
            continue
        g = defaultdict(list)
        if np.isnan(scores[name]).any():
            continue
        for (t, lab, meta), sc in zip(sets[name], scores[name]):
            g[(meta[key], lab)].append(sc)
        for (k, lab), v in sorted(g.items()):
            v = np.array(v)
            res[f"{name}:{key}:{k}:{'human' if lab == 0 else 'ai'}"] = dict(
                n=len(v), rate_flagged=round(float((v >= thr).mean()), 4))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", default=",".join(CANDIDATES))
    ap.add_argument("--cap-role", type=int, default=600)
    ap.add_argument("--cap-modern", type=int, default=1400)
    ap.add_argument("--skip-textlens", action="store_true")
    ap.add_argument("--extra", default="", help="name=path:kind:max_len,... extra (e.g. fine-tuned) models")
    ap.add_argument("--subset", default="", help="score only these sets (quick look at slow models), e.g. "
                    "val,modern_2026_test,claude_probe,heldout_nonnative,heldout_liang")
    ap.add_argument("--summarize-only", action="store_true", help="never score; summarise the cached scores")
    a = ap.parse_args()
    register_extra(a.extra)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    try:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:  # scoring the current TextLens model only
        torch, device = None, "cpu"
    print("device", device)

    sets = build_sets(a.cap_role, a.cap_modern)
    print({k: len(v) for k, v in sets.items()})
    names = list(sets)
    flat = [x[0] for n in names for x in sets[n]]
    bounds = np.cumsum([0] + [len(sets[n]) for n in names])
    (out / "sets_index.json").write_text(json.dumps({n: [int(bounds[i]), int(bounds[i + 1])] for i, n in enumerate(names)}))
    with open(out / "texts.jsonl", "w") as f:
        for n in names:
            for t, lab, meta in sets[n]:
                f.write(json.dumps(dict(set=n, label=lab, **meta, text=t)) + "\n")

    def split_scores(arr):
        return {n: arr[bounds[i]:bounds[i + 1]] for i, n in enumerate(names)}

    summary = {}
    models = (["textlens_current"] if not a.skip_textlens else []) + [m for m in a.models.split(",") if m]
    for name in models:
        info = {}
        t0 = time.time()
        if a.summarize_only:
            full, sub = out / f"scores_{name}.npy", out / f"scores_{name}_subset.npy"
            pick = full if full.exists() and len(np.load(full)) == len(flat) else sub if sub.exists() else None
            if pick is None:
                print(f"   {name}: no cached scores for the current sets, skipped")
                continue
            arr = np.load(pick)
            if pick == sub:
                info["subset"] = True
        elif a.subset and name != "textlens_current":
            keep = set(a.subset.split(",")) | {"val"}
            cache = out / f"scores_{name}_subset.npy"
            idx = [i for n_i, n in enumerate(names) if n in keep for i in range(bounds[n_i], bounds[n_i + 1])]
            arr = np.load(cache) if cache.exists() and len(np.load(cache)) == len(flat) else np.full(len(flat), np.nan, np.float32)
            todo_idx = [i for i in idx if np.isnan(arr[i])]
            if todo_idx:
                print(f"== scoring {name} on {len(todo_idx)} texts (subset)", flush=True)
                try:
                    sc = make_scorer(name, device)
                    arr[todo_idx] = sc([flat[i] for i in todo_idx])
                    del sc
                except Exception as e:  # noqa: BLE001
                    print(f"!! {name} failed: {e!r}")
                    summary[name] = dict(error=repr(e)[:400])
                    continue
                np.save(cache, arr)
                info["seconds"] = round(time.time() - t0, 1)
            info["subset"] = sorted(keep)
            old = arr
            cache = None
        else:
            cache = out / f"scores_{name}.npy"
            old = np.load(cache) if cache.exists() else None
        if a.summarize_only:
            pass
        elif old is not None and len(old) == len(flat):
            arr = old
        elif cache is not None:
            # sets are only ever appended: score just the new tail if a shorter cache exists
            start = len(old) if old is not None and len(old) < len(flat) else 0
            todo = flat[start:]
            print(f"== scoring {name} on {len(todo)} texts", flush=True)
            try:
                if name == "textlens_current":
                    new = textlens_scores(todo, out)
                else:
                    sc = make_scorer(name, device)
                    info["params_m"] = round(sc.n_params / 1e6, 1) if sc.n_params else None
                    info["onnx_size_mb"] = getattr(sc, "size_mb", None)
                    new = sc(todo)
                    del sc
                arr = np.concatenate([old[:start], new]) if start else new
            except Exception as e:  # noqa: BLE001
                print(f"!! {name} failed: {e!r}")
                summary[name] = dict(error=repr(e)[:400])
                continue
            finally:
                gc.collect()
                if torch is not None and device == "cuda":
                    torch.cuda.empty_cache()
            np.save(cache, arr)
            info["seconds"] = round(time.time() - t0, 1)
            print(f"   {name}: {info['seconds']} s", flush=True)
        S = split_scores(arr)
        yv = np.array([x[1] for x in sets["val"]])
        hv = np.sort(S["val"][yv == 0])
        thr = float(hv[int(np.ceil(0.99 * len(hv))) - 1])  # <=1% of validation human docs at or above
        flipped = False
        if roc_auc_score(yv, S["val"]) < 0.5:   # label mapping was wrong
            flipped = True
            arr = 1 - arr
            S = split_scores(arr)
            hv = np.sort(S["val"][yv == 0])
            thr = float(hv[int(np.ceil(0.99 * len(hv))) - 1])
        info.update(threshold_1pct_val=round(thr, 5), flipped=flipped)
        summary[name] = dict(info=info, sets=metrics(sets, S, thr))
        (out / "bench_results.json").write_text(json.dumps(summary, indent=1))
        print_table(summary)


def print_table(summary):
    cols = ["test", "modern_2026", "modern_2026_test", "claude_probe", "heldout_nonnative", "heldout_liang", "heldout_humanized",
            "heldout_ai_polished", "ood_domain:gpt", "ood_domain:claude", "ood_generator:bloomz", "ood_generator:dolly"]
    print("\nmodel | " + " | ".join(cols))
    for name, r in summary.items():
        if "error" in r:
            print(name, "ERROR", r["error"][:120])
            continue
        cells = []
        for c in cols:
            m = r["sets"].get(c)
            if not m:
                cells.append("-")
                continue
            parts = []
            if "auc" in m:
                parts.append(f"auc {m['auc']:.3f}")
            if "human_flagged" in m:
                parts.append(f"H {m['human_flagged']*100:.1f}%")
            if "ai_caught" in m:
                parts.append(f"AI {m['ai_caught']*100:.1f}%")
            cells.append(" ".join(parts))
        print(name, "|", " | ".join(cells))
    print(flush=True)


if __name__ == "__main__":
    main()
