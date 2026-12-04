"""Shrink detector candidates to int8 ONNX and measure what a modest PC will feel.

For each model: export to ONNX (fp32) -> dynamic int8 quantization -> on 2 CPU threads measure
  * ms for one 512-token document chunk and for 16 sentence windows of ~96 tokens
  * RAM used by the loaded session
  * score parity with the full-precision GPU scores from bench_transformers.py (AUC on a sample)
The int8 model, its tokenizer.json and a small config are written to OUT/onnx/<name>/ for shipping.

Usage: python research/bench_speed.py --out /content/drive/MyDrive/textlens_bench --models a,b
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from bench_transformers import CANDIDATES, TorchScorer, nfkc, register_extra  # noqa: E402


def rss_mb():
    import psutil
    return psutil.Process().memory_info().rss / 1e6


class Wrapper:
    """torch module returning one AI logit per text, whatever the head looks like."""

    def __new__(cls, sc: TorchScorer):
        import torch

        class W(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.m = sc.model

            def forward(self, input_ids, attention_mask):
                if sc.kind == "desklib":
                    return self.m(input_ids, attention_mask).squeeze(-1)
                logits = self.m(input_ids=input_ids, attention_mask=attention_mask).logits
                if sc.ai_index is None:
                    return logits.squeeze(-1)
                lp = torch.log_softmax(logits, -1)
                ai = lp[:, sc.ai_index]
                rest = torch.cat([lp[:, :sc.ai_index], lp[:, sc.ai_index + 1:]], -1)
                return ai - torch.logsumexp(rest, -1)
        return W().eval()


def add_training_info(name, dest: Path) -> dict:
    """For TextLens's own fine-tunes, record how the model was trained in detector.json (read by make_report.py)."""
    cfg = json.loads((dest / "detector.json").read_text())
    ft = Path(CANDIDATES[name][0]) / "textlens_finetune.json"
    if ft.exists():
        f = json.loads(ft.read_text())
        cfg["source"] = CANDIDATES[name][0]     # where the full-precision weights are (research GPU backend)
        cfg["title"] = "TextLens neural detector (RoBERTa-base, fine-tuned for TextLens in 2026)"
        cfg["training"] = dict(base=f["base"], held_out=f.get("holdout", []),
                               human_ml_abstracts=int((f.get("args") or {}).get("arxiv_human") or 0), best=f.get("best"))
        (dest / "detector.json").write_text(json.dumps(cfg, indent=1))
    return cfg


def export_int8(name, dest: Path):
    import torch
    from onnxruntime.quantization import QuantType, quantize_dynamic
    hf_id, kind, max_len = CANDIDATES[name]
    if kind == "onnx":
        from huggingface_hub import hf_hub_download
        repo, sub = hf_id.split(":")
        dest.mkdir(parents=True, exist_ok=True)
        shutil.copy(hf_hub_download(repo, f"{sub}/model.onnx"), dest / "model.onnx")
        shutil.copy(hf_hub_download(repo, f"{sub}/tokenizer.json"), dest / "tokenizer.json")
        cfg = dict(name=name, source=hf_id, max_len=max_len, output="logits2", ai_index=1)
        (dest / "detector.json").write_text(json.dumps(cfg, indent=1))
        return cfg
    sc = TorchScorer(hf_id, kind, max_len, "cpu")
    if hasattr(sc.model.config, "reference_compile"):
        sc.model.config.reference_compile = False
    w = Wrapper(sc).float()
    dest.mkdir(parents=True, exist_ok=True)
    enc = sc.tok(["A short example sentence for export tracing."] * 2, return_tensors="pt", padding=True)
    fp32 = dest / "model_fp32.onnx"
    torch.onnx.export(w, (enc["input_ids"], enc["attention_mask"]), str(fp32), opset_version=17,
                      input_names=["input_ids", "attention_mask"], output_names=["ai_logit"],
                      dynamic_axes={"input_ids": {0: "b", 1: "t"}, "attention_mask": {0: "b", 1: "t"},
                                    "ai_logit": {0: "b"}}, dynamo=False)
    quantize_dynamic(str(fp32), str(dest / "model.onnx"), weight_type=QuantType.QInt8)
    fp32.unlink()
    for f in dest.glob("*.data"):
        f.unlink()
    sc.tok.save_pretrained(str(dest / "_tok"))
    shutil.copy(dest / "_tok" / "tokenizer.json", dest / "tokenizer.json")
    shutil.rmtree(dest / "_tok")
    cfg = dict(name=name, source=hf_id, kind=kind, max_len=max_len, output="ai_logit", ai_index=None,
               params_m=round(sc.n_params / 1e6, 1), normalize=sc.norm)
    (dest / "detector.json").write_text(json.dumps(cfg, indent=1))
    del sc, w
    gc.collect()
    return cfg


class OnnxRunner:
    def __init__(self, d: Path, threads=2):
        import onnxruntime as ort
        from tokenizers import Tokenizer
        self.cfg = json.loads((d / "detector.json").read_text())
        self.tok = Tokenizer.from_file(str(d / "tokenizer.json"))
        self.tok.enable_truncation(max_length=self.cfg["max_len"])
        self.tok.no_padding()
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        before = rss_mb()
        self.sess = ort.InferenceSession(str(d / "model.onnx"), so, providers=["CPUExecutionProvider"])
        self.ram_mb = round(rss_mb() - before, 1)
        self.inputs = {i.name for i in self.sess.get_inputs()}

    def logits(self, texts):
        from app.detection.textnorm import normalize_text
        encs = [self.tok.encode(normalize_text(t, self.cfg.get("normalize"))) for t in texts]
        L = max(len(e.ids) for e in encs)
        ids = np.zeros((len(encs), L), dtype=np.int64)
        am = np.zeros((len(encs), L), dtype=np.int64)
        for k, e in enumerate(encs):
            ids[k, :len(e.ids)] = e.ids
            am[k, :len(e.ids)] = 1
        feed = {"input_ids": ids, "attention_mask": am}
        out = self.sess.run(None, {k: v for k, v in feed.items() if k in self.inputs})[0]
        if self.cfg["output"] == "logits2":
            return out[:, 1] - out[:, 0]
        return out.reshape(-1)

    def score(self, texts, bs=8):
        order = np.argsort([len(t) for t in texts])
        res = np.zeros(len(texts), dtype=np.float32)
        for i in range(0, len(texts), bs):
            idx = order[i:i + bs]
            res[idx] = self.logits([texts[j] for j in idx])
        return 1 / (1 + np.exp(-res))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", required=True)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--parity-n", type=int, default=800)
    ap.add_argument("--extra", default="", help="name=path:kind:max_len,... extra (e.g. fine-tuned) models")
    a = ap.parse_args()
    register_extra(a.extra)
    out = Path(a.out)
    rows = [json.loads(l) for l in open(out / "texts.jsonl")]
    rng = random.Random(0)
    idx_all = list(range(len(rows)))
    test_idx = [i for i in idx_all if rows[i]["set"] in ("test", "modern_2026", "heldout_liang", "heldout_nonnative")]
    rng.shuffle(test_idx)
    par = test_idx[:a.parity_n]
    long_doc = " ".join(rows[i]["text"] for i in par[:3])
    windows = [" ".join(rows[i]["text"].split()[:60]) for i in par[:16]]
    res_path = out / "speed_results.json"
    results = json.loads(res_path.read_text()) if res_path.exists() else {}
    for name in a.models.split(","):
        d = out / "onnx" / name
        try:
            t0 = time.time()
            if not (d / "model.onnx").exists():
                export_int8(name, d)
            cfg = add_training_info(name, d)
            export_s = round(time.time() - t0, 1)
            r = OnnxRunner(d, a.threads)
            r.score([long_doc])  # warm-up
            t = time.perf_counter(); r.score([long_doc]); doc_ms = (time.perf_counter() - t) * 1000
            t = time.perf_counter(); r.score(windows, bs=16); win_ms = (time.perf_counter() - t) * 1000
            s8 = r.score([rows[i]["text"] for i in par])
            y = np.array([rows[i]["label"] for i in par])
            entry = dict(cfg=cfg, export_s=export_s, size_mb=round(os.path.getsize(d / "model.onnx") / 1e6, 1),
                         ram_mb=r.ram_mb, ms_doc_chunk_512=round(doc_ms), ms_16_windows=round(win_ms),
                         parity_auc_int8=round(float(roc_auc_score(y, s8)), 4) if len(set(y)) == 2 else None)
            ref = out / f"scores_{name}.npy"
            if ref.exists():
                s32 = np.load(ref)[par]
                entry["parity_auc_fp32"] = round(float(roc_auc_score(y, s32)), 4)
                entry["corr_logit_fp32_int8"] = round(float(np.corrcoef(
                    np.log(s32 / (1 - s32 + 1e-9) + 1e-9), np.log(s8 / (1 - s8 + 1e-9) + 1e-9))[0, 1]), 4)
            results[name] = entry
            print(name, json.dumps(entry), flush=True)
            del r
        except Exception as e:  # noqa: BLE001
            results[name] = dict(error=repr(e)[:400])
            print("!!", name, repr(e)[:400], flush=True)
        gc.collect()
        res_path.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
