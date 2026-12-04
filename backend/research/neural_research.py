"""Research-only helpers: run the neural detector on a GPU with exactly the app's tokenization and piecing.

The app ships an int8 ONNX model and runs it on the CPU (app/detection/transformer.py). Scoring tens of
thousands of evaluation documents that way is slow, so research scripts can swap in a GPU runner that
uses the same tokenizer.json, normalization, truncation and long-text piecing, only a different engine:
  backend "torch"  : the original Hugging Face weights in fp16 (detector.json "source" = HF model id)
  backend "ortgpu" : the shipped int8 ONNX file with onnxruntime-gpu's CUDA provider
  backend "onnx"   : the shipped int8 ONNX file on the CPU (identical to the app)
Use install(backend, tf_dir) before the first analysis; parity() reports how close the backend is to int8.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from app.detection import transformer as tfm  # noqa: E402


class TorchDetector(tfm.TransformerDetector):
    def __init__(self, d: Path):
        import torch
        from tokenizers import Tokenizer
        sys.path.insert(0, str(HERE))
        from bench_transformers import CANDIDATES, TorchScorer
        self.dir = d
        self.cfg = json.loads((d / "detector.json").read_text())
        self.max_len = int(self.cfg.get("max_len", 512))
        self.tok = Tokenizer.from_file(str(d / "tokenizer.json"))
        self.tok.enable_truncation(max_length=self.max_len)
        self.tok.no_padding()
        if self.cfg.get("kind"):
            hf_id, kind = self.cfg["source"], self.cfg["kind"]
        else:
            hf_id, kind, _ = CANDIDATES[self.cfg["name"]]
        self.sc = TorchScorer(hf_id, kind, self.max_len, "cuda" if torch.cuda.is_available() else "cpu")
        self.torch = torch
        self.inputs = {"input_ids", "attention_mask"}
        from collections import OrderedDict
        import threading
        self._cache, self._lock = OrderedDict(), threading.Lock()
        self.sess = self  # _run() calls self.sess.run(...)

    def run(self, _names, feed):
        torch = self.torch
        dev = self.sc.device
        ids = torch.from_numpy(feed["input_ids"]).to(dev)
        am = torch.from_numpy(feed["attention_mask"]).to(dev)
        with torch.no_grad():
            if self.sc.kind == "desklib":
                lg = self.sc.model(ids, am).float().squeeze(-1)
            else:
                logits = self.sc.model(input_ids=ids, attention_mask=am).logits.float()
                if self.sc.ai_index is None:
                    lg = logits.squeeze(-1)
                else:
                    lp = torch.log_softmax(logits, -1)
                    ai = self.sc.ai_index
                    lg = lp[:, ai] - torch.logsumexp(torch.cat([lp[:, :ai], lp[:, ai + 1:]], -1), -1)
        return [lg.cpu().numpy()]


class OrtGpuDetector(tfm.TransformerDetector):
    def __init__(self, d: Path):
        import onnxruntime as ort
        super().__init__(d, threads=2)
        prov = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in ort.get_available_providers()]
        self.sess = ort.InferenceSession(str(d / "model.onnx"), providers=prov)


def install(backend: str, tf_dir: Path):
    """Make app.detection.transformer.get_detector() return a detector built from tf_dir."""
    tf_dir = Path(tf_dir)
    if backend == "torch":
        det = TorchDetector(tf_dir)
        if det.cfg.get("output") == "logits2":     # torch wrapper already returns an AI logit
            det.cfg = dict(det.cfg, output="ai_logit")
    elif backend == "ortgpu":
        det = OrtGpuDetector(tf_dir)
    else:
        det = tfm.TransformerDetector(tf_dir)
    tfm.TF_DIR = tf_dir
    tfm.reset_for_tests(det, tried=True)
    return det


def parity(tf_dir: Path, texts: list[str], backend: str) -> dict:
    """Correlation / agreement between the research backend and the shipped int8 CPU model."""
    ref = tfm.TransformerDetector(Path(tf_dir)).logits(texts)
    det = install(backend, tf_dir)
    got = det.logits(texts)
    return dict(n=len(texts), corr=round(float(np.corrcoef(ref, got)[0, 1]), 4),
                mean_abs_logit_diff=round(float(np.mean(np.abs(ref - got))), 4),
                same_sign=round(float(np.mean(np.sign(ref) == np.sign(got))), 4))


def from_env():
    """Install a research backend if TEXTLENS_RESEARCH_NEURAL=backend:dir is set (used by evaluate.py)."""
    spec = os.environ.get("TEXTLENS_RESEARCH_NEURAL")
    if not spec:
        return None
    backend, d = spec.split(":", 1)
    return install(backend, Path(d))
