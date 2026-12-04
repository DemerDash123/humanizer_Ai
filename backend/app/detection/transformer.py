"""Optional neural (transformer) detector, run with ONNX Runtime on the CPU. No PyTorch needed.

The model lives in  app/detection/artifacts/transformer/  as
    model.onnx       int8-quantized classifier, inputs input_ids + attention_mask
                     (or model.onnx.part00, .part01, ...: the GitHub repo keeps every file under 100 MB;
                     the parts are joined in memory here, and into one file by the installer build)
    tokenizer.json   Hugging Face fast-tokenizer file
    detector.json    {"name", "title" (shown in Settings), "source", "max_len", "output": "ai_logit" | "logits2",
                      "ai_index", "normalize", "sha256" (of the whole model, when it is stored in parts), "training"}
It returns one AI logit per text. The stacker in model.py combines it with the classic components.
If the files, onnxruntime or tokenizers are missing, or TEXTLENS_NEURAL_DETECTOR=false, the detector
reports itself unavailable and TextLens falls back to the classic ensemble.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
from collections import OrderedDict
from pathlib import Path

import numpy as np

from ..config import settings
from .textnorm import normalize_text  # noqa: F401  (re-exported)

log = logging.getLogger("textlens.neural")
TF_DIR = Path(__file__).resolve().parent / "artifacts" / "transformer"
PIECE_WORDS = 300          # texts longer than this are scored in pieces and the logits averaged
BATCH_TOKENS = 6144        # padded tokens per ONNX call (keeps peak memory small on 6-8 GB PCs)
CACHE_SIZE = 20000


def model_parts(d: Path) -> list[Path]:
    """[model.onnx], or the model's parts in order, or [] if neither is there."""
    f = d / "model.onnx"
    if f.exists():
        return [f]
    return sorted(d.glob("model.onnx.part[0-9]*"))


class TransformerDetector:
    def __init__(self, d: Path = TF_DIR, threads: int | None = None):
        import onnxruntime as ort
        from tokenizers import Tokenizer
        self.dir = d
        self.cfg = json.loads((d / "detector.json").read_text(encoding="utf-8"))
        self.max_len = int(self.cfg.get("max_len", 512))
        self.tok = Tokenizer.from_file(str(d / "tokenizer.json"))
        self.tok.enable_truncation(max_length=self.max_len)
        self.tok.no_padding()
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads or max(1, min(4, (os.cpu_count() or 2)))
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        parts = model_parts(d)
        if not parts:
            raise FileNotFoundError(str(d / "model.onnx"))
        if parts[0].name == "model.onnx":
            src: str | bytes = str(parts[0])
        else:
            src = b"".join(p.read_bytes() for p in parts)
            want = self.cfg.get("sha256")
            if want and hashlib.sha256(src).hexdigest() != want:
                raise ValueError("model.onnx parts are incomplete or damaged")
        self.sess = ort.InferenceSession(src, so, providers=["CPUExecutionProvider"])
        del src
        self.inputs = {i.name for i in self.sess.get_inputs()}
        self._cache: OrderedDict[str, float] = OrderedDict()
        self._lock = threading.Lock()

    @property
    def name(self) -> str:
        return self.cfg.get("name", "transformer")

    def _prep(self, t: str) -> str:
        return normalize_text(t, self.cfg.get("normalize"))

    def _run(self, texts: list[str]) -> np.ndarray:
        encs = [self.tok.encode(self._prep(t)) for t in texts]
        order = np.argsort([len(e.ids) for e in encs])
        out = np.zeros(len(texts), dtype=np.float32)
        i = 0
        while i < len(order):
            L = len(encs[order[i]].ids)
            j = i
            while j < len(order) and (j - i + 1) * max(L, len(encs[order[j]].ids)) <= BATCH_TOKENS:
                L = max(L, len(encs[order[j]].ids))
                j += 1
            j = max(j, i + 1)
            idx = order[i:j]
            L = max(len(encs[k].ids) for k in idx)
            ids = np.zeros((len(idx), L), dtype=np.int64)
            am = np.zeros((len(idx), L), dtype=np.int64)
            for r, k in enumerate(idx):
                n = len(encs[k].ids)
                ids[r, :n] = encs[k].ids
                am[r, :n] = 1
            feed = {"input_ids": ids, "attention_mask": am}
            res = self.sess.run(None, {k: v for k, v in feed.items() if k in self.inputs})[0]
            if self.cfg.get("output") == "logits2":
                ai = int(self.cfg.get("ai_index", 1))
                others = np.delete(res, ai, axis=1)
                m = others.max(axis=1)
                lg = res[:, ai] - (m + np.log(np.exp(others - m[:, None]).sum(axis=1)))
            else:
                lg = res.reshape(-1)
            out[idx] = lg
            i = j
        return out

    def logits(self, texts: list[str]) -> np.ndarray:
        """AI logit per text (higher = more AI-like). Long texts are split into ~300-word pieces."""
        keys = [hashlib.sha1(t.encode("utf-8", "ignore")).hexdigest() for t in texts]
        res = np.zeros(len(texts), dtype=np.float32)
        todo: dict[str, str] = {}
        with self._lock:
            for i, (k, t) in enumerate(zip(keys, texts)):
                if k in self._cache:
                    self._cache.move_to_end(k)
                    res[i] = self._cache[k]
                else:
                    todo[k] = t
        if todo:
            pieces, owner, weight = [], [], []
            for k, t in todo.items():
                w = t.split()
                if len(w) <= PIECE_WORDS + 40:
                    pieces.append(t); owner.append(k); weight.append(max(1, len(w)))
                else:
                    for s in range(0, len(w), PIECE_WORDS):
                        chunk = w[s:s + PIECE_WORDS]
                        if len(chunk) < 40 and s > 0:   # fold a short tail into the previous piece
                            pieces[-1] = pieces[-1] + " " + " ".join(chunk); weight[-1] += len(chunk)
                            continue
                        pieces.append(" ".join(chunk)); owner.append(k); weight.append(len(chunk))
            lg = self._run(pieces)
            acc: dict[str, list[float]] = {}
            for k, l, wt in zip(owner, lg, weight):
                a = acc.setdefault(k, [0.0, 0.0])
                a[0] += float(l) * wt; a[1] += wt
            with self._lock:
                for k, (s, wt) in acc.items():
                    self._cache[k] = s / wt
                    if len(self._cache) > CACHE_SIZE:
                        self._cache.popitem(last=False)
                for i, k in enumerate(keys):
                    if k in acc:
                        res[i] = acc[k][0] / acc[k][1]
        return res


_lock = threading.Lock()
_det: TransformerDetector | None = None
_state = {"tried": False, "error": None}


def get_detector() -> TransformerDetector | None:
    """The loaded neural detector, or None if it is switched off, missing or failed to load."""
    global _det
    with _lock:
        if _state["tried"]:
            return _det
        _state["tried"] = True
        if not settings.neural_detector:
            _state["error"] = "switched off (TEXTLENS_NEURAL_DETECTOR=false)"
            return None
        if not model_parts(TF_DIR):
            _state["error"] = "model files not installed"
            return None
        try:
            _det = TransformerDetector(TF_DIR, settings.neural_threads or None)
            log.info("neural detector loaded: %s", _det.name)
        except Exception as e:  # noqa: BLE001 - any failure means: use the classic ensemble
            _state["error"] = f"could not load ({type(e).__name__})"
            log.error("neural detector unavailable: %s", type(e).__name__)
            _det = None
        return _det


def status() -> dict:
    d = get_detector()
    if d is not None:
        return dict(active=True, name=d.cfg.get("title") or d.name, source=d.cfg.get("source"))
    return dict(active=False, reason=_state["error"])


def reset_for_tests(det: TransformerDetector | None = None, tried: bool = False):
    global _det
    with _lock:
        _det = det
        _state["tried"] = tried
        _state["error"] = None
