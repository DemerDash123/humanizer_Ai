"""Optional transformer detector (desklib/ai-text-detector-v1.01, DeBERTa-v3-large, MIT licence).

The classical ensemble always runs. When a neural model is installed AND a combiner fitted on
validation data exists (artifacts/neural_combiner.json), each scored text gets a second opinion from
the transformer and the two logits are merged by a per-length logistic combiner. Without either file
the app behaves exactly as before.

Backends
  * onnx  - onnxruntime + tokenizers (used by the app; no PyTorch needed). Model dir must contain
            model.onnx (or model.int8.onnx) and tokenizer.json.
  * torch - transformers + PyTorch (used for research / Colab evaluation and for the ONNX export).
"""
from __future__ import annotations

import json
import math
import os
import threading
from pathlib import Path

import numpy as np

from .text_utils import word_count

HF_ID = "desklib/ai-text-detector-v1.01"
MAX_TOKENS = 512          # model card uses 768; 512 keeps CPU latency reasonable
PIECE_WORDS = 320         # long texts are split into pieces of about this many words
ARTIFACTS = Path(__file__).resolve().parent / "artifacts"
COMBINER_PATH = ARTIFACTS / "neural_combiner.json"


def default_model_dir() -> Path:
    env = os.environ.get("TEXTLENS_NEURAL_MODEL_DIR")
    if env:
        return Path(env)
    base = Path(os.environ.get("LOCALAPPDATA", Path.home() / ".local" / "share")) / "TextLens" / "models"
    return base / "desklib-ai-text-detector-v1.01"


def split_pieces(text: str, piece_words: int = PIECE_WORDS) -> list[str]:
    words = text.split()
    if len(words) <= piece_words:
        return [text]
    n = math.ceil(len(words) / piece_words)
    size = math.ceil(len(words) / n)
    return [" ".join(words[i:i + size]) for i in range(0, len(words), size)]


class _Base:
    name = HF_ID

    def _logits_batch(self, texts: list[str]) -> np.ndarray:  # pragma: no cover - implemented by backends
        raise NotImplementedError

    def logits(self, texts: list[str], batch_size: int = 16) -> np.ndarray:
        """One AI-logit per text; long texts are scored piecewise and averaged (weighted by words)."""
        pieces, owner, weight = [], [], []
        for i, t in enumerate(texts):
            for p in split_pieces(t):
                pieces.append(p); owner.append(i); weight.append(max(1, word_count(p)))
        order = sorted(range(len(pieces)), key=lambda k: len(pieces[k]))  # length-sorted batches = less padding
        out = np.zeros(len(pieces), dtype=np.float64)
        for s in range(0, len(order), batch_size):
            idx = order[s:s + batch_size]
            out[idx] = self._logits_batch([pieces[k] for k in idx])
        res = np.zeros(len(texts)); wsum = np.zeros(len(texts))
        for k, i in enumerate(owner):
            res[i] += out[k] * weight[k]; wsum[i] += weight[k]
        return res / np.maximum(wsum, 1)


class OnnxScorer(_Base):
    def __init__(self, model_dir: Path, threads: int | None = None):
        import onnxruntime as ort
        from tokenizers import Tokenizer
        model_dir = Path(model_dir)
        onnx_path = next((model_dir / n for n in ("model.int8.onnx", "model.onnx") if (model_dir / n).exists()), None)
        if onnx_path is None:
            raise FileNotFoundError(f"no model.onnx in {model_dir}")
        self.tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self.tok.enable_truncation(MAX_TOKENS)
        so = ort.SessionOptions()
        if threads:
            so.intra_op_num_threads = threads
        providers = [p for p in ("CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider")
                     if p in ort.get_available_providers()]
        self.sess = ort.InferenceSession(str(onnx_path), so, providers=providers)
        self.variant = onnx_path.name

    def _logits_batch(self, texts):
        enc = self.tok.encode_batch(texts)
        L = max(len(e.ids) for e in enc)
        ids = np.zeros((len(enc), L), dtype=np.int64); mask = np.zeros((len(enc), L), dtype=np.int64)
        for i, e in enumerate(enc):
            ids[i, :len(e.ids)] = e.ids; mask[i, :len(e.ids)] = 1
        return self.sess.run(None, {"input_ids": ids, "attention_mask": mask})[0].reshape(-1)


def build_torch_model(hf_id: str = HF_ID):
    """The desklib architecture: DeBERTa encoder + attention-masked mean pooling + linear head."""
    import torch
    from transformers import AutoConfig, AutoModel, PreTrainedModel

    class DesklibAIDetectionModel(PreTrainedModel):
        config_class = AutoConfig

        def __init__(self, config):
            super().__init__(config)
            self.model = AutoModel.from_config(config)
            self.classifier = torch.nn.Linear(config.hidden_size, 1)
            self.init_weights()

        def forward(self, input_ids, attention_mask):
            h = self.model(input_ids=input_ids, attention_mask=attention_mask)[0]
            m = attention_mask.unsqueeze(-1).expand(h.size()).float()
            pooled = (h * m).sum(1) / m.sum(1).clamp(min=1e-9)
            return self.classifier(pooled)

    return DesklibAIDetectionModel.from_pretrained(hf_id)


class TorchScorer(_Base):
    def __init__(self, hf_id: str = HF_ID, device: str | None = None, fp16: bool = True):
        import torch
        from transformers import AutoTokenizer
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(hf_id)
        self.model = build_torch_model(hf_id).to(self.device).eval()
        self.fp16 = fp16 and self.device == "cuda"
        self.variant = "torch-fp16" if self.fp16 else "torch-fp32"

    def _logits_batch(self, texts):
        torch = self.torch
        enc = self.tok(texts, truncation=True, max_length=MAX_TOKENS, padding=True, return_tensors="pt").to(self.device)
        with torch.inference_mode(), torch.autocast(self.device, enabled=self.fp16):
            out = self.model(enc["input_ids"], enc["attention_mask"])
        return out.float().cpu().numpy().reshape(-1)


def text_key(text: str) -> bytes:
    import hashlib
    return hashlib.sha1(text.encode("utf-8")).digest()


class CachedScorer(_Base):
    """Research helper: logits looked up from a precomputed table (npz with 'keys' = sha1 digests, 'logits')."""

    def __init__(self, path):
        z = np.load(path)
        self.table = dict(zip((bytes(k) for k in z["keys"]), z["logits"].astype(float)))
        self.missing = 0
        self.variant = "cache"

    def logits(self, texts, batch_size=0):
        out = []
        for t in texts:
            v = self.table.get(text_key(t))
            if v is None:
                self.missing += 1
                v = float("nan")
            out.append(v)
        return np.asarray(out, dtype=np.float64)


class CollectScorer(_Base):
    """Research helper: records every text the engine would send to the transformer (one file per process)."""

    def __init__(self, out_dir):
        self.path = Path(out_dir) / f"texts-{os.getpid()}.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.variant = "collect"

    def logits(self, texts, batch_size=0):
        with open(self.path, "a", encoding="utf-8") as f:
            for t in texts:
                f.write(json.dumps(t) + "\n")
        return np.full(len(texts), np.nan)


class _PassThrough:
    thresholds = None

    def combine(self, p_ens, neural_logit, nwords):
        return p_ens


# ---------------------------------------------------------------- combiner
class Combiner:
    """Per-length-bucket logistic merge of the ensemble logit and the transformer logit."""

    def __init__(self, spec: dict):
        self.spec = spec
        self.weights = spec["weights"]        # bucket -> [bias, w_ensemble, w_neural]
        self.thresholds = spec["thresholds"]  # same shape as DetectorModel.meta["thresholds"]

    @staticmethod
    def bucket(n):
        return "lt40" if n < 40 else "40-100" if n < 100 else "100-250" if n < 250 else "250+"

    def combine(self, p_ens: np.ndarray, neural_logit: np.ndarray, nwords) -> np.ndarray:
        le = np.log(np.clip(p_ens, 1e-6, 1 - 1e-6) / (1 - np.clip(p_ens, 1e-6, 1 - 1e-6)))
        out = np.array(p_ens, dtype=np.float64)
        for i, (a, b, n) in enumerate(zip(le, neural_logit, nwords)):
            if not np.isfinite(b):
                continue
            w = self.weights[self.bucket(n)]
            out[i] = 1 / (1 + math.exp(-(w[0] + w[1] * a + w[2] * b)))
        return out


_lock = threading.Lock()
_state: dict = {}


def get_neural():
    """(scorer, combiner) when both are available, else (None, None). Never raises."""
    with _lock:
        if "loaded" in _state:
            return _state["scorer"], _state["combiner"]
        scorer = combiner = None
        _state["error"] = None
        if os.environ.get("TEXTLENS_NEURAL_COLLECT"):             # research: list texts, skip scoring
            scorer, combiner = CollectScorer(os.environ["TEXTLENS_NEURAL_COLLECT"]), _PassThrough()
        elif os.environ.get("TEXTLENS_NEURAL_CACHE"):              # research: precomputed logits
            scorer = CachedScorer(os.environ["TEXTLENS_NEURAL_CACHE"])
            combiner = Combiner(json.loads(Path(os.environ.get("TEXTLENS_NEURAL_COMBINER", COMBINER_PATH)).read_text()))
        elif os.environ.get("TEXTLENS_NEURAL", "auto").lower() not in ("0", "false", "off", "no"):
            try:
                if COMBINER_PATH.exists():
                    combiner = Combiner(json.loads(COMBINER_PATH.read_text()))
                    scorer = OnnxScorer(default_model_dir())
            except Exception as e:  # missing model, missing onnxruntime/tokenizers, bad file
                _state["error"] = f"{e.__class__.__name__}: {e}"
                scorer = combiner = None
        _state.update(loaded=True, scorer=scorer, combiner=combiner)
        return scorer, combiner


def neural_status() -> dict:
    s, c = get_neural()
    return dict(enabled=s is not None, model=HF_ID if s else None, variant=getattr(s, "variant", None),
                error=_state.get("error"))


def set_neural(scorer, combiner):
    """Tests / research: inject a scorer and combiner (None, None disables)."""
    with _lock:
        _state.update(loaded=True, scorer=scorer, combiner=combiner, error=None)
