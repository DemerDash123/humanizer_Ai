"""Step 4 of the transformer experiment: export desklib to ONNX for the app (no PyTorch needed at runtime)
and measure how much int8 quantisation changes the scores, plus CPU speed with 2 threads (like a small laptop).

Usage: python neural_export.py --out /content/onnx --report onnx_check.json
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.detection.neural import HF_ID, MAX_TOKENS, OnnxScorer, TorchScorer, build_torch_model  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="onnx")
ap.add_argument("--report", default="onnx_check.json")
ap.add_argument("--n", type=int, default=1500)
a = ap.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

import torch
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained(HF_ID)
tok.backend_tokenizer.save(str(out / "tokenizer.json"))
(out / "LICENSE.txt").write_text(f"Model: {HF_ID} (https://huggingface.co/{HF_ID}), MIT License.\n"
                                 "Converted to ONNX for TextLens; weights unchanged apart from int8 quantisation.\n")
fp32 = out / "model.onnx"
if not fp32.exists():
    m = build_torch_model().eval()
    enc = tok(["A short example sentence for export."] * 2, return_tensors="pt", padding="max_length", max_length=32)
    torch.onnx.export(m, (enc["input_ids"], enc["attention_mask"]), str(fp32), dynamo=False,
                      input_names=["input_ids", "attention_mask"], output_names=["logit"], opset_version=17,
                      dynamic_axes={"input_ids": {0: "b", 1: "t"}, "attention_mask": {0: "b", 1: "t"}, "logit": {0: "b"}})
int8 = out / "model.int8.onnx"
if not int8.exists():
    from onnxruntime.quantization import QuantType, quantize_dynamic
    try:
        quantize_dynamic(str(fp32), str(int8), weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul", "Gather"])
    except Exception as e:
        print("Gather quantisation failed, MatMul only:", e)
        quantize_dynamic(str(fp32), str(int8), weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul"])

texts = [json.loads(l) for l in open(Path(__file__).parent / "neural" / "texts" / "val_spans.jsonl", encoding="utf-8")]
random.Random(0).shuffle(texts)
texts = texts[:a.n]
ref = TorchScorer(fp16=False).logits(texts, batch_size=32)
rep = dict(model=HF_ID, n=len(texts), sizes_mb={p.name: round(p.stat().st_size / 2**20) for p in out.glob("*.onnx")})
import shutil, tempfile
for name in ("model.int8.onnx", "model.onnx"):
    d = Path(tempfile.mkdtemp())
    shutil.copy(out / "tokenizer.json", d); (d / name).symlink_to(out / name)
    sc = OnnxScorer(d, threads=2)
    t0 = time.time(); lg = sc.logits(texts[:300], batch_size=8); dt = time.time() - t0
    lg_all = np.concatenate([lg, sc.logits(texts[300:], batch_size=16)])
    words = sum(len(t.split()) for t in texts[:300])
    rep[name] = dict(pearson_vs_torch_fp32=round(float(np.corrcoef(ref, lg_all)[0, 1]), 5),
                     mean_abs_logit_diff=round(float(np.mean(np.abs(ref - lg_all))), 4),
                     sign_agreement=round(float(np.mean((ref > 0) == (lg_all > 0))), 4),
                     cpu_2_threads_seconds_per_1000_words=round(dt / words * 1000, 2))
    print(name, rep[name], flush=True)
Path(a.report).write_text(json.dumps(rep, indent=1))
print(json.dumps(rep, indent=1))
