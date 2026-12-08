"""Step 1 of the transformer experiment (CPU, minutes): list every text the transformer must score.

Writes research/neural/texts/*.jsonl: validation spans (for fitting the combiner) and every text the
engine would send to the transformer during evaluate.py (segmentation only, no scoring).
"""
import json
import os
import random
import shutil
import subprocess
import sys
from pathlib import Path

from common import load_corpus, sample_spans

HERE = Path(__file__).resolve().parent
OUT = HERE / "neural" / "texts"
shutil.rmtree(OUT, ignore_errors=True)
OUT.mkdir(parents=True)

rng = random.Random(7)                      # same seed and order as calibrate.py / neural_fit.py
val = [r for r in load_corpus() if r["split"] == "val"]
with open(OUT / "val_spans.jsonl", "w", encoding="utf-8") as f:
    for r in val:
        for _, t in sample_spans(r, rng):
            f.write(json.dumps(t) + "\n")

env = dict(os.environ, TEXTLENS_NEURAL_COLLECT=str(OUT), EVAL_OUT="evaluation_collect_only.json",
           PYTHONPATH=str(HERE.parent))
subprocess.run([sys.executable, str(HERE / "evaluate.py")], env=env, check=True, cwd=HERE)
n = sum(1 for p in OUT.glob("*.jsonl") for _ in open(p, encoding="utf-8"))
print("texts listed:", n)
