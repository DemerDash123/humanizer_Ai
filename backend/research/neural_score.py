"""Step 2 of the transformer experiment (GPU recommended): score every listed text with desklib.

Writes research/neural/logits.npz (keys = sha1 of text, logits). Resumable: already-scored texts are skipped.
Usage: python neural_score.py [--batch 64]
"""
import argparse
import json
import time
from pathlib import Path

import sys
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.detection.neural import TorchScorer, text_key

HERE = Path(__file__).resolve().parent
TEXTS = HERE / "neural" / "texts"
OUT = HERE / "neural" / "logits.npz"

ap = argparse.ArgumentParser()
ap.add_argument("--batch", type=int, default=64)
args = ap.parse_args()

seen, texts = set(), []
for p in sorted(TEXTS.glob("*.jsonl")):
    for line in open(p, encoding="utf-8"):
        t = json.loads(line)
        k = text_key(t)
        if k not in seen:
            seen.add(k); texts.append(t)
done = {}
if OUT.exists():
    z = np.load(OUT)
    done = dict(zip((bytes(k) for k in z["keys"]), z["logits"]))
todo = [t for t in texts if text_key(t) not in done]
print(f"unique texts {len(texts)}, already scored {len(done)}, to score {len(todo)}")

sc = TorchScorer()
print("device", sc.device, sc.variant)
t0 = time.time()
CH = 20000
for s in range(0, len(todo), CH):
    part = todo[s:s + CH]
    lg = sc.logits(part, batch_size=args.batch)
    for t, v in zip(part, lg):
        done[text_key(t)] = float(v)
    np.savez(OUT, keys=np.array(list(done.keys()), dtype="S20"), logits=np.array(list(done.values()), dtype=np.float32))
    print(f"{s + len(part)}/{len(todo)} scored, {time.time() - t0:.0f}s", flush=True)
print("saved", OUT)
