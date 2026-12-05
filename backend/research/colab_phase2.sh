#!/usr/bin/env bash
# Phase 2 on Colab: combine the chosen neural model with the classic ensemble, evaluate, build the installer.
#   bash backend/research/colab_phase2.sh <model name>        (after colab_setup.sh and bench_speed.py)
set -euo pipefail
MODEL="${1:?usage: colab_phase2.sh <model name from bench_transformers.CANDIDATES>}"
REPO=/content/tl
B=$REPO/backend
TF=/content/bench/onnx/$MODEL
OUT=/content/out
mkdir -p "$OUT"
cd "$REPO" && git pull -q
[ -f "$TF/model.onnx" ] || { echo "no int8 model in $TF: run bench_speed.py for $MODEL first"; exit 1; }

# TextLens's pinned packages + Colab's GPU torch/transformers/onnxruntime-gpu/tokenizers
if ! /content/tlgpu/bin/python -c "import sklearn, torch, tokenizers, onnxruntime, fastapi" 2>/dev/null; then
  rm -rf /content/tlgpu
  grep -v -E '^(onnxruntime|tokenizers)' "$B/requirements.txt" > /tmp/req_gpu.txt
  if python3 -c 'import sys; sys.exit(sys.version_info < (3, 12))'; then
    uv venv -q --system-site-packages /content/tlgpu            # reuse the VM's GPU torch/transformers
    uv pip install -q --python /content/tlgpu/bin/python -r /tmp/req_gpu.txt datasketch
  else                                                          # older system Python (e.g. Kaggle): own 3.12 + GPU torch
    uv venv -q --python 3.12 /content/tlgpu
    uv pip install -q --python /content/tlgpu/bin/python -r /tmp/req_gpu.txt datasketch torch transformers \
        onnxruntime-gpu tokenizers onnx
  fi
fi
PY=/content/tlgpu/bin/python
cd "$B"
python research/modern_sets.py
BACKEND=torch
case "$MODEL" in ettin_*) BACKEND=ortgpu ;; esac

echo "== 1. train the combined stacker ($MODEL, $BACKEND)"
git checkout -q -- app/detection/artifacts/detector.joblib      # always start from the classic 1.x model
TEXTLENS_RESEARCH_NEURAL="$BACKEND:$TF" $PY research/train_stacker_tf.py --tf-dir "$TF" ${STACK_ARGS---cautious-cap 0.03}

echo "== 2. parity: GPU research backend vs the shipped int8 model on the CPU"
$PY - <<PYEOF
import json, random, sys
sys.path.insert(0, "research")
import neural_research
from common import load_corpus, truncate_words
rng = random.Random(1)
docs = [r for r in load_corpus() if r["split"] == "test"]
rng.shuffle(docs)
texts = [truncate_words(r["text"], 300) for r in docs[:300]]
res = neural_research.parity("$TF", texts, "$BACKEND")
print("parity", json.dumps(res))
json.dump(res, open("research/results/parity.json", "w"))
PYEOF

echo "== 3. full evaluation (same code path as the app)"
DATA_ROOT=/content/src TEXTLENS_RESEARCH_NEURAL="$BACKEND:$B/app/detection/artifacts/transformer" $PY research/evaluate.py 2>&1 | grep -v -i warn
$PY research/make_report.py

echo "== 4. analysis time with the shipped int8 model on 2 CPU threads"
$PY - <<'PYEOF'
import json, time, random, sys
sys.path.insert(0, "research")
from app.config import settings
settings.neural_threads = 2
from app.detection import transformer as tfm
tfm.reset_for_tests(None, tried=False)
from app.detection.engine import analyze_blocks, get_model
from app.services.extraction import blocks_from_plain
from app.detection.engine import Block
from common import load_corpus
docs = [r for r in load_corpus() if r["split"] == "test" and len(r["text"].split()) > 350]
random.Random(2).shuffle(docs)
text = "\n\n".join(r["text"] for r in docs[:4])
words = len(text.split())
blocks = [Block(id=b.id, text=b.text, kind=b.kind) for b in blocks_from_plain(text)]
m = get_model(); assert m.neural_active(), tfm.status()
analyze_blocks(blocks[:3], explain=False)
t = time.time(); r = analyze_blocks(blocks, explain=True); dt = time.time() - t
out = dict(words=words, seconds=round(dt, 1), verdict=r["verdict"], threads=2)
print("cpu_timing", json.dumps(out)); json.dump(out, open("research/results/cpu_timing.json", "w"))
PYEOF

echo "== 5. model-selection tables (benchmark + humanizer results gathered into research/results)"
for f in /content/bench/bench_results.json /content/bench/speed_results.json /content/bench/human_groups.json \
         /content/hbench/humanizer_summary.json /content/hbench/humanizer_cpu.json; do
  if [ -f "$f" ]; then cp "$f" research/results/; fi
done
$PY research/make_model_selection.py

echo "== 6. installer"
command -v makensis >/dev/null || (apt-get -qq update && apt-get -qq install -y nsis) >/dev/null || true
cd "$REPO"
if command -v makensis >/dev/null && PIP="python -m pip" bash installer/build_installer.sh; then
  cp installer/build/TextLens-Setup-*.exe "$OUT/"
else
  echo "INSTALLER NOT BUILT (no makensis or the build failed); everything else continues"
fi
# everything the repo needs, at its repo path (the model as <=45 MB parts: GitHub's 100 MB file limit)
$PY backend/research/split_model.py backend/app/detection/artifacts/transformer
tar czf "$OUT/textlens-2.0-repo-files.tgz" -C "$REPO" backend/app/detection/artifacts/detector.joblib \
    $(cd "$REPO" && ls backend/app/detection/artifacts/transformer/model.onnx.part* backend/app/detection/artifacts/transformer/*.json) \
    backend/research/results docs/EVALUATION.md docs/MODEL_SELECTION.md
cp docs/EVALUATION.md docs/MODEL_SELECTION.md "$OUT/"
ls -la "$OUT"
echo PHASE2_DONE
