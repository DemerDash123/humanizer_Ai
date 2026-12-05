#!/usr/bin/env bash
# Whole-pipeline comparison of candidate neural models before phase 2: for each model, fit the stacker
# (classic components + that model) and measure flag rates on the deciding sets (quick_system_check.py).
#   bash backend/research/colab_compare_stacked.sh ft3_all ft4_all       -> research/results/system_checks.jsonl
set -uo pipefail
B=/content/tl/backend
if ! /content/tlgpu/bin/python -c "import sklearn, torch, tokenizers, onnxruntime, fastapi" 2>/dev/null; then
  rm -rf /content/tlgpu
  uv venv -q --system-site-packages /content/tlgpu
  grep -v -E '^(onnxruntime|tokenizers)' "$B/requirements.txt" > /tmp/req_gpu.txt
  uv pip install -q --python /content/tlgpu/bin/python -r /tmp/req_gpu.txt datasketch
fi
PY=/content/tlgpu/bin/python
cd "$B"
export DATA_ROOT=/content/src
for M in "$@"; do
  TF=/content/bench/onnx/$M
  [ -f "$TF/model.onnx" ] || { echo "skip $M: no int8 model"; continue; }
  echo "== $M: stacker"
  git checkout -q -- app/detection/artifacts/detector.joblib
  TEXTLENS_RESEARCH_NEURAL="torch:$TF" $PY research/train_stacker_tf.py --tf-dir "$TF" ${STACK_ARGS---domain-fpr-cap 0.03} 2>&1 | grep -v -i -E "warn|deprecat"
  cp app/detection/artifacts/detector.joblib "/content/stack_$M.joblib"
  echo "== $M: system check"
  TEXTLENS_RESEARCH_NEURAL="torch:$TF" $PY research/quick_system_check.py "$M" 2>&1 | grep -v -i -E "warn|deprecat"
done
git checkout -q -- app/detection/artifacts/detector.joblib app/detection/artifacts/transformer 2>/dev/null || true
echo "== classic (TextLens 1.0) for comparison"
TEXTLENS_NEURAL_DETECTOR=false $PY research/quick_system_check.py textlens_1.0 2>&1 | grep -v -i -E "warn|deprecat"
echo COMPARE_DONE
