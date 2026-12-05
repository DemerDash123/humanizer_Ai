#!/usr/bin/env bash
# One-time Colab setup for the transformer benchmark. Run from the repo root:  bash backend/research/colab_setup.sh
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
SRC=/content/src
mkdir -p "$SRC/mbzuai-nlp" "$SRC/vivek3141" "$SRC/weixin-liang"
[ -d "$SRC/mbzuai-nlp/M4" ] || git clone -q --depth 1 https://github.com/mbzuai-nlp/M4 "$SRC/mbzuai-nlp/M4"
[ -d "$SRC/vivek3141/ghostbuster-data" ] || git clone -q --depth 1 https://github.com/vivek3141/ghostbuster-data "$SRC/vivek3141/ghostbuster-data"
[ -d "$SRC/weixin-liang/chatgpt-detector-bias" ] || git clone -q --depth 1 https://github.com/Weixin-Liang/ChatGPT-Detector-Bias "$SRC/weixin-liang/chatgpt-detector-bias"
echo "corpora ready"

# GPU-side packages (Colab already has torch, transformers, datasets, scikit-learn)
pip install -q onnx onnxruntime-gpu tokenizers psutil datasketch "huggingface_hub>=0.30"

# Separate environment with TextLens's exact pinned versions, for the current model and the dataset build
# (Colab's Python has no ensurepip, so use uv to make the environment)
if ! /content/tlenv/bin/python -c "import sklearn, datasketch, fastapi" 2>/dev/null; then
  rm -rf /content/tlenv   # remove a half-made environment from an earlier failed attempt
  pip install -q uv
  uv venv -q --python 3.12 /content/tlenv      # TextLens's pins need Python 3.12+; uv fetches it if the VM has an older one
  uv pip install -q --python /content/tlenv/bin/python -r "$REPO/backend/requirements.txt" datasketch
fi
cd "$REPO/backend"
[ -f research/data/corpus.jsonl ] || DATA_ROOT="$SRC" /content/tlenv/bin/python research/build_dataset.py | tail -14
echo "setup done"
