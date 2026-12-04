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
if [ ! -x /content/tlenv/bin/python ]; then
  python -m venv /content/tlenv
  /content/tlenv/bin/pip install -q -r "$REPO/backend/requirements.txt" datasketch
fi
cd "$REPO/backend"
[ -f research/data/corpus.jsonl ] || DATA_ROOT="$SRC" /content/tlenv/bin/python research/build_dataset.py | tail -14
echo "setup done"
