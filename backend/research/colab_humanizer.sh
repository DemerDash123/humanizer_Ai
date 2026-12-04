#!/usr/bin/env bash
# Humanizer quality benchmark on Colab (after colab_setup.sh). Uses GROQ_API_KEY from the environment if set.
set -uo pipefail
REPO=/content/tl
OUT=/content/hbench
LOCAL_MODELS="qwen2.5:3b,qwen3.5:4b,qwen3.5:2b,phi4-mini"
CLOUD_MODELS="openai/gpt-oss-120b,qwen/qwen3.8-27b"
JUDGE="gemma4:12b-it-qat"
mkdir -p "$OUT"
command -v ollama >/dev/null || (curl -fsSL https://ollama.com/install.sh | sh) > /content/ollama_install.log 2>&1
if ! curl -s localhost:11434/api/tags >/dev/null; then
  (OLLAMA_KEEP_ALIVE=10m nohup ollama serve > /content/ollama.log 2>&1 &)
  sleep 6
fi
PULL="${LOCAL_MODELS//,/ }"
[ -n "${GEN_ONLY:-}" ] || PULL="$PULL $JUDGE"
for m in $PULL; do ollama pull "$m" >/dev/null 2>&1 && echo "pulled $m" || echo "PULL FAILED $m"; done
cd "$REPO/backend"
python research/eval_humanizer.py items --out "$OUT" 2>&1 | grep -v -i warn
/content/tlenv/bin/python research/eval_humanizer.py gen --out "$OUT" --models "$LOCAL_MODELS" 2>&1 | grep -v -i warn
if [ -n "${GROQ_API_KEY:-}" ]; then
  TEXTLENS_HUMANIZER_API_KEY="$GROQ_API_KEY" /content/tlenv/bin/python research/eval_humanizer.py gen --out "$OUT" \
      --provider groq --models "$CLOUD_MODELS" 2>&1 | grep -v -i warn
else
  echo "no GROQ_API_KEY: skipping cloud models"
fi
if [ -n "${GEN_ONLY:-}" ]; then echo HUMANIZER_GEN_DONE; exit 0; fi
pip install -q sentence-transformers
python research/eval_humanizer.py score --out "$OUT" --judge "$JUDGE" 2>&1 | grep -v -i -E "warn|deprecat"
python research/eval_humanizer.py cpu --out "$OUT" --models "$LOCAL_MODELS" 2>&1 | grep -v -i warn
echo HUMANIZER_DONE
