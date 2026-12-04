#!/usr/bin/env bash
# Humanizer quality benchmark on Colab (after colab_setup.sh). Uses GROQ_API_KEY from the environment if set.
set -uo pipefail
REPO=/content/tl
OUT=/content/hbench
LOCAL_MODELS="qwen2.5:3b,qwen3.5:4b,qwen3.5:2b,phi4-mini"
CLOUD_MODELS="openai/gpt-oss-120b,qwen/qwen3.8-27b"
JUDGE="gemma4:12b-it-qat"
mkdir -p "$OUT"
bash "$(dirname "$0")/colab_ollama_up.sh" || exit 1
PULL="${LOCAL_MODELS//,/ }"
[ -n "${GEN_ONLY:-}" ] || PULL="$PULL $JUDGE"
OK_MODELS=""
for m in $PULL; do
  if out=$(ollama pull "$m" 2>&1); then echo "pulled $m"; else echo "PULL FAILED $m: $(echo "$out" | tail -n 1)"; continue; fi
  case ",$LOCAL_MODELS," in *",$m,"*) OK_MODELS="$OK_MODELS${OK_MODELS:+,}$m" ;; esac
done
[ -n "$OK_MODELS" ] || { echo "no local model could be pulled"; exit 1; }
LOCAL_MODELS="$OK_MODELS"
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
