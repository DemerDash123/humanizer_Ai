#!/usr/bin/env bash
# Humanizer benchmark, judging step: meaning similarity + blind judge (Gemma 4 12B, not a candidate).
bash "$(dirname "$0")/colab_ollama_up.sh" || exit 1
cd /content/tl/backend
out=$(ollama pull gemma4:12b-it-qat 2>&1) && echo "pulled judge" || { echo "JUDGE PULL FAILED: $(echo "$out" | tail -n 1)"; exit 1; }
pip install -q sentence-transformers
python research/eval_humanizer.py score --out /content/hbench --judge gemma4:12b-it-qat 2>&1 | grep -v -i -E "warn|deprecat"
echo HUMANIZER_SCORE_DONE
