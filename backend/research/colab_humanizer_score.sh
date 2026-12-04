#!/usr/bin/env bash
# Humanizer benchmark, judging step: meaning similarity + blind judge (Gemma 4 12B, not a candidate).
cd /content/tl/backend
ollama pull gemma4:12b-it-qat >/dev/null 2>&1 && echo "pulled judge" || echo "JUDGE PULL FAILED"
pip install -q sentence-transformers
python research/eval_humanizer.py score --out /content/hbench --judge gemma4:12b-it-qat 2>&1 | grep -v -i -E "warn|deprecat"
echo HUMANIZER_SCORE_DONE
