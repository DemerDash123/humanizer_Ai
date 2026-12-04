#!/usr/bin/env bash
# Fine-tune on Colab: (1) with two 2026 chatbots held out, to measure unseen-chatbot detection,
# (2) on all seven chatbots: the model that would ship. Run in the background; log in /content/ft.log
set -euo pipefail
cd /content/tl/backend
[ -f research/data/modern_train.jsonl ] || python research/modern_sets.py
BASE="${BASE:-fakespot-ai/roberta-base-ai-text-detection-v1}"
NAME="${NAME:-fakespot_ft}"
HOLD="${HOLD-x-ai/grok-4.6,openai/gpt-5.6-luna-pro}"
python -u research/finetune_neural.py --base "$BASE" --out "/content/ft/${NAME}_logo" --holdout-gens "$HOLD" \
    --epochs 1 --bs 16 --eval-every 2500 2>&1 | grep --line-buffered -v -i -E "warn|deprecat"
echo FT_LOGO_DONE
python -u research/finetune_neural.py --base "$BASE" --out "/content/ft/${NAME}_all" \
    --epochs 1 --bs 16 --eval-every 2500 2>&1 | grep --line-buffered -v -i -E "warn|deprecat"
echo FT_ALL_DONE
