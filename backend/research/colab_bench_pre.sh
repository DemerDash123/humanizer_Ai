#!/usr/bin/env bash
# Score everything that does not need the all-chatbots fine-tune (runs while it trains).
cd /content/tl/backend
EXTRA="ft_logo=/content/ft/fakespot_ft_logo:seqcls:512"
TEXTLENS_PY=/content/tlenv/bin/python python -u research/bench_transformers.py --out /content/bench --extra "$EXTRA" \
    --models tabularis_modernbert_base,fakespot_roberta_base,desklib_deberta_large,ft_logo \
    2>&1 | grep --line-buffered -v -i -E "warn|deprecat|onnxruntime"
echo PRE_DONE
