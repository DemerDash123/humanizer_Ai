#!/usr/bin/env bash
# Continue the detector benchmark (finished models are cached in /content/bench), then the speed test.
cd /content/tl/backend
MODELS="${1:-fakespot_roberta_base,ettin_68m_onnx,ettin_150m_onnx,jaspai_modernbert_raidmix,desklib_deberta_large,vanguard_modernbert_large}"
TEXTLENS_PY=/content/tlenv/bin/python python -u research/bench_transformers.py --out /content/bench --models "$MODELS" 2>&1 | grep --line-buffered -v -i -E "warn|deprecat"
python -u research/bench_speed.py --out /content/bench --models "$MODELS,tabularis_modernbert_base" 2>&1 | grep --line-buffered -v -i -E "warn|deprecat"
echo BENCH_DONE
