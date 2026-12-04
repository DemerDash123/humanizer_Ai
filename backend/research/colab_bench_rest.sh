#!/usr/bin/env bash
# Continue the detector benchmark (finished models are cached in /content/bench), then the speed test.
#   bash colab_bench_rest.sh [models to score] [models to speed-test]
cd /content/tl/backend
MODELS="${1:-jaspai_modernbert_raidmix,desklib_deberta_large,vanguard_modernbert_large,ettin_68m_onnx}"
SPEED="${2:-ettin_68m_onnx,fakespot_roberta_base,tabularis_modernbert_base,jaspai_modernbert_raidmix,desklib_deberta_large,vanguard_modernbert_large}"
ALL="tabularis_modernbert_base,fakespot_roberta_base,$MODELS"
TEXTLENS_PY=/content/tlenv/bin/python python -u research/bench_transformers.py --out /content/bench --models "$ALL" ${EXTRA:+--extra "$EXTRA"} 2>&1 | grep --line-buffered -v -i -E "warn|deprecat|onnxruntime"
python -u research/bench_speed.py --out /content/bench --models "$SPEED" ${EXTRA:+--extra "$EXTRA"} 2>&1 | grep --line-buffered -v -i -E "warn|deprecat"
echo BENCH_DONE
