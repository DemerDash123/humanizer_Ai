#!/usr/bin/env bash
# Final detector comparison on Colab (after colab_ft.sh): fine-tuned models + remaining candidates, then CPU speed.
cd /content/tl/backend
F='grep --line-buffered -v -i -E warn|deprecat|onnxruntime'
EXTRA="ft_logo=/content/ft/fakespot_ft_logo:seqcls:512,ft_all=/content/ft/fakespot_ft_all:seqcls:512"
FULL="tabularis_modernbert_base,fakespot_roberta_base,desklib_deberta_large,ft_logo,ft_all"
QUICK="vanguard_modernbert_large,jaspai_modernbert_raidmix"
B="python -u research/bench_transformers.py --out /content/bench --extra $EXTRA"
TEXTLENS_PY=/content/tlenv/bin/python $B --models "$FULL" 2>&1 | $F
$B --skip-textlens --models "$QUICK" --subset val,modern_2026_test,claude_probe,heldout_nonnative,heldout_liang 2>&1 | $F
$B --skip-textlens --models ettin_68m_onnx 2>&1 | $F
$B --summarize-only --models "$FULL,ettin_68m_onnx,$QUICK" 2>&1 | $F
python -u research/bench_speed.py --out /content/bench --extra "$EXTRA" \
    --models ft_all,fakespot_roberta_base,ettin_68m_onnx,desklib_deberta_large 2>&1 | $F
echo BENCH_FINAL_DONE
