#!/usr/bin/env bash
# After colab_ft2.sh: score the new model everywhere, per-group false positives, int8 export + CPU speed.
cd /content/tl/backend
F='grep --line-buffered -v -i -E warn|deprecat|onnxruntime'
EXTRA="ft_logo=/content/ft/fakespot_ft_logo:seqcls:512,ft_all=/content/ft/fakespot_ft_all:seqcls:512,ft2_all=/content/ft/fakespot_ft2_all:seqcls:512"
B="python -u research/bench_transformers.py --out /content/bench --extra $EXTRA"
TEXTLENS_PY=/content/tlenv/bin/python $B --models ft2_all 2>&1 | $F
$B --summarize-only --models "tabularis_modernbert_base,fakespot_roberta_base,desklib_deberta_large,ft_logo,ft_all,ft2_all,ettin_68m_onnx" 2>&1 | $F
python research/liang_breakdown.py | grep -E "^(textlens_current|ft_all|ft2_all|ft_logo):"
python -u research/bench_speed.py --out /content/bench --extra "$EXTRA" --models ft2_all 2>&1 | $F
echo AFTER_FT2_DONE
