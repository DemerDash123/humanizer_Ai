#!/usr/bin/env bash
# After colab_ft3.sh: score the third fine-tune everywhere, per-group false positives, int8 export + CPU speed.
cd /content/tl/backend
F='grep --line-buffered -v -i -E warn|deprecat|onnxruntime'
EXTRA="ft_logo=/content/ft/fakespot_ft_logo:seqcls:512,ft_all=/content/ft/fakespot_ft_all:seqcls:512,ft2_all=/content/ft/fakespot_ft2_all:seqcls:512,soup=/content/ft/fakespot_soup:seqcls:512,ft3_all=/content/ft/fakespot_ft3_all:seqcls:512"
B="python -u research/bench_transformers.py --out /content/bench --extra $EXTRA"
TEXTLENS_PY=/content/tlenv/bin/python $B --models ft3_all 2>&1 | $F
$B --summarize-only --models "tabularis_modernbert_base,fakespot_roberta_base,desklib_deberta_large,ft_logo,ft_all,ft2_all,soup,ft3_all,ettin_68m_onnx" 2>&1 | $F
python research/liang_breakdown.py | grep -E "^(textlens_current|ft_all|ft2_all|ft3_all):"
python -u research/bench_speed.py --out /content/bench --extra "$EXTRA" --models ft3_all 2>&1 | $F
echo AFTER_FT3_DONE
