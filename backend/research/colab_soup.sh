#!/usr/bin/env bash
# Weight-average ("soup") of the two final fine-tunes, then the same benchmark + per-group false positives.
cd /content/tl/backend
F='grep --line-buffered -v -i -E warn|deprecat|onnxruntime'
python research/model_soup.py /content/ft/fakespot_soup /content/ft/fakespot_ft_all /content/ft/fakespot_ft2_all 0.5 2>&1 | $F
EXTRA="ft_logo=/content/ft/fakespot_ft_logo:seqcls:512,ft_all=/content/ft/fakespot_ft_all:seqcls:512,ft2_all=/content/ft/fakespot_ft2_all:seqcls:512,soup=/content/ft/fakespot_soup:seqcls:512"
B="python -u research/bench_transformers.py --out /content/bench --extra $EXTRA"
TEXTLENS_PY=/content/tlenv/bin/python $B --models soup 2>&1 | $F
$B --summarize-only --models "tabularis_modernbert_base,fakespot_roberta_base,desklib_deberta_large,ft_logo,ft_all,ft2_all,soup,ettin_68m_onnx" 2>&1 | $F
python research/liang_breakdown.py | grep -E "^(textlens_current|ft_all|ft2_all|soup):"
echo SOUP_DONE
