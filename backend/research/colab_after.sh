#!/usr/bin/env bash
# After a fine-tune:  bash colab_after.sh ft3   -> scores ft3_all on every benchmark set, re-summarizes all models,
# per-group human false positives (human_groups.json), int8 ONNX export + CPU speed. Ends with AFTER_<NAME>_DONE.
N="${1:?usage: colab_after.sh ft3}"
cd /content/tl/backend
F='grep --line-buffered -v -i -E warn|deprecat|onnxruntime'
EXTRA="ft_logo=/content/ft/fakespot_ft_logo:seqcls:512,ft_all=/content/ft/fakespot_ft_all:seqcls:512,ft2_all=/content/ft/fakespot_ft2_all:seqcls:512,soup=/content/ft/fakespot_soup:seqcls:512,ft3_all=/content/ft/fakespot_ft3_all:seqcls:512,ft4_all=/content/ft/fakespot_ft4_all:seqcls:512,ft5_all=/content/ft/fakespot_ft5_all:seqcls:512"
B="python -u research/bench_transformers.py --out /content/bench --extra $EXTRA"
TEXTLENS_PY=/content/tlenv/bin/python $B --models "${N}_all" 2>&1 | $F
$B --summarize-only --models "tabularis_modernbert_base,fakespot_roberta_base,desklib_deberta_large,ft_logo,ft_all,ft2_all,soup,ft3_all,ft4_all,ft5_all,ettin_68m_onnx" 2>&1 | $F
python research/liang_breakdown.py
python -u research/bench_speed.py --out /content/bench --extra "$EXTRA" --models "${N}_all" 2>&1 | $F
echo "AFTER_$(echo "$N" | tr a-z A-Z)_DONE"
