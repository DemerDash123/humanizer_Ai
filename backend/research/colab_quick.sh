#!/usr/bin/env bash
# Quick look at one (fine-tuned) model on the deciding sets: bash colab_quick.sh <name> <model dir>
cd /content/tl/backend
python -u research/bench_transformers.py --out /content/bench --skip-textlens --models "$1" \
    --extra "$1=$2:seqcls:512" --subset val,modern_2026_test,claude_probe,heldout_nonnative,heldout_liang \
    2>&1 | grep --line-buffered -v -i -E "warn|deprecat"
python - "$1" <<'PY'
import json, sys
r = json.load(open("/content/bench/bench_results.json"))[sys.argv[1]]
keep = {k: v for k, v in r["sets"].items() if not k.startswith("test:")}
print("QUICK", json.dumps(dict(info=r["info"], sets=keep)))
PY
