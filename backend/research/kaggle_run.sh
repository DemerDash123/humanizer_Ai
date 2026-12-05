#!/usr/bin/env bash
# Kaggle (GPU T4, Internet on, phone-verified account): the whole TextLens 2.0 model build in one background run
# ("Save Version" -> "Save & Run All"; about 2.5 hours). The notebook needs only this cell:
#   !mkdir -p /content && git clone -q -b model-upgrade https://github.com/DemerDash123/humanizer_Ai /content/tl
#   !bash /content/tl/backend/research/kaggle_run.sh
# Everything to download ends up in /kaggle/working (the version's Output tab).
set -uo pipefail
W=/kaggle/working
mkdir -p /content "$W"
step() { echo "== $(date -u +%H:%M) $*"; }
fail() { echo "FAILED: $*"; cp /content/*.log "$W"/ 2>/dev/null; exit 1; }
cd /content/tl
nvidia-smi --query-gpu=name,memory.total --format=csv; python3 --version
step setup;       bash backend/research/colab_setup.sh > /content/setup.log 2>&1 || fail "setup (see setup.log)"
step "2026 sets"; (cd backend && python3 research/modern_sets.py) > /content/modern.log 2>&1 || fail "modern_sets"
step fine-tune;   bash backend/research/colab_ft3.sh > /content/ft3.log 2>&1
grep -q FT_ALL_DONE /content/ft3.log || fail "fine-tune (see ft3.log)"
grep -E '^(eval|best)' /content/ft3.log | cut -c1-300
step benchmark;   bash backend/research/colab_after.sh ft3 > /content/after_ft3.log 2>&1
grep -q AFTER_FT3_DONE /content/after_ft3.log || fail "benchmark (see after_ft3.log)"
grep -A 3 '^model |' /content/after_ft3.log; grep -E '^ft3_all:' /content/after_ft3.log
step "phase 2";   bash backend/research/colab_phase2.sh ft3_all > /content/phase2.log 2>&1
grep -q PHASE2_DONE /content/phase2.log || fail "phase 2 (see phase2.log)"
grep -v -i -E 'warn|Loading weights' /content/phase2.log | grep -E 'chosen|thresholds|flagged|caught|parity|cpu_timing|INSTALLER' | cut -c1-600
cp -r /content/out/* "$W"/; cp /content/*.log "$W"/; cp /content/bench/*.json "$W"/ 2>/dev/null
ls -la "$W"
step done; echo KAGGLE_RUN_DONE
