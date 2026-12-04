#!/usr/bin/env bash
# After a Colab reset (the VM's files are gone): set up again, fine-tune one recipe, benchmark it, int8 export.
#   bash backend/research/colab_redo.sh ft3        (or ft2)     progress: /content/redo.log and /content/<recipe>.log
# Afterwards pick the model and run:  bash backend/research/colab_phase2.sh <recipe>_all
set -uo pipefail
R="${1:-ft3}"
cd /content/tl
bash backend/research/colab_setup.sh || { echo SETUP_FAILED; exit 1; }
echo SETUP_DONE
bash "backend/research/colab_$R.sh" > "/content/$R.log" 2>&1
grep -q FT_ALL_DONE "/content/$R.log" || { echo "FINETUNE_FAILED (see /content/$R.log)"; exit 1; }
echo FINETUNE_DONE
bash "backend/research/colab_after_$R.sh" > "/content/after_$R.log" 2>&1
grep -q "AFTER_.*_DONE" "/content/after_$R.log" || { echo "BENCHMARK_FAILED (see /content/after_$R.log)"; exit 1; }
echo REDO_DONE
