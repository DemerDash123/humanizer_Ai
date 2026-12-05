#!/usr/bin/env bash
# After a Colab reset (the VM's files are gone): set up again, train two fine-tune recipes side by side on the T4
# (ft3: 2026 spans weighted 2x, ft4: 1x; both with the 8,000 human ML abstracts, last checkpoint kept),
# then benchmark both and export them to int8 ONNX. Progress: /content/redo.log, /content/ft3.log, /content/ft4.log.
# Afterwards pick one and run:  bash backend/research/colab_phase2.sh ft3_all   (or ft4_all)
set -uo pipefail
cd /content/tl
bash backend/research/colab_setup.sh || { echo SETUP_FAILED; exit 1; }
echo SETUP_DONE
(cd backend && python research/modern_sets.py) || { echo MODERN_SETS_FAILED; exit 1; }
bash backend/research/colab_ft3.sh > /content/ft3.log 2>&1 &
P3=$!
sleep 240                      # let the first run build its data and settle on the GPU
bash backend/research/colab_ft4.sh > /content/ft4.log 2>&1 &
P4=$!
wait $P3 $P4
for r in ft3 ft4; do grep -q FT_ALL_DONE "/content/$r.log" && echo "${r}_TRAINED" || echo "${r}_FAILED"; done
for r in ft3 ft4; do
  grep -q FT_ALL_DONE "/content/$r.log" && bash backend/research/colab_after.sh "$r" > "/content/after_$r.log" 2>&1
done
echo REDO_DONE
