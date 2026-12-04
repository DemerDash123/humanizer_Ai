#!/usr/bin/env bash
# Third recipe: as colab_ft2.sh, but 2026-chatbot spans weigh 2x instead of 3x and the last checkpoint is kept
# (ft2's early checkpoint flagged many human college essays). Validation now reports human false positives per domain.
SKIP_LOGO=1 ARXIV=8000 MW=2.0 SELECT=final NAME=fakespot_ft3 bash "$(dirname "$0")/colab_ft.sh"
