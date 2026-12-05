#!/usr/bin/env bash
# Fourth recipe: as colab_ft3.sh but the 2026-chatbot spans are not up-weighted at all (weight 1).
SKIP_LOGO=1 ARXIV=8000 MW=1.0 SELECT=final NAME=fakespot_ft4 bash "$(dirname "$0")/colab_ft.sh"
