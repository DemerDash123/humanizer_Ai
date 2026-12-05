#!/usr/bin/env bash
# Fifth recipe: as colab_ft3.sh, plus human essays weighted 3x in the loss. Validation showed the fine-tunes flag
# human essays far more than other human writing (essay-domain false positives ~7-8% where the average is 1%).
SKIP_LOGO=1 ARXIV=8000 MW=2.0 SELECT=final HDW=essay=3 NAME=fakespot_ft5 bash "$(dirname "$0")/colab_ft.sh"
