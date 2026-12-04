#!/usr/bin/env bash
# Final fine-tune recipe: all seven 2026 chatbots + 8000 human ML abstracts (topic de-confounding).
SKIP_LOGO=1 ARXIV=8000 NAME=fakespot_ft2 bash "$(dirname "$0")/colab_ft.sh"
