#!/usr/bin/env bash
# Humanizer benchmark, generation only (small local models; the judge runs later when the GPU is free).
GEN_ONLY=1 bash "$(dirname "$0")/colab_humanizer.sh"
