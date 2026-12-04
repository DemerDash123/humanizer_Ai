#!/usr/bin/env bash
# Humanizer: generation speed and memory with Ollama forced onto 2 CPU threads (no GPU), one model at a time.
# Run it when nothing else is busy on the VM, or the speeds come out too low.
bash "$(dirname "$0")/colab_ollama_up.sh" || exit 1
cd /content/tl/backend
/content/tlenv/bin/python research/eval_humanizer.py cpu --out /content/hbench --models "${MODELS:-qwen3.5:4b,qwen3.5:2b,qwen2.5:3b,phi4-mini}" 2>&1 | grep -v -i warn
echo HUMANIZER_CPU_DONE
