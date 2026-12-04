#!/usr/bin/env bash
# Make sure Ollama is installed and serving on Colab. Exits non-zero (with a reason) if it can't.
# Ollama's install script needs zstd to unpack its archive; Colab images don't ship it.
if ! command -v ollama >/dev/null; then
  command -v zstd >/dev/null || (apt-get -qq update && apt-get -qq install -y zstd) >/dev/null 2>&1
  (curl -fsSL https://ollama.com/install.sh | sh) > /content/ollama_install.log 2>&1
fi
if ! command -v ollama >/dev/null; then
  echo "OLLAMA INSTALL FAILED:"; tail -n 5 /content/ollama_install.log; exit 1
fi
if ! curl -s localhost:11434/api/tags >/dev/null; then
  (OLLAMA_KEEP_ALIVE=10m nohup ollama serve > /content/ollama.log 2>&1 &)
  for _ in $(seq 1 60); do curl -s localhost:11434/api/tags >/dev/null && break; sleep 1; done
fi
curl -s localhost:11434/api/tags >/dev/null || { echo "OLLAMA SERVER NOT RUNNING:"; tail -n 5 /content/ollama.log; exit 1; }
echo "ollama $(ollama --version 2>/dev/null | tail -n 1) serving"
