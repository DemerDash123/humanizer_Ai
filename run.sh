#!/usr/bin/env bash
# Build the frontend (if needed) and start TextLens on http://127.0.0.1:8000
set -euo pipefail
cd "$(dirname "$0")"
[ -d .venv ] || { python3 -m venv .venv && .venv/bin/pip install -r backend/requirements.txt; }
[ -d frontend/node_modules ] || (cd frontend && npm ci)
[ -f frontend/dist/index.html ] || (cd frontend && npm run build)
cd backend && exec ../.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port "${PORT:-8000}"
