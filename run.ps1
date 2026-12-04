# Windows: build the frontend (if needed) and start TextLens on http://127.0.0.1:8000
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
if (-not (Test-Path .venv)) { python -m venv .venv; .\.venv\Scripts\pip install -r backend\requirements.txt }
if (-not (Test-Path frontend\node_modules)) { Push-Location frontend; npm ci; Pop-Location }
if (-not (Test-Path frontend\dist\index.html)) { Push-Location frontend; npm run build; Pop-Location }
Set-Location backend
..\.venv\Scripts\uvicorn app.main:app --host 127.0.0.1 --port 8000
