# Windows: set up (first run only), start TextLens on http://127.0.0.1:8000 and open it in the browser.
# Double-click TextLens.bat instead of this file. Close the window to stop TextLens.
param([switch]$NoBrowser)
$ErrorActionPreference = "Continue"
Set-Location $PSScriptRoot
$Url = "http://127.0.0.1:8000"
$Host.UI.RawUI.WindowTitle = "TextLens server - close this window to stop"

function Fail($msg) {
    Write-Host ""; Write-Host "ERROR: $msg" -ForegroundColor Red
    Read-Host "Press Enter to close"; exit 1
}
function Test-Up {
    try { Invoke-WebRequest "$Url/api/health" -UseBasicParsing -TimeoutSec 2 | Out-Null; return $true } catch { return $false }
}

# Already running? Just open the browser.
if (Test-Up) {
    Write-Host "TextLens is already running. Opening $Url"
    if (-not $NoBrowser) { Start-Process $Url }
    Start-Sleep 2; exit 0
}

# First run: create the Python environment (marker file means it finished).
if (-not (Test-Path .venv\.installed)) {
    Write-Host "First run: installing TextLens (this takes a few minutes, only once)..." -ForegroundColor Cyan
    $py = $null; $pyArgs = @()
    $cands = @( @{ exe = "py"; args = @("-3") }, @{ exe = "python"; args = @() } )
    foreach ($c in $cands) {
        if (-not (Get-Command $c.exe -ErrorAction SilentlyContinue)) { continue }
        $v = & $c.exe @($c.args) -c "import sys; print('%d.%d' % sys.version_info[:2])"
        if ($LASTEXITCODE -eq 0 -and $v -and ([version]"$v".Trim() -ge [version]"3.11")) { $py = $c.exe; $pyArgs = $c.args; break }
    }
    if (-not $py) { Fail "Python 3.11 or newer was not found. Install it from https://www.python.org/downloads/ (tick 'Add python.exe to PATH'), then try again." }
    if (-not (Test-Path .venv\Scripts\python.exe)) { & $py @pyArgs -m venv .venv; if ($LASTEXITCODE) { Fail "Could not create the Python environment." } }
    .\.venv\Scripts\python.exe -m pip install --upgrade pip
    .\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
    if ($LASTEXITCODE) { Fail "Installing Python packages failed (see messages above). Check your internet connection and run again." }
    New-Item .venv\.installed -ItemType File -Force | Out-Null
}
if (-not (Test-Path .env) -and (Test-Path .env.example)) { Copy-Item .env.example .env }

# The built web interface ships in frontend\dist. Rebuild only if it is missing (needs Node.js).
if (-not (Test-Path frontend\dist\index.html)) {
    if (-not (Get-Command npm -ErrorAction SilentlyContinue)) { Fail "frontend\dist is missing and Node.js is not installed. Run 'git pull' to get the built interface, or install Node.js." }
    Push-Location frontend; npm ci; npm run build; Pop-Location
}

# Open the browser as soon as the server answers (in a small hidden helper).
if (-not $NoBrowser) {
    $waiter = "for(`$i=0;`$i -lt 180;`$i++){try{Invoke-WebRequest '$Url/api/health' -UseBasicParsing -TimeoutSec 2|Out-Null;Start-Process '$Url';break}catch{Start-Sleep 1}}"
    $enc = [Convert]::ToBase64String([Text.Encoding]::Unicode.GetBytes($waiter))
    Start-Process powershell -WindowStyle Hidden -ArgumentList "-NoProfile -ExecutionPolicy Bypass -EncodedCommand $enc"
}

Write-Host ""
Write-Host "Starting TextLens at $Url  (the browser opens when it is ready)" -ForegroundColor Green
Write-Host "Keep this window open while you use TextLens. Close it to stop." -ForegroundColor Yellow
Write-Host ""
Set-Location backend
..\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
if ($LASTEXITCODE) { Fail "TextLens stopped with an error (see messages above). If port 8000 is used by another program, close it and try again." }
