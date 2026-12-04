# Installs the TextLens desktop app for this Windows user:
#  - sets up Python packages (first time only)
#  - adds pywebview for the app window
#  - creates "TextLens" shortcuts on the Desktop and in the Start menu that open the app window
$ErrorActionPreference = "Continue"
$root = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Set-Location $root
function Fail($m) { Write-Host "ERROR: $m" -ForegroundColor Red; exit 1 }

if (-not (Test-Path .venv\.installed)) {
    Write-Host "Setting up Python packages (first time only, a few minutes)..." -ForegroundColor Cyan
    $py = $null; $pyArgs = @()
    foreach ($c in @(@{ exe = "py"; args = @("-3") }, @{ exe = "python"; args = @() })) {
        if (-not (Get-Command $c.exe -ErrorAction SilentlyContinue)) { continue }
        $v = & $c.exe @($c.args) -c "import sys; print('%d.%d' % sys.version_info[:2])"
        if ($LASTEXITCODE -eq 0 -and $v -and ([version]"$v".Trim() -ge [version]"3.11")) { $py = $c.exe; $pyArgs = $c.args; break }
    }
    if (-not $py) { Fail "Python 3.11 or newer was not found. Install it from https://www.python.org/downloads/ and run this again." }
    if (-not (Test-Path .venv\Scripts\python.exe)) { & $py @pyArgs -m venv .venv }
    .\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
    if ($LASTEXITCODE) { Fail "Installing Python packages failed." }
    New-Item .venv\.installed -ItemType File -Force | Out-Null
}
if (-not (Test-Path .env) -and (Test-Path .env.example)) { Copy-Item .env.example .env }

Write-Host "Adding the app window component..." -ForegroundColor Cyan
.\.venv\Scripts\python.exe -m pip install -r desktop\requirements-desktop.txt
if ($LASTEXITCODE) { Fail "Installing pywebview failed." }

$pyw = Join-Path $root ".venv\Scripts\pythonw.exe"
$app = Join-Path $root "desktop\textlens_app.py"
$icon = Join-Path $root "scripts\windows\textlens.ico"
$shell = New-Object -ComObject WScript.Shell
foreach ($dir in @([Environment]::GetFolderPath("Desktop"), (Join-Path ([Environment]::GetFolderPath("StartMenu")) "Programs"))) {
    $lnk = $shell.CreateShortcut((Join-Path $dir "TextLens.lnk"))
    $lnk.TargetPath = $pyw
    $lnk.Arguments = "`"$app`""
    $lnk.WorkingDirectory = $root
    $lnk.IconLocation = "$icon,0"
    $lnk.Description = "TextLens - AI writing detector and humanizer"
    $lnk.Save()
    Write-Host "Created: $(Join-Path $dir 'TextLens.lnk')"
}
Write-Host ""
Write-Host "Done. Double-click TextLens on your Desktop to open the app." -ForegroundColor Green
