@echo off
rem Double-click once: installs TextLens as a desktop app (Desktop + Start menu icon, no console, no browser).
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\windows\install-app.ps1"
pause
