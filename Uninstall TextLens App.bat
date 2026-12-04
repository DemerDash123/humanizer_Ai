@echo off
rem Removes the TextLens Desktop and Start menu shortcuts. Your documents in backend\var are kept.
powershell -NoProfile -Command "Remove-Item -ErrorAction SilentlyContinue ([Environment]::GetFolderPath('Desktop') + '\TextLens.lnk'), ([Environment]::GetFolderPath('StartMenu') + '\Programs\TextLens.lnk'); Write-Host 'TextLens shortcuts removed. To remove TextLens completely, delete this folder.'"
pause
