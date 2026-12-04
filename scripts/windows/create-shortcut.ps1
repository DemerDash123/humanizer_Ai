# Creates a "TextLens" shortcut (with icon) on the Desktop and in the Start menu.
$root = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$target = Join-Path $root "TextLens.bat"
$icon = Join-Path $PSScriptRoot "textlens.ico"
$shell = New-Object -ComObject WScript.Shell
$places = @([Environment]::GetFolderPath("Desktop"), (Join-Path ([Environment]::GetFolderPath("StartMenu")) "Programs"))
foreach ($dir in $places) {
    $lnk = $shell.CreateShortcut((Join-Path $dir "TextLens.lnk"))
    $lnk.TargetPath = $target
    $lnk.WorkingDirectory = $root
    $lnk.IconLocation = "$icon,0"
    $lnk.Description = "Start TextLens and open it in the browser"
    $lnk.Save()
    Write-Host "Created shortcut: $(Join-Path $dir 'TextLens.lnk')"
}
Write-Host "Done. Double-click the TextLens icon on your Desktop to start."
