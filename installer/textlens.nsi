; TextLens Windows installer (NSIS). Built by installer/build_installer.sh.
; Per-user install: no administrator rights needed. Everything (Python + packages + model) is inside,
; so nothing is downloaded during or after installation.
Unicode true
!include "MUI2.nsh"
!include "LogicLib.nsh"

!ifndef VERSION
  !define VERSION "2.0.0"
!endif
!ifndef STAGE
  !define STAGE "stage"
!endif
!define APPNAME "TextLens"
!define UNINST_KEY "Software\Microsoft\Windows\CurrentVersion\Uninstall\TextLens"

Name "${APPNAME}"
OutFile "${OUTFILE}"
InstallDir "$LOCALAPPDATA\Programs\TextLens"
InstallDirRegKey HKCU "Software\TextLens" "InstallDir"
RequestExecutionLevel user
SetCompressor /SOLID lzma
SetCompressorDictSize 64
BrandingText "TextLens ${VERSION}"
VIProductVersion "${VERSION}.0"
VIAddVersionKey "ProductName" "TextLens"
VIAddVersionKey "FileDescription" "TextLens setup"
VIAddVersionKey "ProductVersion" "${VERSION}"
VIAddVersionKey "FileVersion" "${VERSION}"
VIAddVersionKey "LegalCopyright" "TextLens"

!define MUI_ICON "${STAGE}\app\scripts\windows\textlens.ico"
!define MUI_UNICON "${STAGE}\app\scripts\windows\textlens.ico"
!define MUI_WELCOMEPAGE_TEXT "This installs TextLens, an AI-writing detector and humanizer that runs entirely on this computer.$\r$\n$\r$\nEverything it needs is included, so nothing else is downloaded. A TextLens icon will be added to your Desktop and Start menu.$\r$\n$\r$\nThe humanizer uses Ollama (ollama.com) if it is installed."
!define MUI_FINISHPAGE_RUN
!define MUI_FINISHPAGE_RUN_FUNCTION LaunchApp
!define MUI_FINISHPAGE_RUN_TEXT "Open TextLens now"

!insertmacro MUI_PAGE_WELCOME
!insertmacro MUI_PAGE_DIRECTORY
!insertmacro MUI_PAGE_INSTFILES
!insertmacro MUI_PAGE_FINISH
!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES
!insertmacro MUI_LANGUAGE "English"

Function LaunchApp
  Exec '"$INSTDIR\python\pythonw.exe" "$INSTDIR\app\desktop\textlens_app.py"'
FunctionEnd

Function .onInit
  ; The app window needs Microsoft Edge WebView2 (built into Windows 11 and up-to-date Windows 10).
  ReadRegStr $0 HKLM "SOFTWARE\WOW6432Node\Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}" "pv"
  ${If} $0 == ""
    ReadRegStr $0 HKCU "Software\Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}" "pv"
  ${EndIf}
  ${If} $0 == ""
  ${OrIf} $0 == "0.0.0.0"
    MessageBox MB_YESNO|MB_ICONEXCLAMATION "TextLens needs Microsoft Edge WebView2 Runtime, which was not found.$\r$\n$\r$\nOpen the download page now? (Install it, then run this setup again.)" IDNO +2
    ExecShell "open" "https://developer.microsoft.com/microsoft-edge/webview2/"
  ${EndIf}
FunctionEnd

Section "TextLens" SecMain
  SetOutPath "$INSTDIR"
  ; TextLens must be closed: its Python DLL is locked while it runs.
  retry:
  ClearErrors
  IfFileExists "$INSTDIR\python\python312.dll" 0 notrunning
  FileOpen $0 "$INSTDIR\python\python312.dll" a
  IfErrors 0 +3
    MessageBox MB_RETRYCANCEL|MB_ICONEXCLAMATION "TextLens is still running.$\r$\nClose the TextLens window, then click Retry." IDRETRY retry
    Abort
  FileClose $0
  notrunning:
  ; Replace program files from an older version (user data lives in %LOCALAPPDATA%\TextLens and is kept).
  RMDir /r "$INSTDIR\python"
  RMDir /r "$INSTDIR\app"
  File /r "${STAGE}\python"
  File /r "${STAGE}\app"

  CreateShortcut "$DESKTOP\TextLens.lnk" "$INSTDIR\python\pythonw.exe" '"$INSTDIR\app\desktop\textlens_app.py"' "$INSTDIR\app\scripts\windows\textlens.ico" 0 SW_SHOWNORMAL "" "TextLens - AI writing detector and humanizer"
  CreateShortcut "$SMPROGRAMS\TextLens.lnk" "$INSTDIR\python\pythonw.exe" '"$INSTDIR\app\desktop\textlens_app.py"' "$INSTDIR\app\scripts\windows\textlens.ico" 0 SW_SHOWNORMAL "" "TextLens - AI writing detector and humanizer"

  WriteUninstaller "$INSTDIR\Uninstall TextLens.exe"
  WriteRegStr HKCU "Software\TextLens" "InstallDir" "$INSTDIR"
  WriteRegStr HKCU "${UNINST_KEY}" "DisplayName" "TextLens"
  WriteRegStr HKCU "${UNINST_KEY}" "DisplayVersion" "${VERSION}"
  WriteRegStr HKCU "${UNINST_KEY}" "Publisher" "TextLens"
  WriteRegStr HKCU "${UNINST_KEY}" "DisplayIcon" "$INSTDIR\app\scripts\windows\textlens.ico"
  WriteRegStr HKCU "${UNINST_KEY}" "InstallLocation" "$INSTDIR"
  WriteRegStr HKCU "${UNINST_KEY}" "UninstallString" '"$INSTDIR\Uninstall TextLens.exe"'
  WriteRegDWORD HKCU "${UNINST_KEY}" "NoModify" 1
  WriteRegDWORD HKCU "${UNINST_KEY}" "NoRepair" 1
SectionEnd

Section "Uninstall"
  Delete "$DESKTOP\TextLens.lnk"
  Delete "$SMPROGRAMS\TextLens.lnk"
  RMDir /r "$INSTDIR\python"
  RMDir /r "$INSTDIR\app"
  Delete "$INSTDIR\Uninstall TextLens.exe"
  RMDir "$INSTDIR"
  DeleteRegKey HKCU "${UNINST_KEY}"
  DeleteRegKey HKCU "Software\TextLens"
  MessageBox MB_YESNO|MB_ICONQUESTION|MB_DEFBUTTON2 "Also delete your TextLens accounts, documents and settings?$\r$\n(Stored in $LOCALAPPDATA\TextLens)" IDNO +2
  RMDir /r "$LOCALAPPDATA\TextLens"
SectionEnd
