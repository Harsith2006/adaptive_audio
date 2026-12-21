@echo off
setlocal
title Create Start Menu ^& Desktop Shortcuts - Adaptive Audio Engine
cd /d "%~dp0"

set "STARTMENU_LINK=%APPDATA%\Microsoft\Windows\Start Menu\Programs\Adaptive Audio Engine.lnk"
set "DESKTOP_LINK=%USERPROFILE%\Desktop\Adaptive Audio Engine.lnk"
set "TARGET=%~dp0start_windows.bat"
set "WORKDIR=%~dp0"

powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "$ws = New-Object -ComObject WScript.Shell; foreach ($lnk in @($env:STARTMENU_LINK, $env:DESKTOP_LINK)) { $s = $ws.CreateShortcut($lnk); $s.TargetPath = $env:TARGET; $s.WorkingDirectory = $env:WORKDIR; $s.Description = 'Adaptive Audio Engine (48 kHz DSP & AI)'; $s.Save() }"

if errorlevel 1 (
    echo.
    echo [ERROR] Could not create shortcuts. Try right-clicking and choosing Run as administrator.
    echo.
    pause
    exit /b 1
)

echo.
echo [OK] Shortcuts created!
echo   - Start Menu: Press Windows key and search "Adaptive Audio Engine"
echo   - Desktop:    Adaptive Audio Engine shortcut added
echo.
pause
