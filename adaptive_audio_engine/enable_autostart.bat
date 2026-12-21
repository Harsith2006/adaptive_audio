@echo off
setlocal
title Enable Auto-Start - Adaptive Audio Engine
cd /d "%~dp0"

set "STARTUP_DIR=%APPDATA%\Microsoft\Windows\Start Menu\Programs\Startup"
set "SHORTCUT=%STARTUP_DIR%\AdaptiveAudioEngine.lnk"
set "TARGET=%~dp0start_windows.bat"
set "WORKDIR=%~dp0"

powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "$ws = New-Object -ComObject WScript.Shell; $s = $ws.CreateShortcut($env:SHORTCUT); $s.TargetPath = $env:TARGET; $s.WorkingDirectory = $env:WORKDIR; $s.WindowStyle = 7; $s.Save()"

if errorlevel 1 (
    echo.
    echo [ERROR] Could not create Startup shortcut.
    echo.
    pause
    exit /b 1
)

echo.
echo [OK] Auto-start enabled!
echo Adaptive Audio Engine will now launch automatically when you sign into Windows.
echo To remove auto-start anytime, run disable_autostart.bat.
echo.
pause
