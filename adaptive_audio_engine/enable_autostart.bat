@echo off
title Enable Auto-Start - Adaptive Audio Engine
cd /d "%~dp0"

set "STARTUP_DIR=%APPDATA%\Microsoft\Windows\Start Menu\Programs\Startup"
set "SHORTCUT=%STARTUP_DIR%\AdaptiveAudioEngine.lnk"
set "TARGET=%~dp0start_windows.bat"

powershell -NoProfile -Command "$ws = New-Object -ComObject WScript.Shell; $s = $ws.CreateShortcut('%SHORTCUT%'); $s.TargetPath = '%TARGET%'; $s.WorkingDirectory = '%~dp0'; $s.WindowStyle = 7; $s.Save()"

echo.
echo [OK] Auto-start enabled!
echo Adaptive Audio Engine will now launch automatically when you sign into Windows.
echo To remove auto-start anytime, run disable_autostart.bat.
echo.
pause
