@echo off
title Disable Auto-Start - Adaptive Audio Engine
set "SHORTCUT=%APPDATA%\Microsoft\Windows\Start Menu\Programs\Startup\AdaptiveAudioEngine.lnk"

if exist "%SHORTCUT%" (
    del "%SHORTCUT%"
    echo [OK] Auto-start removed. Windows will no longer launch Adaptive Audio Engine automatically.
) else (
    echo [INFO] Auto-start shortcut was not found.
)
echo.
pause
