@echo off
setlocal
title Adaptive Audio Engine - Local Preview
cd /d "%~dp0"

set "PY="
where py >nul 2>&1 && (
    py -3 -c "import sys; sys.exit(0 if sys.version_info >= (3,9) else 1)" >nul 2>&1 && set "PY=py -3"
)
if not defined PY (
    where python >nul 2>&1 && (
        python -c "import sys; sys.exit(0 if sys.version_info >= (3,9) else 1)" >nul 2>&1 && set "PY=python"
    )
)
if not defined PY (
    echo [ERROR] Python 3.9+ not found. Install from https://www.python.org/downloads/
    echo Make sure to check "Add Python to PATH" during installation.
    pause
    exit /b 1
)

echo Checking required preview packages (numpy, sounddevice, customtkinter, matplotlib, miniaudio)...
%PY% -c "import numpy, sounddevice, customtkinter, matplotlib, miniaudio" >nul 2>&1
if errorlevel 1 (
    echo Installing missing packages...
    %PY% -m pip install numpy sounddevice customtkinter matplotlib miniaudio
    if errorlevel 1 (
        echo [ERROR] Package install failed. Check your internet connection and retry.
        pause
        exit /b 1
    )
)

echo Starting Adaptive Audio Local Preview window...
if "%~1"=="" (
    %PY% "%~dp0local_preview.py"
) else (
    %PY% "%~dp0local_preview.py" "%~1"
)
if errorlevel 1 (
    echo.
    echo [ERROR] Preview exited with an error. See the message above.
    pause
    exit /b 1
)
exit /b 0
