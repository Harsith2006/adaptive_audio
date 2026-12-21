@echo off
setlocal
title Adaptive Audio Engine - Launcher
cd /d "%~dp0"

echo ================================================================
echo   Adaptive Audio Engine (48 kHz Real-Time DSP ^& AI)
echo ================================================================

set "PY_CMD="
python -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 9) else 1)" >nul 2>&1
if not errorlevel 1 set "PY_CMD=python"

if "%PY_CMD%"=="" (
    py -3 -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 9) else 1)" >nul 2>&1
    if not errorlevel 1 set "PY_CMD=py -3"
)

if "%PY_CMD%"=="" (
    echo [ERROR] Python 3.9+ was not found on this PC.
    echo Download Python 3.11 or 3.12 from https://www.python.org/downloads/
    echo Make sure to check "Add Python to PATH" during install.
    echo.
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo [1/3] Creating virtual environment...
    %PY_CMD% -m venv .venv
    if errorlevel 1 (
        echo [ERROR] Failed to create virtual environment.
        echo.
        pause
        exit /b 1
    )
)

call ".venv\Scripts\activate.bat"

if not exist ".venv\.deps_installed" (
    echo [2/3] Installing required packages (first run only)...
    python -m pip install --upgrade pip
    python -m pip install -r requirements.txt
    if errorlevel 1 (
        echo [ERROR] Dependency installation failed. Check your internet connection and retry.
        echo.
        pause
        exit /b 1
    )
    echo done > ".venv\.deps_installed"
)

echo [3/3] Checking audio devices...
python check_devices.py

echo.
echo Starting Adaptive Audio Engine...
python main.py
if errorlevel 1 (
    echo.
    echo [INFO] Engine exited with an error. Check the message above.
)
pause
