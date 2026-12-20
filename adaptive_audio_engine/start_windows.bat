@echo off
title Adaptive Audio Engine - Launcher
cd /d "%~dp0"

echo ================================================================
echo   Adaptive Audio Engine (48 kHz Real-Time DSP ^& AI)
echo ================================================================

where python >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python is not installed or not in PATH.
    echo Download Python 3.10+ from https://www.python.org/downloads/
    echo Make sure to check "Add Python to PATH" during install.
    pause
    exit /b 1
)

if not exist ".venv\Scripts\activate.bat" (
    echo [1/3] Creating virtual environment...
    python -m venv .venv
)

call ".venv\Scripts\activate.bat"

if not exist ".venv\.deps_installed" (
    echo [2/3] Installing required packages (first run only)...
    python -m pip install --upgrade pip
    pip install -r requirements.txt
    if errorlevel 1 (
        echo [ERROR] Dependency installation failed.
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
pause
