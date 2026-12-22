@echo off
setlocal
title Adaptive Audio Engine - Local Pre-Setup Check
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
    pause
    exit /b 1
)

echo Checking numpy (only package needed for local check)...
%PY% -c "import numpy" >nul 2>&1 || %PY% -m pip install --quiet numpy

if "%~1"=="" (
    %PY% local_check.py --play
) else (
    %PY% local_check.py "%~1" --play
)

echo.
pause
