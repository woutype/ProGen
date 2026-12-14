@echo off
setlocal
cd /d "%~dp0"

if not exist "data" mkdir "data"

set "PY_BIN="
if exist ".venv\Scripts\pythonw.exe" set "PY_BIN=.venv\Scripts\pythonw.exe"
if not defined PY_BIN if exist "venv\Scripts\pythonw.exe" set "PY_BIN=venv\Scripts\pythonw.exe"
if not defined PY_BIN (
    where pythonw >nul 2>&1 && set "PY_BIN=pythonw"
)
if not defined PY_BIN (
    where python >nul 2>&1 && set "PY_BIN=python"
)

if not defined PY_BIN (
    echo [ProGen] Python 3 not found. Install Python 3 and try again.
    pause
    exit /b 1
)

start "" "%PY_BIN%" "%~dp0main.py"
exit /b 0
