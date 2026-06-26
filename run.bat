@echo off
setlocal enabledelayedexpansion
set "ROOT=%~dp0"
cd /d "%ROOT%"

REM Set encoding env vars
set PYTHONIOENCODING=utf-8
set STREAMLIT_SERVER_HEADLESS=true

REM Check if python is available
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo [ERR] Python not found! Please install Python 3.10+
    pause
    exit /b 1
)

REM Launch the platform
python launcher.py

if %errorlevel% neq 0 (
    echo.
    echo [ERR] Platform failed to start.
    pause
)
