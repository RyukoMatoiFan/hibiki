@echo off
cd /d "%~dp0"

echo ====================================
echo Hibiki Launcher
echo ====================================
echo.

REM Check if venv exists
if not exist ".venv\" (
    echo [*] Creating virtual environment...
    python -m venv .venv
    if errorlevel 1 (
        echo [ERROR] Failed to create venv. Make sure Python 3.10+ is installed.
        pause
        exit /b 1
    )
    echo [OK] Virtual environment created.
    echo.
)

REM Activate venv
echo [*] Activating virtual environment...
call .venv\Scripts\activate.bat

REM Upgrade pip
echo [*] Upgrading pip...
python -m pip install --upgrade pip --quiet

REM Install/update dependencies
echo [*] Installing dependencies...
pip install -e .
if errorlevel 1 (
    echo [ERROR] Failed to install dependencies.
    pause
    exit /b 1
)
echo [OK] Dependencies installed.
echo.

REM Run TUI
echo [*] Starting Hibiki TUI...
echo ====================================
echo.
python -m hibiki.tui

echo.
pause
