@echo off
setlocal
chcp 65001 >nul
set "PYTHONUTF8=1"
set "PY=%~dp0.venv\Scripts\python.exe"
if exist "%PY%" goto check
python -c "import sys; sys.exit(sys.version_info < (3,10))" >nul 2>&1
if errorlevel 1 (
    echo Install Python 3.10+ and check PATH and Microsoft Store aliases.
    goto failure
)
python -m venv "%~dp0.venv" || goto failure

:check
"%PY%" -c "from importlib.metadata import version; version('hibiki')" >nul 2>&1
if errorlevel 1 "%PY%" -m pip install -e "%~dp0." || goto failure
"%PY%" -c "import torch; print('Warning - CPU-only PyTorch installed.') if not torch.version.cuda else None" || goto failure
if "%~1"=="" goto interactive
"%PY%" -m hibiki %*
exit /b %errorlevel%

:interactive
set "HIBIKI_NO_PAUSE=1"
"%PY%" -m hibiki.tui
set "result=%errorlevel%"
pause
exit /b %result%

:failure
echo Hibiki setup failed. Check Python and the virtual environment.
if "%~1"=="" pause
exit /b 1
