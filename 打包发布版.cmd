@echo off
chcp 65001 >nul
set "PATCHHUB_DIR=%~dp0"
set "PY_BIN=%PATCHHUB_DIR%engine\runtime\python.exe"
if not exist "%PY_BIN%" set "PY_BIN=%PATCHHUB_DIR%.venv\Scripts\python.exe"
if not exist "%PY_BIN%" set "PY_BIN=python"
echo [CinePatchWorkbench v1.0.0] Running compliance audit and building single-file Windows .exe + macOS .app + Update zip...
"%PY_BIN%" -B -X utf8 "%PATCHHUB_DIR%scripts\build_installers.py" %*
if "%~1"=="" pause
exit /b %errorlevel%
