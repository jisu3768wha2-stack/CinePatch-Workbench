@echo off
chcp 65001 >nul
set "PATCHHUB_DIR=%~dp0"
if "%PATCHHUB_DIR:~-1%"=="\" set "PATCHHUB_DIR=%PATCHHUB_DIR:~0,-1%"
set "PY_BIN=%PATCHHUB_PYTHON%"
if "%PY_BIN%"=="" if exist "%PATCHHUB_DIR%\engine\runtime\python.exe" set "PY_BIN=%PATCHHUB_DIR%\engine\runtime\python.exe"
if "%PY_BIN%"=="" if exist "%PATCHHUB_DIR%\.venv\Scripts\python.exe" set "PY_BIN=%PATCHHUB_DIR%\.venv\Scripts\python.exe"
if "%PY_BIN%"=="" set "PY_BIN=python"
if "%~1"=="" (
    echo [CinePatchWorkbench v1.0.0] Launching Desktop Workbench ^(zero-bloat app window^)...
    "%PY_BIN%" -B -X utf8 "%PATCHHUB_DIR%\scripts\run_cli.py" app --port 19880
    exit /b %errorlevel%
)
"%PY_BIN%" -B -X utf8 "%PATCHHUB_DIR%\scripts\run_cli.py" %*
exit /b %errorlevel%
