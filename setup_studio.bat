@echo off
cd /d "%~dp0"
echo Starting BSSTrainer Studio automatic setup...
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0bootstrap.ps1"
if errorlevel 1 (
    echo.
    echo Setup ended with an error. Check setup_log.txt in this folder.
    pause
)
