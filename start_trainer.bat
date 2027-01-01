@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    call "%~dp0setup_studio.bat"
    exit /b %errorlevel%
)
".venv\Scripts\python.exe" trainer_app.py
if errorlevel 1 (
    echo.
    echo App exited with an error. See traceback above.
    pause
)
