@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo === BSSTrainer Studio — Встановлення середовища ===
set "PY=python"
where py >nul 2>nul && set "PY=py -3.12"
%PY% --version >nul 2>nul || set "PY=python"
%PY% -m venv .venv
if errorlevel 1 (
    echo [ПОМИЛКА] Не знайдено Python 3.12. Встанови Python 3.12 з python.org (Add to PATH).
    pause
    exit /b 1
)
set "VPY=.venv\Scripts\python.exe"
"%VPY%" -m pip install --upgrade pip
"%VPY%" -m pip install customtkinter opencv-python pillow numpy pyyaml psutil onnx
where nvidia-smi >nul 2>nul
if %ERRORLEVEL%==0 (
    echo [GPU] Знайдено NVIDIA — ставлю PyTorch CUDA cu126...
    "%VPY%" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
) else (
    echo [CPU] NVIDIA GPU не знайдено — ставлю CPU PyTorch...
    "%VPY%" -m pip install torch torchvision
)
"%VPY%" -m pip install ultralytics
if not exist "weights" mkdir weights
if not exist "weights\yolov8n.pt" (
    "%VPY%" -c "from ultralytics import YOLO; YOLO('weights/yolov8n.pt')"
)
echo.
echo [ГОТОВО!] Запускай програму через start_trainer.vbs
pause
