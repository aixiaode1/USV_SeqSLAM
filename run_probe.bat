@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo === 采集前自检 ===
.venv\Scripts\python.exe -m r07_dataset.acquisition.acq --config r07_dataset\acquisition\config.json --probe
pause
