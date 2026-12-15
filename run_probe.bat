@echo off
chcp 65001 >nul
cd /d "%~dp0..\.."
echo === 采集前自检 ===
.venv\Scripts\python.exe -m tools.acq.acq --config tools\acq\config.json --probe
pause
