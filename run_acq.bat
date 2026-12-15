@echo off
chcp 65001 >nul
cd /d "%~dp0..\.."
echo === 无人船数据采集 ===
if not exist .venv\Scripts\python.exe (
  echo [错误] 没找到 .venv，先执行：
  echo   python -m venv .venv
  echo   .venv\Scripts\pip install -r tools\acq\requirements_acq.txt
  pause
  exit /b 1
)
.venv\Scripts\python.exe -m tools.acq.acq --config tools\acq\config.json --gui
pause
