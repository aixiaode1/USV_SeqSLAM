@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo === 无人船数据采集 ===
if not exist .venv\Scripts\python.exe (
  echo [错误] 没找到 .venv，先执行：
  echo   python -m venv .venv
  echo   .venv\Scripts\pip install -r r07_dataset\acquisition\requirements_acq.txt
  pause
  exit /b 1
)
.venv\Scripts\python.exe -m r07_dataset.acquisition.acq --config r07_dataset\acquisition\config.json --gui
pause
