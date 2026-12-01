@echo off
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
python scripts\start_windows.py --setup-only
if errorlevel 1 (
  echo Recorder preparation failed. Keep this window and check the error above.
  pause
  exit /b 1
)
".venv-windows\Scripts\python.exe" scripts\record_training_batch.py %*
if errorlevel 1 pause
