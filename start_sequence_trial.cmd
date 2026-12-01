@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv-windows\Scripts\python.exe" (
  echo Please run start_windows.cmd once to prepare the recorder.
  pause
  exit /b 1
)
set PYTHONUTF8=1
".venv-windows\Scripts\python.exe" scripts\record_sequence_trial.py %*
if errorlevel 1 pause
