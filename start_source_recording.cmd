@echo off
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
python scripts\start_windows.py --setup-only
if errorlevel 1 goto failed
".venv-windows\Scripts\python.exe" scripts\source_capture.py gui
if errorlevel 1 goto failed
exit /b 0
:failed
echo Setup or recording failed. Keep this window for the error details.
pause
exit /b 1
