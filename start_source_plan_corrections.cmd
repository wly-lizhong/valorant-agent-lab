@echo off
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
python scripts\prepare_source_plan_windows.py --corrections
if errorlevel 1 goto failed
exit /b 0
:failed
echo Setup or recording failed. Keep this window for the error details.
pause
exit /b 1
