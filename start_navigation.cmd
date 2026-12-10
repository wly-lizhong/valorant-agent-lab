@echo off
setlocal
cd /d "%~dp0"
set "PYTHONPATH=%~dp0src"
where py >nul 2>nul
if errorlevel 1 (
  python "%~dp0scripts\start_navigation.py" --root "%~dp0."
) else (
  py -3 "%~dp0scripts\start_navigation.py" --root "%~dp0."
)
if errorlevel 1 pause
endlocal
