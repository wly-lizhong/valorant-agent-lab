@echo off
setlocal
cd /d "%~dp0"
set "PYTHONPATH=%~dp0src"
where py >nul 2>nul
if errorlevel 1 (
  python "%~dp0scripts\start_navigation.py" --root "%~dp0." --graph configs/navigation_graph_lotus_ab_verified_v4.json
) else (
  py -3 "%~dp0scripts\start_navigation.py" --root "%~dp0." --graph configs/navigation_graph_lotus_ab_verified_v4.json
)
if errorlevel 1 pause
endlocal
