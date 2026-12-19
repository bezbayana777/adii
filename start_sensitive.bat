@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" -B "src\predict.py" --choose-file --open-viewer
if errorlevel 1 (
  pause
  exit /b 1
)
pause
