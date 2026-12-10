@echo off
set PYTHONDONTWRITEBYTECODE=1
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Project environment is missing. See README.md.
  pause
  exit /b 1
)
echo Open http://127.0.0.1:5050 in your browser.
echo Keep this window open. Press Ctrl+C to stop.
".venv\Scripts\python.exe" app.py
pause
