@echo off
setlocal
set "PYTHONUTF8=1"
"%~dp0..\.venv\Scripts\python.exe" -u "%~dp0app.py" --open
if errorlevel 1 pause
