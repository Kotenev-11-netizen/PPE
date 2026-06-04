@echo off
REM Launcher for PPE Detection System
cd /d "%~dp0"
.venv\Scripts\python.exe main.py %*
pause
