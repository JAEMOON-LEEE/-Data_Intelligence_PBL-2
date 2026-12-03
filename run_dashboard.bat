@echo off
rem Emotion Intelligence Dashboard launcher
cd /d "%~dp0"

set "PY=%LOCALAPPDATA%\Programs\Python\Python314\python.exe"
if not exist "%PY%" set "PY=python"

"%PY%" -c "import streamlit" 2>nul
if errorlevel 1 (
    echo [ERROR] streamlit is not installed for %PY%
    echo Run: "%PY%" -m pip install -r sentiment\requirements.txt
    pause
    exit /b 1
)

echo Starting dashboard... (close this window or press Ctrl+C to stop)
"%PY%" -m streamlit run dashboard\app.py
pause
