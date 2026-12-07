@echo off
rem Emotion Intelligence Dashboard launcher
cd /d "%~dp0"

if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -c "import streamlit" 2>nul
    if errorlevel 1 goto install
    ".venv\Scripts\python.exe" -m streamlit run dashboard\app.py %*
) else (
    py -3.13 -c "import streamlit" 2>nul
    if errorlevel 1 goto install
    py -3.13 -m streamlit run dashboard\app.py %*
)
exit /b %errorlevel%

:install
echo [ERROR] Install the project dependencies with Python 3.13 first:
echo   py -3.13 -m venv .venv
echo   .venv\Scripts\python.exe -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
pause
exit /b 1
