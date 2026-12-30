@echo off
rem Double-click to start the dashboard. The first run installs the packages (a few minutes, needs internet).
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Setting up for the first time...
  python -m venv .venv || goto :fail
)
if not exist ".venv\ready" (
  ".venv\Scripts\python.exe" -m pip install --disable-pip-version-check -r requirements.txt || goto :fail
  echo ok> ".venv\ready"
)
".venv\Scripts\python.exe" -m streamlit run app.py
goto :eof
:fail
echo.
echo Setup failed. Check that Python 3.11 or 3.12 is installed and that you are online, then try again.
pause
