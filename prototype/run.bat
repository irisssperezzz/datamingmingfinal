@echo off
REM Double-click this file on Windows to start the prototype.
REM First run: creates .venv and installs packages - needs internet once.
REM Later runs: starts right away and works offline.
cd /d "%~dp0"
title Dropout Early Warning - prototype server

if exist ".venv\Scripts\python.exe" goto START

echo Looking for Python 3.11 or newer...
set "PY="
py -3.13 -c "print()" >nul 2>&1 && set "PY=py -3.13"
if not defined PY py -3.12 -c "print()" >nul 2>&1 && set "PY=py -3.12"
if not defined PY py -3.11 -c "print()" >nul 2>&1 && set "PY=py -3.11"
if not defined PY python -c "import sys; sys.exit(0 if sys.version_info >= (3,11) else 1)" >nul 2>&1 && set "PY=python"
if not defined PY goto NOPYTHON

echo Using: %PY%
echo Creating virtual environment...
%PY% -m venv .venv
if errorlevel 1 goto VENVFAIL

echo Installing packages, please wait - this takes a few minutes...
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto PIPFAIL

:START
echo.
echo Starting server. Your browser will open at http://127.0.0.1:5000
echo If the page is blank, wait 2 seconds and press F5.
echo Close this window to stop the server.
echo.
start "" cmd /c "timeout /t 3 >nul & start http://127.0.0.1:5000"
".venv\Scripts\python.exe" app.py
echo.
echo The server stopped. If you see an error above, take a screenshot of it.
pause
exit /b 0

:NOPYTHON
echo.
echo ERROR: Python 3.11 or newer was not found.
echo Install it from https://www.python.org/downloads/
echo During install, tick "Add python.exe to PATH". Then run this file again.
pause
exit /b 1

:VENVFAIL
echo.
echo ERROR: could not create the virtual environment.
pause
exit /b 1

:PIPFAIL
echo.
echo ERROR: package install failed. Check your internet connection.
echo Delete the .venv folder, then run this file again.
pause
exit /b 1
