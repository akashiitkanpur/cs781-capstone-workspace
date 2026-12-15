@echo off
rem Double-click to start the Indian Legal Assistant. Close this window to stop it.
title Indian Legal Assistant
cd /d "%~dp0"
if not defined PORT set PORT=7861
if not defined OPEN_BROWSER set OPEN_BROWSER=1
set URL=http://127.0.0.1:%PORT%

rem Already running? Then just open the page.
curl -s -o nul %URL% && (
    echo The legal assistant is already running at %URL%
    if "%OPEN_BROWSER%"=="1" start "" %URL%
    ping -n 4 127.0.0.1 >nul
    exit /b 0
)

where python >nul 2>&1 || (
    echo Python was not found. Install Python 3 and the packages in requirements.txt first.
    pause
    exit /b 1
)

echo Starting the legal assistant...
echo Loading the six models takes about a minute; your browser opens by itself when it is ready.
echo Keep this window open while you use it. Close it, or press Ctrl+C, to stop the app.
echo.
python app.py
if errorlevel 1 (
    echo.
    echo The app stopped with an error, shown above.
    pause
)
