@echo off
setlocal EnableDelayedExpansion
title FitSense AI - starting
cd /d "%~dp0"
set "PORT=5000"
set "URL=http://localhost:%PORT%/"

echo.
echo  ===============================================
echo    FITSENSE AI  -  Smart Fashion ^& Fitting Studio
echo  ===============================================
echo.

rem --- the browser: Chrome (where you are signed in to Kaggle), else the default one --
set "BROWSER="
for %%c in ("%ProgramFiles%\Google\Chrome\Application\chrome.exe" "%ProgramFiles(x86)%\Google\Chrome\Application\chrome.exe" "%LocalAppData%\Google\Chrome\Application\chrome.exe") do (
  if not defined BROWSER if exist "%%~c" set "BROWSER=%%~c"
)

rem --- read the try-on settings from .env -------------------------------------
set "NB="
set "TOKEN="
set "WURL="
if exist ".env" (
  for /f "usebackq eol=# tokens=1,* delims==" %%a in (".env") do (
    if /i "%%a"=="TRYON_NOTEBOOK_URL" set "NB=%%b"
    if /i "%%a"=="TRYON_WORKER_TOKEN" set "TOKEN=%%b"
    if /i "%%a"=="TRYON_WORKER_URL" set "WURL=%%b"
  )
)
rem --- 1. virtual try-on: own GPU notebook (Kaggle / Colab) if set in .env, else the free online engine ---
if not defined WURL if not defined NB (
  echo  [1/3] Virtual try-on uses the free online AI engine ^(needs internet, about 30 s per picture^).
  goto app
)
if not defined TOKEN (
  echo  [!] Virtual try-on: TRYON_WORKER_TOKEN is empty in .env
  echo      Open .env in Notepad and paste the same value as your FITSENSE_TOKEN secret.
  echo.
)
if defined NB (
  echo  [1/3] Opening your try-on notebook: press "Run all" there ^(Accelerator: GPU T4^).
  if defined BROWSER (start "" "!BROWSER!" "!NB!") else (start "" "!NB!")
) else (
  echo  [1/3] Start your try-on notebook on Kaggle / Colab and press "Run all".
  echo        ^(Tip: put its address in .env as TRYON_NOTEBOOK_URL and this opens it for you.^)
)

:app
rem --- 2. the app: an old copy still running is stopped first, so the newest code always loads ---
curl -s -o nul -m 2 http://127.0.0.1:%PORT%/health
if not errorlevel 1 (
  echo  [2/3] Restarting FitSense AI ^(stopping the copy that was already running^)...
  powershell -NoProfile -Command "Get-NetTCPConnection -LocalPort %PORT% -State Listen -ErrorAction SilentlyContinue | ForEach-Object { Stop-Process -Id $_.OwningProcess -Force }"
  timeout /t 2 /nobreak >nul
)

rem Python: .venv (if present), else Python 3.10 (standard paths or py -3.10), else any python
set "PY_CMD=python"
py -3.10 -c "import sys" >nul 2>&1 && set "PY_CMD=py -3.10"
if exist "%ProgramFiles%\Python310\python.exe" set "PY_CMD="%ProgramFiles%\Python310\python.exe""
if exist "%LocalAppData%\Programs\Python\Python310\python.exe" set "PY_CMD="%LocalAppData%\Programs\Python\Python310\python.exe""
if exist "%~dp0.venv\Scripts\python.exe" set "PY_CMD="%~dp0.venv\Scripts\python.exe""

echo  [2/3] Using Python: %PY_CMD%
call %PY_CMD% --version
echo  [2/3] Starting the app ^(loading the AI models: about 30-60 seconds^)...
start "FitSense AI server - close this window to stop the app" cmd /k "%PY_CMD% run_app.py"

set /a tries=0
:wait
timeout /t 2 /nobreak >nul
curl -s -o nul -m 2 http://127.0.0.1:%PORT%/health
if not errorlevel 1 goto open
set /a tries+=1
if !tries! lss 120 goto wait
echo.
echo  [x] The app did not start in 4 minutes. Look at the "FitSense AI server" window for the error.
echo      First time on this laptop? Run SETUP_FIRST_TIME.bat first.
pause
exit /b 1

:open
echo  [3/3] Opening %URL%
if defined BROWSER (start "" "!BROWSER!" "%URL%") else (start "" "%URL%")
echo.
if defined WURL (echo  Done. The try-on connects by itself once the notebook says READY.) else (echo  Done.)
echo  To stop the app: close the "FitSense AI server" window.
timeout /t 6 >nul
exit /b 0
