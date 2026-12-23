@echo off
setlocal EnableDelayedExpansion
title FitSense AI - first-time setup
cd /d "%~dp0"
echo.
echo  ===============================================
echo    FITSENSE AI  -  first-time setup (once per laptop)
echo  ===============================================
echo   Needs: internet, about 3 GB free space, 10-20 minutes.
echo.

rem --- find Python 3.10 or 3.11 (MediaPipe does not support 3.13) --------------
set "PY="
for %%v in (3.10 3.11 3.12) do (
  if not defined PY (
    py -%%v -c "" >nul 2>&1 && set "PY=py -%%v"
  )
)
if not defined PY (
  python -c "import sys; sys.exit(0 if (3,10)<=sys.version_info[:2]<=(3,12) else 1)" >nul 2>&1 && set "PY=python"
)
if not defined PY (
  echo  [x] Python 3.10 or 3.11 was not found.
  echo      Install Python 3.10 from https://www.python.org/downloads/release/python-31011/
  echo      ^(Windows installer 64-bit^) and TICK "Add python.exe to PATH" on the first screen.
  echo      Then run this file again.
  pause
  exit /b 1
)
for /f "delims=" %%i in ('%PY% --version') do echo  [1/4] Using %%i
echo.

rem --- a private Python environment inside this folder (.venv) -----------------
if not exist ".venv\Scripts\python.exe" (
  echo  [2/4] Creating the environment .venv ...
  %PY% -m venv .venv
  if errorlevel 1 (
    echo  [x] Could not create .venv. Move the project to a normal folder ^(e.g. Desktop^) and try again.
    pause
    exit /b 1
  )
) else (
  echo  [2/4] Environment .venv already exists.
)
set "VPY=.venv\Scripts\python.exe"
"%VPY%" -m pip install --upgrade pip --quiet

echo.
echo  [3/4] Installing PyTorch ^(CPU, about 200 MB^) ...
"%VPY%" -m pip install "torch<=2.14.0" "torchvision<=0.29.0" --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 goto fail

echo.
echo  [4/4] Installing the other AI packages ...
"%VPY%" -m pip install -r requirements-laptop.txt
if errorlevel 1 goto fail

echo.
echo  Checking that everything loads ...
"%VPY%" -c "import numpy, cv2, mediapipe, sklearn, xgboost, ultralytics, torch, flask, gradio_client; print('  all packages OK')"
if errorlevel 1 goto fail

echo.
echo  ===============================================
echo    Setup finished. Now double-click START_FITSENSE.bat
echo  ===============================================
pause
exit /b 0

:fail
echo.
echo  [x] Installation failed. Check your internet and run SETUP_FIRST_TIME.bat again
echo      ^(it continues where it stopped^). Send a screenshot of this window if it fails again.
pause
exit /b 1
