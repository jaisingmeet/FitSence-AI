# Windows Setup Guide (Python 3.10)

## 1. Prerequisites
- **Windows 10 or 11 (64-bit)**
- **Python 3.10.11 (64-bit)** — tick *"Add python.exe to PATH"*. *(Do NOT use Python 3.13/3.14; MediaPipe 0.10.21 requires Python ≤ 3.12.)*
- **Microsoft Visual C++ 2015–2022 Redistributable (x64):**
  ```powershell
  winget install --id Microsoft.VCRedist.2015+.x64 -e
  ```
  Restart your PC after installing. Without an up-to-date VC++ runtime (`msvcp140.dll`), both `torch` (`c10.dll`) and `mediapipe` fail with `WinError 1114`.
- **Disk space:** ~4 GB (project + virtual environment + packages + model weights).

## 2. First-Time Install
Option A (recommended): double-click **`SETUP_FIRST_TIME.bat`**.

Option B (manual PowerShell):
```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install "torch<=2.14.0" "torchvision<=0.29.0" --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements-laptop.txt
```
> **Important:** Always install PyTorch CPU first, then `requirements-laptop.txt`, so `numpy==1.26.4` and `Pillow==10.3.0` stay pinned (MediaPipe requires `numpy 1.26.x`).

## 3. Download Model Weights
```powershell
py -3.10 scripts\download_models.py
```
If you downloaded the release folder manually, pass `--local-dir <path>`. Exact folder names (including double space in `YOLO  DeepFashion2 pretrained model` and `rendomforest bodym`) are handled automatically. `yolov8n-seg.pt` auto-downloads from Ultralytics on first scan.

## 4. Launch
Double-click **`START_FITSENSE.bat`**. It automatically prefers `.venv\Scripts\python.exe`, then Python 3.10 (`%LocalAppData%\Programs\Python\Python310\python.exe` / `%ProgramFiles%\Python310\python.exe` / `py -3.10`), and only falls back to `python` if 3.10 is missing.

- First startup takes **~30–60 seconds** to load and warm up models.
- Browser opens `http://localhost:5000/`.
- Health endpoint: `http://localhost:5000/health`.
