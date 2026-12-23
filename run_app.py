"""
FitSense AI - Application Runner
Runs the FitSense AI web platform on PC/Laptop.
"""
import os
import sys
from pathlib import Path

# Ensure UTF-8 output on Windows terminal
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

PROJECT_ROOT = Path(__file__).resolve().parent
FINAL_DIR = PROJECT_ROOT / "final"
if str(FINAL_DIR) not in sys.path:
    sys.path.insert(0, str(FINAL_DIR))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    host = "127.0.0.1"

    print("\n" + "=" * 72)
    print("✨ FITSENSE AI - SMART FASHION & FITTING STUDIO")
    print("=" * 72)
    print(f"💻 Application URL  : http://localhost:{port}")
    print(f"🔍 Health API Check : http://localhost:{port}/health")
    print("=" * 72 + "\n")

    from final.app import app
    app.run(host=host, port=port, debug=False)
