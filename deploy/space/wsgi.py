"""Cloud entry point (gunicorn wsgi:app): the same Flask app as run_app.py, with every AI model loaded at import."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
for p in (ROOT / "final", ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from final.app import app  # noqa: E402

application = app
