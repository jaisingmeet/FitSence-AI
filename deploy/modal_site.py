"""FitSense AI website on Modal (CPU, no card needed: Modal's free monthly credit).

The whole Flask app (final/app.py: website, body scan, size models, products, PWA) runs here with every model; the
virtual try-on uses the free engine in app.py (FASHN VTON v1.5 on FASHN's official Hugging Face Space, free ZeroGPU).

Deploy (from the project folder, after `python -m modal token new`):
    python -m modal deploy deploy/modal_site.py
It prints the public link: https://<modal-username>--fitsense-ai-web.modal.run

Costs: the container stops 10 minutes after the last visitor (no visitors = no cost) and starts again on the next
visit (about 30-60 s). While it runs it uses 2 CPUs + 3 GB RAM, roughly $0.10 an hour, paid from Modal's free credit;
without a card on file Modal simply pauses the app if the credit is used up, it never charges.
"""
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent

IGNORE = [
    ".env", ".env.*", "**/*.log", "**/*.zip", "**/*.ipynb", "**/__pycache__/**",
    "app.py.*", "app_v6_backup.py", "patch_app.py",
    "NOTEBOOKS/**", "runtime/**", "test_images/**", "reports/body_detection_test.png",
    "src/**/*.js", "src/**/node_modules/**",
]

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1", "libglib2.0-0", "libgomp1")
    .pip_install("torch<=2.14.0", "torchvision<=0.29.0", index_url="https://download.pytorch.org/whl/cpu")
    .pip_install_from_requirements(str(ROOT / "deploy" / "space" / "requirements-cloud.txt"))
    .env({
        "FITSENSE_PUBLIC": "1",
        "MPLCONFIGDIR": "/tmp/matplotlib",
        "YOLO_CONFIG_DIR": "/tmp/ultralytics",
        "OMP_NUM_THREADS": "2",
        "PYTHONUNBUFFERED": "1",
    })
    .add_local_file(str(ROOT / "deploy" / "space" / "wsgi.py"), "/app/wsgi.py")
    .add_local_dir(str(ROOT / "final"), "/app/final", ignore=IGNORE)
)

app = modal.App("fitsense-ai", image=image)


@app.function(
    cpu=2,
    memory=3072,
    scaledown_window=600,  # stays warm 10 minutes after the last request
    max_containers=1,      # one container: the try-on jobs and the rate limit live in its memory
    timeout=900,
)
@modal.concurrent(max_inputs=32)
@modal.wsgi_app()
def web():
    import os
    import sys
    os.chdir("/app")
    sys.path.insert(0, "/app")
    from wsgi import app as flask_app  # loads every model once per container
    return flask_app
