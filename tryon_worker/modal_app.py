"""FitSense virtual try-on worker on Modal (https://modal.com): an always-available GPU, no Colab / Kaggle, no laptop.

The same worker.py as the notebook (FASHN VTON v1.5, the same HTTP API: /health, POST /tryon, GET /tryon/<job>),
in a container with a T4 GPU that Modal starts when a request comes and stops after SCALEDOWN_S seconds without
requests (you pay only while it runs; the Starter plan includes free monthly credits).

One-time setup (on any computer, see DEPLOY.md):
    pip install modal
    modal token new                                    # opens the browser: sign in to Modal
    modal secret create fitsense-tryon FITSENSE_TOKEN=<a long random text>
    modal deploy tryon_worker/modal_app.py             # prints the worker link: https://...modal.run

The FitSense website (Hugging Face Space) gets that link + token as its secrets TRYON_WORKER_URL / TRYON_WORKER_TOKEN
and forwards the customers' try-ons to it (the token never reaches a browser).
"""
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
REPO = "/opt/fashn-vton-1.5"
WEIGHTS = "/opt/weights"
GPU = "T4"  # enough for FASHN VTON v1.5 (about 30 s a picture); "L4" or "A10G" is faster and costs more
SCALEDOWN_S = 300  # keep the GPU warm 5 minutes after the last request (a customer trying several products)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "libgl1", "libglib2.0-0")
    .env({"HF_HOME": "/opt/hf_cache", "PYTHONUNBUFFERED": "1"})
    .run_commands(
        f"git clone -q https://github.com/fashn-AI/fashn-vton-1.5.git {REPO}",
        # install first: scripts/download_weights.py imports fashn_human_parser, a dependency of the package
        f"cd {REPO} && pip install -q -e . && pip install -q fashn-human-parser",
        # the weights (~2 GB) are baked into the image: a cold start does not download anything
        f"cd {REPO} && python scripts/download_weights.py --weights-dir {WEIGHTS}",
    )
    .add_local_file(HERE / "worker.py", "/opt/worker/worker.py")
)

app = modal.App("fitsense-tryon", image=image)


@app.function(
    gpu=GPU,
    secrets=[modal.Secret.from_name("fitsense-tryon")],  # FITSENSE_TOKEN
    scaledown_window=SCALEDOWN_S,
    max_containers=1,  # one container: the jobs (POST /tryon, then GET /tryon/<job>) live in its memory
    timeout=3600,
)
@modal.concurrent(max_inputs=100)  # many shoppers polling at once; the worker queues the pictures itself
@modal.web_server(port=8000, startup_timeout=900)
def web():
    import os
    import sys

    sys.path.insert(0, "/opt/worker")
    sys.path.insert(0, f"{REPO}/src")
    import worker

    token = os.environ.get("FITSENSE_TOKEN", "").strip()
    if len(token) < 16:
        raise SystemExit("the Modal secret fitsense-tryon needs FITSENSE_TOKEN (16+ characters)")
    # loads the model (about 30-60 s on a T4), then listens on port 8000 in a background thread
    worker.serve(engine="fashn", token=token, port=8000, weights_dir=WEIGHTS, background=True, dtype="auto")
