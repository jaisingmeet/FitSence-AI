"""Publish FitSense AI to a Hugging Face Space (the public website; runs with the laptop switched off).

    python deploy/deploy_space.py --space <your-hf-username>/fitsense-ai

Needs `hf auth login` (or `huggingface-cli login`) once, with a token that can write. Reads the try-on worker link + token
for the cloud from the project's .env: CLOUD_TRYON_WORKER_URL (the https://...modal.run link printed by
`modal deploy tryon_worker/modal_app.py`) and CLOUD_TRYON_WORKER_TOKEN (the FITSENSE_TOKEN of the Modal secret), and
stores them as the Space's private secrets. Nothing else from .env is uploaded.

Run it again after any change: only changed files are uploaded; the Space rebuilds by itself (about 10 minutes).
"""
import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SPACE_FILES = ROOT / "deploy" / "space"

# final/ goes up as it is (models, catalogue, static files, test subjects), without these:
IGNORE = [
    ".env", ".env.*", "*.log", "*.zip", "*.ipynb", "**/__pycache__/**", "__pycache__/**",
    "app.py.*", "app_v6_backup.py", "patch_app.py",
    "NOTEBOOKS/**", "runtime/**", "test_images/**", "reports/body_detection_test.png", "*.pt.bak", "src/**/*.js", "src/**/node_modules/**",
]


def read_env():
    env = {}
    p = ROOT / ".env"
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                env[k.strip()] = v.strip().strip('"').strip("'")
    return env


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--space", required=True, help="<hf-username>/<space-name>, e.g. <your-hf-username>/fitsense-ai")
    ap.add_argument("--hardware", default=None, help="optional paid hardware, e.g. cpu-upgrade (never sleeps)")
    args = ap.parse_args()

    from huggingface_hub import HfApi
    api = HfApi()
    who = api.whoami()["name"]
    print("Hugging Face account:", who)

    api.create_repo(args.space, repo_type="space", space_sdk="docker", exist_ok=True, private=False)
    env = read_env()
    url, token = env.get("CLOUD_TRYON_WORKER_URL", ""), env.get("CLOUD_TRYON_WORKER_TOKEN", "")
    if url and token:
        api.add_space_secret(args.space, "TRYON_WORKER_URL", url)
        api.add_space_secret(args.space, "TRYON_WORKER_TOKEN", token)
        print("try-on worker secrets set:", url)
    else:
        print("Virtual try-on: the free engine (FASHN VTON v1.5 on Hugging Face's free ZeroGPU, no card needed). "
              "To use your own GPU worker instead, set CLOUD_TRYON_WORKER_URL / CLOUD_TRYON_WORKER_TOKEN and run this again.")
    api.add_space_variable(args.space, "FITSENSE_PUBLIC", "1")

    print("uploading the Docker files...")
    api.upload_folder(repo_id=args.space, repo_type="space", folder_path=str(SPACE_FILES), path_in_repo=".",
                      commit_message="FitSense AI: Docker setup")
    print("uploading final/ (models + catalogue, about 1.2 GB the first time; later only the changes)...")
    api.upload_folder(repo_id=args.space, repo_type="space", folder_path=str(ROOT / "final"), path_in_repo="final",
                      ignore_patterns=IGNORE, commit_message="FitSense AI: app, models and data")
    if args.hardware:
        api.request_space_hardware(args.space, args.hardware)

    sub = args.space.replace("/", "-").replace("_", "-").replace(".", "-").lower()
    print()
    print("Done. The Space builds now (about 10 minutes the first time): https://huggingface.co/spaces/" + args.space)
    print("Customers open:  https://" + sub + ".hf.space")


if __name__ == "__main__":
    sys.exit(main())
