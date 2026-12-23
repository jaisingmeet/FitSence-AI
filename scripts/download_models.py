#!/usr/bin/env python3
"""
Download (or copy locally / verify) FitSense AI runtime model weights using the
committed scripts/models_manifest.json (zero dependency on external files).

Usage:
    python scripts/download_models.py                     # Download from GitHub Release v1.0-models
    python scripts/download_models.py --verify-only       # Check existing files' SHA256 hashes
    python scripts/download_models.py --local-dir <dir>   # Copy from a local release-assets folder

Notes:
- Exact folder names expected by final/app.py are preserved, including the
  double space in "YOLO  DeepFashion2 pretrained model" and "rendomforest bodym".
- MediaPipe pose_landmarker_full.task uses Google's official storage URL.
- Ultralytics yolov8n-seg.pt auto-downloads on first Body Scan.
- Legacy VITON-HD checkpoints (588 MB) are NOT downloaded; active virtual try-on
  uses FASHN VTON v1.5 (Colab/Kaggle GPU worker or free HF Space fallback).
"""
import argparse
import hashlib
import json
import shutil
import sys
import urllib.error
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = Path(__file__).resolve().parent / "models_manifest.json"
RELEASE_BASE_URL = "https://github.com/jaisingmeet/FitSence-AI/releases/download/v1.0-models/"


def load_manifest():
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(f"Manifest missing: {MANIFEST_PATH}")
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_file(path: Path, expected: str) -> bool:
    if not path.exists():
        print(f"  [MISS] {path.relative_to(REPO_ROOT)}")
        return False
    actual = sha256_file(path)
    if actual.lower() != expected.lower():
        print(f"  [FAIL] SHA256 mismatch for {path.relative_to(REPO_ROOT)}")
        print(f"         expected: {expected}")
        print(f"         actual:   {actual}")
        return False
    print(f"  [OK]   {path.relative_to(REPO_ROOT)} (sha256 verified)")
    return True


def main():
    ap = argparse.ArgumentParser(description="Download, copy, or verify FitSense AI model weights.")
    ap.add_argument("--base-url", default=RELEASE_BASE_URL, help="GitHub Release base URL.")
    ap.add_argument("--local-dir", default=None, help="Copy from a local release-assets folder.")
    ap.add_argument("--verify-only", action="store_true", help="Only verify SHA256 of existing files.")
    ap.add_argument("--force", action="store_true", help="Re-download/copy even if already verified.")
    args = ap.parse_args()

    assets = load_manifest()
    local_root = Path(args.local_dir).resolve() if args.local_dir else None
    failed = 0

    for item in assets:
        rel_name = item["release_file"]
        target_rel = item["target"]
        expected_sha = item["sha256"]
        official_url = item.get("official_url")
        dst = REPO_ROOT / target_rel

        if args.verify_only:
            if not verify_file(dst, expected_sha):
                failed += 1
            continue

        dst.parent.mkdir(parents=True, exist_ok=True)
        if not args.force and dst.exists() and sha256_file(dst).lower() == expected_sha.lower():
            print(f"  [SKIP] {target_rel} (already present & verified)")
            continue

        if local_root:
            candidates = [
                local_root / rel_name,
                local_root / target_rel.replace("final/Models/", ""),
            ]
            src = next((c for c in candidates if c.exists()), None)
            if not src:
                print(f"  [MISS] {rel_name} not found in {local_root}")
                failed += 1
                continue
            shutil.copy2(src, dst)
        else:
            url = official_url or (args.base_url.rstrip("/") + "/" + rel_name)
            print(f"  [GET]  {url} -> {target_rel}")
            try:
                urllib.request.urlretrieve(url, dst)
            except urllib.error.HTTPError as exc:
                if exc.code == 404:
                    print(f"  [404]  Asset not found at: {url}")
                    print('         See the "Download models" section in README.md to upload or fetch v1.0-models.')
                else:
                    print(f"  [FAIL] HTTP {exc.code} downloading {rel_name}: {exc.reason}")
                failed += 1
                continue
            except Exception as exc:
                print(f"  [FAIL] Could not download {rel_name}: {exc}")
                print('         See the "Download models" section in README.md for manual setup.')
                failed += 1
                continue

        if not verify_file(dst, expected_sha):
            failed += 1

    print("\nNote: yolov8n-seg.pt auto-downloads via Ultralytics on first Body Scan.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
