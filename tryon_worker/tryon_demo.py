"""tryon_demo.py: demo safety for virtual try-on (same idea as FitSense_AI's scripts/tryon_demo.py).

Sends ONE demo person photo and a few products to the running try-on worker (tryon_worker.ipynb on Colab / Kaggle,
or `python tryon_worker/worker.py --engine mock --token T --port 8790` locally) and saves the pictures in
final/static/tryon_demo/ + manifest.json. With "Demo mode" ticked in Try-on settings the studio shows these pictures
instead of calling the worker, so a presentation never depends on the free GPU being up.

The products come from the running app (python run_app.py): the home page's curated products and the catalog
recommendations for one size. Keys in the manifest are the product photo URLs (the same keys the page uses).

    python tryon_worker/tryon_demo.py --worker https://xxxx.trycloudflare.com --token T --person demo.jpg --pick 10
    python tryon_worker/tryon_demo.py --worker ... --token T --person demo.jpg --size L --category Jeans --pick 6

final/static/tryon_demo/ shows a real person: keep it out of git (it is in .gitignore).
"""
import argparse
import base64
import io
import json
import sys
import time
import urllib.request
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "final" / "static" / "tryon_demo"
HEADERS = {"ngrok-skip-browser-warning": "1", "User-Agent": "FitSense try-on demo"}
# the same rule as final/static/fitsense_tryon/tryon.js tryonCategory()
BOTTOMS = ("jeans", "trousers", "shorts", "track pants", "joggers", "chinos", "pants", "skirts", "bottomwear")
ONE_PIECES = ("dresses", "jumpsuits", "co-ords")


def category(c: str) -> str:
    c = (c or "").strip().lower()
    return "bottoms" if c in BOTTOMS else "one-pieces" if c in ONE_PIECES else "tops"


def call(url, data=None, token=None, timeout=30):
    h = dict(HEADERS)
    if token:
        h["Authorization"] = f"Bearer {token}"
    body = None
    if data is not None:
        body = json.dumps(data).encode()
        h["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=body, headers=h, method="POST" if body else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, json.loads(r.read().decode())


def products(app, size, cat, pick):
    out, seen = [], set()
    for path in ("/api/myntra/trending_men", "/api/myntra/wardrobe_men"):
        try:
            _, j = call(app + path)
            for p in j.get("products", []):
                out.append({"key": p.get("image"), "name": f"{p.get('brand', '')} {p.get('name', '')}".strip(), "category": p.get("category")})
        except Exception as e:  # noqa: BLE001
            print("could not read", path, e)
    try:
        _, j = call(app + "/api/recommendations", {"size": size, "category": cat, "offset": 0, "limit": 24})
        for p in j.get("products", []):
            out.append({"key": p.get("primary_image_url"), "name": f"{p.get('brand', '')} {p.get('title', '')}".strip(), "category": p.get("category") or cat})
    except Exception as e:  # noqa: BLE001
        print("could not read the recommendations", e)
    # interleave categories so the demo set covers tops and bottoms
    by_cat = {}
    for p in out:
        if p["key"] and p["key"].startswith("http") and p["key"] not in seen:
            seen.add(p["key"])
            by_cat.setdefault(p["category"], []).append(p)
    picks, k = [], 0
    while len(picks) < pick and any(len(v) > k for v in by_cat.values()):
        picks += [v[k] for v in by_cat.values() if len(v) > k][: pick - len(picks)]
        k += 1
    return picks


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--worker", required=True, help="the worker link (https://....ngrok-free.dev / trycloudflare.com / http://localhost:8790)")
    ap.add_argument("--token", required=True)
    ap.add_argument("--person", required=True, help="the demo person's full-body front photo")
    ap.add_argument("--app", default="http://localhost:5000", help="the running FitSense app")
    ap.add_argument("--size", default="M")
    ap.add_argument("--category", default="Shirts")
    ap.add_argument("--pick", type=int, default=10)
    ap.add_argument("--steps", type=int, default=12)
    a = ap.parse_args()
    worker = a.worker.rstrip("/")

    img = Image.open(a.person).convert("RGB")
    img.thumbnail((1920, 1920))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=90)
    person = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()

    status, health = call(worker + "/health", token=a.token, timeout=20)
    print("worker:", health.get("model"), health.get("device"), health.get("dtype"))
    picks = products(a.app.rstrip("/"), a.size, a.category, a.pick)
    if not picks:
        sys.exit("no products found: is the app running (python run_app.py)?")

    OUT.mkdir(parents=True, exist_ok=True)
    mf = OUT / "manifest.json"
    manifest = json.loads(mf.read_text(encoding="utf-8")) if mf.exists() else {"person": None, "items": {}}
    for i, p in enumerate(picks, 1):
        cat = category(p["category"])
        print(f"[{i}/{len(picks)}] {p['name'][:60]} ({cat})", flush=True)
        t0 = time.time()
        try:
            _, j = call(worker + "/tryon", {"person": person, "garment_url": p["key"], "category": cat, "garment_photo_type": "model",
                                            "steps": a.steps, "frame": "crop", "segmentation_free": False}, a.token)
            job = j["job"]
            while True:
                time.sleep(3)
                _, s = call(f"{worker}/tryon/{job}", token=a.token)
                if s["state"] == "done":
                    break
                if s["state"] == "error":
                    raise RuntimeError(s.get("error") or s.get("kind"))
                if time.time() - t0 > 600:
                    raise RuntimeError("timed out")
        except Exception as e:  # noqa: BLE001
            print("   failed:", e)
            continue
        name = f"demo_{len(manifest['items']) + 1:03d}"
        out = Image.open(io.BytesIO(base64.b64decode(s["image"].split(",", 1)[1]))).convert("RGB")
        out.save(OUT / f"{name}.jpg", quality=92)
        before = None
        box = (s.get("crop") or {}).get("box")
        b = img.crop(tuple(box)) if box else img
        b.save(OUT / f"{name}_before.jpg", quality=90)
        before = f"{name}_before.jpg"
        manifest["items"][p["key"]] = {"image": f"{name}.jpg", "before": before, "category": cat, "seconds": s.get("seconds"), "name": p["name"]}
        mf.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
        print(f"   saved {name}.jpg in {time.time() - t0:.0f} s")
    print(f"done: {len(manifest['items'])} pictures in {OUT}. Tick Demo mode in Try-on settings to use them.")


if __name__ == "__main__":
    main()
