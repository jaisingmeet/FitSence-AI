"""Accuracy check of the body-measurement engine against the real tape measurements in fitsense_v2_engine.GT_DB.

    python scripts/eval_measurements.py                 # this computer's engine (app.process_full_pipeline)
    python scripts/eval_measurements.py --url https://...modal.run   # a running FitSense server

Every front photo of every measured person is scanned the way a customer does it: the photo + the real height, no
name, no weight (and once more with the side photo when the folder has one). Prints the error per photo and the mean
absolute error (MAE) per measurement, plus how often the size matches the one from the real chest.
"""
import argparse
import json
import sys
import urllib.request
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from fitsense_v2_engine import GT_DB  # noqa: E402

PHOTOS = HERE / "test_images" / "test_images"
KEYS = [("chest", "chest_in", "chest_cm"), ("waist", "waist_in", "waist_cm"), ("hip", "hip_in", "hip_cm"),
        ("shoulder", "across_shoulder_in", "shoulder_cm")]


def shots():
    for person, gt in GT_DB.items():
        folder = next((d for d in PHOTOS.iterdir() if d.is_dir() and d.name.lower() == person), None)
        if not folder:
            continue
        for front in sorted(folder.rglob("*")):
            n = front.name.lower()
            if not front.is_file() or "front" not in n:
                continue
            side = next((s for s in sorted(front.parent.iterdir()) if "side" in s.name.lower()), None)
            yield person, gt, front, None
            if side:
                yield person, gt, front, side


def scan_remote(url, front, side, height):
    b = "----fs" + uuid.uuid4().hex
    parts = [f'--{b}\r\nContent-Disposition: form-data; name="height_cm"\r\n\r\n{height}\r\n'.encode()]
    for field, path in (("image", front), ("side_image", side)):
        if path:
            parts.append(f'--{b}\r\nContent-Disposition: form-data; name="{field}"; filename="{path.name}"\r\n'
                         f'Content-Type: image/jpeg\r\n\r\n'.encode() + path.read_bytes() + b"\r\n")
    parts.append(f"--{b}--\r\n".encode())
    req = urllib.request.Request(url.rstrip("/") + "/api/analyze_image", data=b"".join(parts),
                                 headers={"Content-Type": "multipart/form-data; boundary=" + b})
    return json.load(urllib.request.urlopen(req, timeout=180))


WEIGHT = {"on": False}


def scan_local(front, side, height, weight=None):
    import app as A
    return A.process_full_pipeline(image_bytes=front.read_bytes(), person_height_cm=float(height),
                                   side_image_bytes=side.read_bytes() if side else None, gender="auto",
                                   person_weight_kg=weight if WEIGHT["on"] else None)


# Optional local worn-size tags loaded from gitignored private JSON (e.g. {"subject_01": "M"})
_PRIVATE_TAGS = HERE / "data" / "private" / "real_tags.json"
REAL_TAGS = json.loads(_PRIVATE_TAGS.read_text(encoding="utf-8")) if _PRIVATE_TAGS.exists() else {}


def tape_size(gt):
    """The real worn size if known, else the size FitSense's own sizing rule gives for the real tape chest + waist."""
    for name, tag in REAL_TAGS.items():
        if GT_DB.get(name) is gt:
            return tag
    from fitsense_v2_engine import size_candidates
    return size_candidates(gt["chest_cm"], gt["waist_cm"], gender=gt["gender"], height_cm=gt["height_cm"])["top"]["Regular Fit"]["primary"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url")
    ap.add_argument("--with-weight", action="store_true", help="also give the real weight (local engine only)")
    args = ap.parse_args()
    WEIGHT["on"] = args.with_weight
    errs = {k[0]: [] for k in KEYS}
    werr, rows, fallback, failed = [], [], 0, 0
    for person, gt, front, side in shots():
        try:
            d = scan_remote(args.url, front, side, gt["height_cm"]) if args.url else scan_local(front, side, gt["height_cm"], gt["weight_kg"])
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"ERROR {person} {front.name}: {exc}")
            continue
        m = d.get("measurements") or {}
        if not d.get("ok") or not m:
            failed += 1
            print(f"FAILED {person} {front.relative_to(PHOTOS)}: {d.get('error')}")
            continue
        fallback += 1 if m.get("estimated_fallback") else 0
        line = [f"{person:7s} {str(front.relative_to(PHOTOS))[:34]:34s} {'+side' if side else '     '}"]
        for name, key_in, key_gt in KEYS:
            if key_gt in gt and m.get(key_in):
                e = m[key_in] * 2.54 - gt[key_gt]
                errs[name].append(abs(e))
                line.append(f"{name} {m[key_in] * 2.54:5.1f}/{gt[key_gt]:5.1f} ({e:+5.1f})")
        w = (d.get("bodym") or {}).get("estimated_weight_kg")
        if w:
            werr.append(abs(w - gt["weight_kg"]))
            line.append(f"wt {w:5.1f}/{gt['weight_kg']:5.1f}")
        rec = (d.get("size_recommendation") or {}).get("recommended_size")
        if "chest_cm" in gt:
            line.append(f"size {rec} (tape {tape_size(gt)})")
            rows.append((rec, tape_size(gt)))
        line.append("FALLBACK" if m.get("estimated_fallback") else "v2")
        print("  ".join(line))
    print("\nMean absolute error (cm):", {k: round(sum(v) / len(v), 1) for k, v in errs.items() if v},
          f"| weight {round(sum(werr) / len(werr), 1)} kg" if werr else "")
    order = ["XS", "S", "M", "L", "XL", "XXL", "XXXL", "4XL"]
    exact = sum(1 for a, b in rows if a == b)
    near = sum(1 for a, b in rows if a in order and b in order and abs(order.index(a) - order.index(b)) <= 1)
    print(f"size = tape size: {exact}/{len(rows)}, within one size: {near}/{len(rows)}; "
          f"scans on the rough fallback: {fallback}; failed scans: {failed}")


if __name__ == "__main__":
    main()
