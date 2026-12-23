"""Builds data/product_colors.json: the main colour of every product, for the shop's Color filter.

    python scripts/list_product_images.py     # data/product_images.json (every photo the shop can show)
    python scripts/build_color_index.py       # data/product_colors.json  {image_url: "Navy", ...}

A colour word in the title wins ("Navy Blue Slim Fit Shirt" -> Navy). Otherwise the photo decides: the garment area
(chest for tops, thighs for jeans / trousers) without the studio background and skin, its biggest colour cluster,
named by hue / saturation / brightness. Run it again after the catalogue changes (only new photos are downloaded).
"""
import json
import re
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent.parent
SRC = HERE / "data" / "product_images.json"
OUT = HERE / "data" / "product_colors.json"

COLORS = ["Black", "White", "Grey", "Navy", "Blue", "Green", "Olive", "Red", "Maroon", "Pink", "Yellow", "Orange",
          "Brown", "Beige", "Purple", "Teal"]

# title words -> colour (longest phrases first)
TITLE_WORDS = [
    ("navy blue", "Navy"), ("sky blue", "Blue"), ("light blue", "Blue"), ("off white", "White"), ("off-white", "White"),
    ("dark green", "Green"), ("sea green", "Teal"), ("olive green", "Olive"),
    ("navy", "Navy"), ("black", "Black"), ("white", "White"), ("grey", "Grey"), ("gray", "Grey"), ("charcoal", "Grey"),
    ("blue", "Blue"), ("indigo", "Navy"), ("green", "Green"), ("mint", "Green"), ("olive", "Olive"),
    ("khaki", "Beige"), ("beige", "Beige"), ("cream", "Beige"), ("camel", "Brown"), ("tan", "Brown"),
    ("brown", "Brown"), ("coffee", "Brown"), ("rust", "Orange"), ("orange", "Orange"), ("peach", "Pink"),
    ("pink", "Pink"), ("red", "Red"), ("maroon", "Maroon"), ("burgundy", "Maroon"), ("wine", "Maroon"),
    ("yellow", "Yellow"), ("mustard", "Yellow"), ("purple", "Purple"), ("lavender", "Purple"), ("violet", "Purple"),
    ("teal", "Teal"), ("turquoise", "Teal"),
]
BOTTOMS = re.compile(r"jean|trouser|chino|cargo|jogger|track ?pant|pant|shorts|denim", re.I)
TOPS_HINT = re.compile(r"shirt|tee|t-shirt|kurta|jacket|sweat|hood|polo|top|blazer", re.I)


def color_from_title(title: str):
    t = " " + title.lower() + " "
    for word, name in TITLE_WORDS:
        if re.search(r"(?<![a-z])" + re.escape(word) + r"(?![a-z])", t):
            return name
    return None


def name_hsv(h, s, v):
    """h 0-360, s and v 0-1 -> colour name."""
    if v < 0.13:
        return "Black"
    if v < 0.26:  # very dark: black unless clearly coloured
        if s < 0.40:
            return "Black"
        if h < 15 or h >= 330:
            return "Maroon"
        if h < 45:
            return "Brown"
        if h < 165:
            return "Olive" if h < 90 else "Green"
        if h < 260:
            return "Navy"
        return "Purple"
    if s < 0.075:
        return "White" if v > 0.82 else ("Grey" if v > 0.30 else "Black")
    if s < 0.26 and v > 0.66:  # pale colours
        if 185 <= h < 260:
            return "Blue"
        if 260 <= h < 300:
            return "Purple"
        if h >= 300 or h < 12:
            return "Pink"
        if 46 <= h < 66 and s > 0.15:
            return "Yellow"
        if 12 <= h < 66:
            return "Beige"
        if 66 <= h < 185:
            return "Green" if s > 0.10 else ("White" if v > 0.85 else "Grey")
    if s < 0.16:
        return "White" if v > 0.85 else ("Grey" if v > 0.30 else "Black")
    if h < 12 or h >= 340:
        if v < 0.45:
            return "Maroon"
        return "Pink" if (s < 0.45 and v > 0.6) else "Red"
    if h < 38:
        if s < 0.40 and v > 0.55:
            return "Beige"
        return "Brown" if v < 0.62 else "Orange"
    if h < 66:
        if s < 0.40:
            return "Beige" if v > 0.55 else "Olive"
        return "Olive" if v < 0.55 else "Yellow"
    if h < 165:
        return "Olive" if (h < 95 and (v < 0.5 or s < 0.4)) else "Green"
    if h < 195:
        return "Teal"
    if h < 255:
        if s < 0.25:
            return "Grey"
        return "Navy" if v < 0.42 else "Blue"
    if h < 295:
        return "Purple"
    return "Maroon" if v < 0.42 else "Pink"


_POSE = {}


def garment_box(img, bottoms: bool):
    """(x0, y0, x1, y1) of the chest (tops) or the thighs (bottoms) from MediaPipe pose; None if no person."""
    import threading
    import mediapipe as mp
    from mediapipe.tasks import python as mpt
    from mediapipe.tasks.python import vision
    key = threading.get_ident()
    if key not in _POSE:
        model = HERE / "Models" / "pose_landmarker_full.task"
        _POSE[key] = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
            base_options=mpt.BaseOptions(model_asset_path=str(model)), num_poses=1))
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    res = _POSE[key].detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    if not res.pose_landmarks:
        return None
    L = res.pose_landmarks[0]
    h, w = img.shape[:2]
    P = lambda i: (L[i].x * w, L[i].y * h, L[i].visibility)  # noqa: E731
    ls, rs, lh, rh, lk, rk = P(11), P(12), P(23), P(24), P(25), P(26)
    if min(ls[2], rs[2], lh[2], rh[2]) < 0.4:
        return None
    if bottoms:
        if min(lk[2], rk[2]) < 0.3:
            return None
        x0, x1 = sorted([lh[0], rh[0]])
        pad = (x1 - x0) * 0.15
        ytop = (lh[1] + rh[1]) / 2
        ybot = (lk[1] + rk[1]) / 2
        return int(x0 - pad), int(ytop + (ybot - ytop) * 0.15), int(x1 + pad), int(ytop + (ybot - ytop) * 0.8)
    xs = sorted([ls[0], rs[0], lh[0], rh[0]])
    x0, x1 = xs[0], xs[-1]
    ys, yh = (ls[1] + rs[1]) / 2, (lh[1] + rh[1]) / 2
    shrink = (x1 - x0) * 0.18
    return int(x0 + shrink), int(ys + (yh - ys) * 0.12), int(x1 - shrink), int(ys + (yh - ys) * 0.85)


def color_from_image(img, bottoms: bool):
    h, w = img.shape[:2]
    box = None
    try:
        box = garment_box(img, bottoms)
    except Exception:  # noqa: BLE001
        box = None
    if box:
        x0, y0, x1, y1 = max(0, box[0]), max(0, box[1]), min(w, box[2]), min(h, box[3])
        crop = img[y0:y1, x0:x1] if (x1 - x0 > 8 and y1 - y0 > 8) else img[0:0]
    else:
        y0, y1 = (0.50, 0.80) if bottoms else (0.26, 0.56)
        crop = img[int(h * y0):int(h * y1), int(w * 0.34):int(w * 0.66)]
    if crop.size == 0:
        return None
    lab_full = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    border = np.concatenate([lab_full[:6].reshape(-1, 3), lab_full[-6:].reshape(-1, 3),
                             lab_full[:, :6].reshape(-1, 3), lab_full[:, -6:].reshape(-1, 3)])
    bg = np.median(border, axis=0)
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).astype(np.float32).reshape(-1, 3)
    px = crop.reshape(-1, 3)
    keep = np.linalg.norm(lab - bg, axis=1) > 14            # not the studio background
    ycc = cv2.cvtColor(crop, cv2.COLOR_BGR2YCrCb).reshape(-1, 3)
    skin = (ycc[:, 1] > 138) & (ycc[:, 1] < 172) & (ycc[:, 2] > 80) & (ycc[:, 2] < 125)
    sel = (keep & ~skin) if not box else ~skin  # inside the body box the background is not a concern
    if sel.sum() < 0.12 * len(px):
        sel = keep if keep.sum() > 0.12 * len(px) else np.ones(len(px), bool)
    data = lab[sel]
    k = 3 if len(data) > 60 else 1
    _, labels, centers = cv2.kmeans(data, k, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0),
                                    3, cv2.KMEANS_PP_CENTERS)
    best = np.bincount(labels.ravel(), minlength=k).argmax()
    c_lab = np.clip(centers[best], 0, 255).astype(np.uint8).reshape(1, 1, 3)
    b, g, r = cv2.cvtColor(c_lab, cv2.COLOR_LAB2BGR)[0, 0].astype(float)
    hsv = cv2.cvtColor(np.uint8([[[b, g, r]]]), cv2.COLOR_BGR2HSV)[0, 0]
    return name_hsv(hsv[0] * 2.0, hsv[1] / 255.0, hsv[2] / 255.0)


def small_url(u: str) -> str:
    # Myntra's image CDN resizes on the fly: a 360 px wide copy is enough
    return re.sub(r"h_\d+,q_\d+,w_\d+", "h_480,q_80,w_360", u)


def fetch(u: str):
    req = urllib.request.Request(small_url(u), headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        data = r.read()
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)


def classify(item):
    url, meta = item
    title = meta.get("title", "")
    by_title = color_from_title(title)
    if by_title:
        return url, by_title, "title"
    try:
        img = fetch(url)
        if img is None:
            return url, None, "unreadable"
        bottoms = bool(BOTTOMS.search(title + " " + meta.get("category", ""))) and not TOPS_HINT.search(title)
        return url, color_from_image(img, bottoms), "photo"
    except Exception as exc:  # noqa: BLE001
        return url, None, f"error {exc}"


def main():
    items = json.loads(SRC.read_text(encoding="utf-8"))
    done = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    todo = [(u, m) for u, m in items.items() if u not in done]
    print(f"{len(items)} photos, {len(todo)} to classify")
    stats = {}
    with ThreadPoolExecutor(16) as ex:
        for i, (url, col, how) in enumerate(ex.map(classify, todo), 1):
            if col:
                done[url] = col
            stats[how.split()[0]] = stats.get(how.split()[0], 0) + 1
            if i % 200 == 0:
                print(i, stats, flush=True)
    OUT.write_text(json.dumps(done, indent=0), encoding="utf-8")
    counts = {c: list(done.values()).count(c) for c in COLORS}
    print("saved", len(done), stats)
    print(counts)


if __name__ == "__main__":
    sys.exit(main())
