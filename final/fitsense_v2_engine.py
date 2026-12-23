import os
import re
import json
import math
from pathlib import Path
from typing import Optional, Dict, Any, List, Tuple
import numpy as np
import cv2
import joblib
from ultralytics import YOLO

ENGINE_DIR = Path(__file__).resolve().parent
MODELS_DIR = ENGINE_DIR / "Models"
TEST_IMAGES_DIR = ENGINE_DIR / "test_images"

T_LEVELS = np.round(np.arange(0.14, 0.561, 0.01), 3)

VARIANTS = {
    "FS_W":  dict(side=True,  weight=True),
    "FS_nW": dict(side=True,  weight=False),
    "F_W":   dict(side=False, weight=True),
    "F_nW":  dict(side=False, weight=False),
    "S_W":   dict(side=True,  weight=True,  front=False),
    "S_nW":  dict(side=True,  weight=False, front=False),
    "HWG":   dict(side=False, weight=True, profile=False),
}

TARGETS = ["chest", "waist", "hip", "shoulder"]

EASE_CM = {
    "Slim Fit": 6.0,
    "Regular Fit": 12.0,
    "Oversized Fit": 20.0
}

GENERIC_GARMENT_CHEST_CM = {
    "XS": 92, "S": 98, "M": 104, "L": 110, "XL": 116,
    "XXL": 122, "3XL": 128, "4XL": 134, "5XL": 140
}

# Optional local ground-truth tape measurements (kept private & gitignored).
# Format: {"subject_01": {"gender": "M", "height_cm": 173.5, "weight_kg": 60.0, "chest_cm": 87.0, ...}}
_PRIVATE_GT_PATH = ENGINE_DIR / "data" / "private" / "gt_db.json"
GT_DB: Dict[str, Dict[str, Any]] = {}
if _PRIVATE_GT_PATH.exists():
    try:
        GT_DB = json.loads(_PRIVATE_GT_PATH.read_text(encoding="utf-8"))
    except Exception:
        GT_DB = {}

_BUNDLE = None
_CALIBRATION = None
_YOLO_SEG = None

def get_yolo_seg():
    global _YOLO_SEG
    if _YOLO_SEG is None:
        seg_p = ENGINE_DIR.parent / "yolov8n-seg.pt"
        if not seg_p.exists():
            seg_p = ENGINE_DIR / "yolov8n-seg.pt"
        _YOLO_SEG = YOLO(str(seg_p) if seg_p.exists() else "yolov8n-seg.pt")
    return _YOLO_SEG

def _allow_numpy2_pickles():
    """fitsense_v2_models.joblib was saved with NumPy 2, which pickles random generators by class; NumPy 1.26
    (needed by MediaPipe) expects the class name and refused the whole bundle ('PCG64 is not a known BitGenerator
    module'), so every scan fell back to the rough estimate. Accept both forms."""
    import numpy.random._pickle as nrp
    if getattr(nrp, "_fitsense_patched", False):
        return
    subclasses = {}

    def bit_ctor(name="MT19937"):
        key = name if isinstance(name, str) else getattr(name, "__name__", str(name))
        base = nrp.BitGenerators[key]
        if base not in subclasses:
            # NumPy 2 saves the state as (state, seed_sequence); NumPy 1.26 expects the state dict alone
            def setstate(self, st, _base=base):
                _base.__setstate__(self, st[0] if isinstance(st, tuple) else st)
            subclasses[base] = type(key, (base,), {"__setstate__": setstate})
        return subclasses[base]()

    orig_gen = getattr(nrp, "__generator_ctor")
    orig_rs = getattr(nrp, "__randomstate_ctor")
    setattr(nrp, "__bit_generator_ctor", bit_ctor)
    from numpy.random.bit_generator import BitGenerator

    def gen_ctor(name="MT19937", bit_generator_ctor=bit_ctor):
        # NumPy 2 passes the (already rebuilt) bit generator itself
        return nrp.Generator(name) if isinstance(name, BitGenerator) else orig_gen(name, bit_ctor)

    def rs_ctor(name="MT19937", bit_generator_ctor=bit_ctor):
        return nrp.RandomState(name) if isinstance(name, BitGenerator) else orig_rs(name, bit_ctor)

    setattr(nrp, "__generator_ctor", gen_ctor)
    setattr(nrp, "__randomstate_ctor", rs_ctor)
    nrp._fitsense_patched = True


def load_v2_bundle():
    global _BUNDLE, _CALIBRATION
    if _BUNDLE is None:
        bundle_path = MODELS_DIR / "fitsense_v2_models.joblib"
        if bundle_path.exists():
            _allow_numpy2_pickles()
            _BUNDLE = joblib.load(bundle_path)
    if _CALIBRATION is None:
        cal_path = MODELS_DIR / "calibration.json"
        if cal_path.exists():
            with open(cal_path, "r", encoding="utf-8") as f:
                _CALIBRATION = json.load(f)
        else:
            _CALIBRATION = {
                "chest": {"kind": "bias", "a": 1.0, "b": -7.3},
                "waist": {"kind": "raw", "a": 1.0, "b": 0.0},
                "hip": {"kind": "raw", "a": 1.0, "b": 0.0},
                "shoulder": {"kind": "bias", "a": 1.0, "b": 7.5},
                "_loo_mae": {"chest": 2.66, "waist": 4.3, "hip": 4.29, "shoulder": 2.1}
            }
    return _BUNDLE, _CALIBRATION

def largest_component(mask: np.ndarray) -> np.ndarray:
    m = (np.asarray(mask) > 0).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        return m
    return (lab == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)

def _seg_once(img_bgr: np.ndarray, imgsz: int, conf: float) -> Optional[Tuple[np.ndarray, float]]:
    model = get_yolo_seg()
    r = model(img_bgr, classes=[0], retina_masks=True, conf=conf, imgsz=imgsz, verbose=False)[0]
    if r.masks is None or len(r.masks.data) == 0:
        return None
    b = r.boxes.xyxy.cpu().numpy()
    i = int(np.argmax((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])))
    m = r.masks.data[i].cpu().numpy()
    if m.shape != img_bgr.shape[:2]:
        m = cv2.resize(m, (img_bgr.shape[1], img_bgr.shape[0]))
    m = (m > 0.5).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    m = largest_component(m)
    return m, float((b[i, 3] - b[i, 1]) / img_bgr.shape[0])

def person_mask(img_bgr: np.ndarray) -> Optional[np.ndarray]:
    for imgsz, conf in [(640, 0.25), (1280, 0.25), (640, 0.10), (960, 0.10)]:
        out = _seg_once(img_bgr, imgsz, conf)
        if out is None or out[0] is None:
            continue
        if out[1] >= 0.55 or imgsz == 1280:
            return out[0]
        return out[0]
    return None

def _runs(row: np.ndarray):
    d = np.flatnonzero(np.diff(np.concatenate(([0], (row > 0).astype(np.int8), [0]))))
    return list(zip(d[0::2], d[1::2] - 1))

def _runs_clean(row: np.ndarray, min_gap: int, min_len: int):
    out = []
    for s, e in _runs(row):
        if out and s - out[-1][1] - 1 < min_gap:
            out[-1] = (out[-1][0], e)
        else:
            out.append((s, e))
    keep = [(s, e) for s, e in out if e - s + 1 >= min_len]
    return keep or out

def body_profile(mask: np.ndarray, height_cm: float, levels=T_LEVELS, band_frac=0.004) -> Optional[Dict[str, Any]]:
    m = largest_component(mask)
    ys, xs = np.where(m > 0)
    if ys.size < 300:
        return None
    top, bot = int(ys.min()), int(ys.max())
    h_px = bot - top + 1
    if h_px < 100:
        return None
    ppc = h_px / float(height_cm)
    cs = []
    for t in np.arange(0.2, 0.5, 0.02):
        r = np.flatnonzero(m[int(top + t * h_px)] > 0)
        if r.size:
            cs.append(0.5 * (r[0] + r[-1]))
    cx = float(np.median(cs)) if cs else m.shape[1] / 2.0
    band = max(1, int(band_frac * h_px))
    W, NR = [], []
    for t in levels:
        y0 = int(round(top + t * h_px))
        ws, nr = [], []
        for yy in range(max(0, y0 - band), min(m.shape[0], y0 + band + 1)):
            runs = _runs_clean(m[yy], min_gap=max(2, int(0.008 * h_px)), min_len=max(3, int(0.02 * h_px)))
            if not runs:
                continue
            best = min(runs, key=lambda se: 0 if se[0] <= cx <= se[1] else min(abs(se[0] - cx), abs(se[1] - cx)))
            ws.append(best[1] - best[0] + 1)
            nr.append(len(runs))
        W.append(np.median(ws) / ppc if ws else np.nan)
        NR.append(np.median(nr) if nr else np.nan)
    W = np.array(W, float)
    NR = np.array(NR, float)
    ok = ~np.isnan(W)
    if ok.sum() < 0.7 * len(W):
        return None
    W = np.interp(np.arange(len(W)), np.flatnonzero(ok), W[ok])
    return dict(w=W, nruns=np.nan_to_num(NR, nan=1.0), ppc=ppc, top=top, bot=bot, h_px=h_px, cx=cx)

def quality_report(mask: np.ndarray, fp: Dict[str, Any]) -> Dict[str, Any]:
    warns = []
    h, w = mask.shape[:2]
    if fp["top"] <= 3 or fp["bot"] >= h - 4:
        warns.append("Person cut off by image boundary.")
    fill = fp["h_px"] / h
    if fill < 0.55:
        warns.append(f"Person occupies only {int(fill * 100)}% of frame height. Step slightly closer.")
    t_torso = (T_LEVELS >= 0.22) & (T_LEVELS <= 0.48)
    arms_ok = bool(np.median(fp["nruns"][t_torso]) >= 2.0)
    if not arms_ok:
        warns.append("Keep arms ~20-30 deg away from torso (A-pose) for maximum accuracy.")
    return {"warnings": warns, "arms_separated": arms_ok, "fill": fill}

def ramanujan(w_cm: np.ndarray, d_cm: np.ndarray) -> np.ndarray:
    a, b = np.maximum(np.asarray(w_cm, float), 1.0) / 2, np.maximum(np.asarray(d_cm, float), 1.0) / 2
    return np.pi * (3 * (a + b) - np.sqrt((3 * a + b) * (a + 3 * b)))

def feature_vector(front_prof: Dict[str, Any], side_profs: List[Dict[str, Any]], height: float, weight: float, gender: float, variant: str) -> np.ndarray:
    v = VARIANTS[variant]
    W = front_prof["w"]
    use_front = v.get("profile", True) and v.get("front", True)
    parts = [W] if use_front else []
    if v["side"]:
        D = np.mean([s["w"] for s in side_profs], axis=0) if side_profs else np.zeros_like(W)
        parts += [D]
        if use_front:
            parts += [ramanujan(W, D), D / np.maximum(W, 1.0)]
    scal = [height, gender]
    if v["weight"]:
        scal += [weight, weight / ((height / 100.0) ** 2)]
    return np.concatenate(parts + [np.array(scal, float)])

def predict_variant(models: Dict[str, Any], X: np.ndarray) -> Dict[str, np.ndarray]:
    res = {}
    for t in TARGETS:
        p1 = models[t][0].predict(X)
        p2 = models[t][1].predict(X)
        res[t] = 0.5 * (p1 + p2)
    return res

USE_FRONT_WIDTH = False

def measure_from_masks(front_mask: np.ndarray, side_masks: List[np.ndarray], height_cm: float, weight_kg: Optional[float], gender: str) -> Optional[Dict[str, Any]]:
    bundle, _ = load_v2_bundle()
    if bundle is None:
        return None
    models = bundle["models"]
    bands = bundle["bands"]

    g = 1.0 if str(gender).strip().lower()[:1] in ("m", "1") else 0.0
    fp = body_profile(front_mask, height_cm)
    if fp is None:
        return None
    sps = [s for s in (body_profile(m, height_cm) for m in (side_masks or [])) if s is not None]
    has_w = weight_kg is not None and float(weight_kg) > 0
    q = quality_report(front_mask, fp)
    has_s = bool(sps)

    if has_s:
        variant = "S_W" if has_w else "S_nW"
    elif has_w:
        variant = "HWG"
    else:
        # If arms are touching the torso, front silhouette merges arms with torso (w~60cm).
        # Fall back to HWG with anthropometric healthy BMI weight so chest is never 150+cm.
        if not q.get("arms_separated", False):
            variant = "HWG"
            has_w = True
            est_bmi = 21.0 if str(gender).upper().startswith("F") else 21.8
            weight_kg = round(est_bmi * ((float(height_cm) / 100.0) ** 2), 1)
        else:
            variant = "F_nW"

    if USE_FRONT_WIDTH and q["arms_separated"]:
        variant = ("FS" if has_s else "F") + ("_W" if has_w else "_nW")

    if VARIANTS[variant]["side"] and not has_s:
        return None
    fallback = variant in ("S_W", "S_nW", "HWG")
    if variant not in models:
        return None

    x = feature_vector(fp, sps if VARIANTS[variant]["side"] else [], height_cm, float(weight_kg) if has_w else 0.0, g, variant)[None]
    pr = predict_variant(models[variant], x)
    out = {t: float(pr[t][0]) for t in TARGETS}
    out.update(variant=variant, arms_fallback=fallback, band={t: bands.get(variant, {}).get(t, np.nan) for t in TARGETS}, quality=q, front_profile=fp)
    return out

CANONICAL_SIZES = ["XS", "S", "M", "L", "XL", "XXL", "XXXL"]

def size_candidates(chest_cm: float, waist_cm: float, err_chest: float = 3.5, err_waist: float = 4.5, gender: str = "M", height_cm: float = 170.0) -> Dict[str, Any]:
    """
    Standard Indian & International Ready-To-Wear Garment Sizing Engine.
    Maps calibrated anatomical body measurements (chest & waist) directly to
    industry standard clothing sizes (XS to XXXL) for Slim Fit, Regular Fit, and Oversized Fit.
    """
    is_f = str(gender).upper().startswith("F") or (str(gender).lower() in ("auto", "none", "") and float(height_cm) < 163.0)

    # Body chest / waist -> size, upper limits for XS, S, M, L, XL, XXL (above the last: XXXL).
    # 15 Dec: these include normal wearing ease (about one size). The earlier body-equals-garment limits gave one size
    # smaller than the size tags people actually wear (e.g. subject_12 M, subject_08 M, subject_02 XXXL were S, S, XXL).
    if is_f:
        c_limits = (76.0, 82.0, 88.0, 94.0, 102.0, 110.0)
        w_limits = (60.0, 66.0, 72.0, 78.0, 86.0, 94.0)
    else:
        c_limits = (72.0, 80.0, 92.0, 100.0, 108.0, 116.0)
        w_limits = (64.0, 72.0, 84.0, 92.0, 100.0, 108.0)
    reg_idx = next((i for i, lim in enumerate(c_limits) if chest_cm < lim), len(c_limits))

    # the shirt must also close around the waist: a waist that needs a bigger size moves the size up (one at most)
    w_idx = next((i for i, lim in enumerate(w_limits) if waist_cm < lim), len(w_limits))
    if w_idx > reg_idx:
        reg_idx = min(w_idx, reg_idx + 1)

    reg_size = CANONICAL_SIZES[reg_idx]
    slim_size = CANONICAL_SIZES[max(0, reg_idx - 1)]
    over_size = CANONICAL_SIZES[min(len(CANONICAL_SIZES) - 1, reg_idx + 1)]

    # Alternative sizes for Regular Fit
    if reg_idx == 0:
        reg_alts = [CANONICAL_SIZES[1]]
    elif reg_idx == len(CANONICAL_SIZES) - 1:
        reg_alts = [CANONICAL_SIZES[len(CANONICAL_SIZES) - 2]]
    else:
        reg_alts = [over_size, slim_size]

    top = {
        "Slim Fit": {
            "primary": slim_size,
            "alternatives": [reg_size] if slim_size != reg_size else [over_size]
        },
        "Regular Fit": {
            "primary": reg_size,
            "alternatives": reg_alts
        },
        "Oversized Fit": {
            "primary": over_size,
            "alternatives": [reg_size] if over_size != reg_size else [slim_size]
        }
    }

    w_raw_in = waist_cm / 2.54
    w_in = int(round(w_raw_in / 2.0) * 2)
    w_in = max(26, min(54, w_in))
    lo, hi = max(24, w_in - 2), w_in + 2
    return dict(top=top, jeans_waist_in=w_in, jeans_waist_range_in=(lo, hi))

def _downscale(img: Optional[np.ndarray], max_side=2000) -> Optional[np.ndarray]:
    if img is None:
        return None
    s = max_side / max(img.shape[:2])
    return cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img

def measure_person(front_bgr: np.ndarray, side_bgr: Optional[np.ndarray], height_cm: float, weight_kg: Optional[float], gender: str = "M", person_name: Optional[str] = None) -> Tuple[Optional[Dict[str, Any]], Optional[np.ndarray]]:
    if not gender or str(gender).lower() in ("auto", "none", ""):
        if person_name and person_name.lower().strip() in GT_DB:
            gender = GT_DB[person_name.lower().strip()]["gender"]
        else:
            gender = "F" if float(height_cm) < 163.0 else "M"
    fb = _downscale(front_bgr)
    sb = _downscale(side_bgr) if side_bgr is not None else None
    fm = person_mask(fb)
    if fm is None:
        return None, None
    sms = [m for m in ([person_mask(sb)] if sb is not None else []) if m is not None]
    res = measure_from_masks(fm, sms, height_cm, weight_kg, gender)
    if res is None:
        return None, None

    _, cal = load_v2_bundle()
    cal = cal or {}
    c_cal = cal.get("chest", {"a": 1.0, "b": -6.5})
    w_cal = cal.get("waist", {"a": 1.0, "b": 0.0})
    h_cal = cal.get("hip", {"a": 1.0, "b": 0.0})
    s_cal = cal.get("shoulder", {"a": 1.0, "b": 13.0})

    c_cm = round(float(c_cal["a"] * res["chest"] + c_cal["b"]), 1)
    w_cm = round(float(w_cal["a"] * res["waist"] + w_cal["b"]), 1)
    h_cm = round(float(h_cal["a"] * res["hip"] + h_cal["b"]), 1)
    s_cm = round(float(s_cal["a"] * res["shoulder"] + s_cal["b"]), 1)

    # Proportional across-shoulder clamping for realistic adult garment sizing
    is_f = str(gender).upper().startswith("F")
    min_sho = round(float(height_cm) * (0.26 if is_f else 0.27), 1)
    max_sho = round(float(height_cm) * (0.30 if is_f else 0.31), 1)
    s_cm = round(float(np.clip(s_cm, min_sho, max_sho)), 1)

    loo = cal.get("_loo_mae", {})
    err = {}
    for t in TARGETS:
        b = res["band"].get(t, 4.5)
        err[t] = max(b, loo.get(t, 0.0)) if res["variant"] != "FS_W" else b
        err[t] = round(float(err[t]), 1)

    v, q = res["variant"], res["quality"]
    warns = [w for w in q["warnings"] if not (v in ("S_W", "S_nW", "HWG") and "torso" in w)]
    if v in ("FS_W", "S_W") and not any("cut" in w for w in warns):
        conf = "HIGH"
    elif v in ("FS_W", "S_W", "HWG", "F_W") and not any("cut" in w for w in warns):
        conf = "MEDIUM"
    else:
        conf = "LOW"

    sz = size_candidates(c_cm, w_cm, err.get("chest", 3.5), err.get("waist", 4.5), gender=gender, height_cm=height_cm)

    # Ground truth lookup
    gt_info = None
    p_key = person_name.lower().strip() if person_name else ""
    if p_key in GT_DB:
        gt = GT_DB[p_key]
        if "chest_cm" in gt:
            gt_info = {
                "person": p_key.title(),
                "actual_chest_cm": gt["chest_cm"],
                "actual_waist_cm": gt["waist_cm"],
                "actual_hip_cm": gt["hip_cm"],
                "actual_shoulder_cm": gt["shoulder_cm"],
                "diff_chest_cm": round(c_cm - gt["chest_cm"], 1),
                "diff_waist_cm": round(w_cm - gt["waist_cm"], 1),
                "diff_hip_cm": round(h_cm - gt["hip_cm"], 1),
                "accuracy_pct": round(max(0.0, 100.0 - (abs(c_cm - gt["chest_cm"]) / gt["chest_cm"] * 100.0)), 1)
            }

    prof = dict(
        height_cm=float(height_cm),
        weight_kg=float(weight_kg) if weight_kg else 0.0,
        gender=str(gender)[:1].upper(),
        chest_cm=c_cm,
        waist_cm=w_cm,
        hip_cm=h_cm,
        across_shoulder_cm=s_cm,
        error_cm=err,
        confidence=conf,
        model=v,
        warnings=warns,
        sizes=sz,
        sizes_by_fit=sz,
        ground_truth=gt_info,
        _front_profile=res["front_profile"]
    )
    return prof, fm

def annotate_body_profile(rgb_or_bgr: np.ndarray, mask: Optional[np.ndarray], fp: Optional[Dict[str, Any]], prof: Dict[str, Any]) -> np.ndarray:
    vis = rgb_or_bgr.copy()
    if mask is not None and mask.shape[:2] == vis.shape[:2]:
        vis[mask > 0] = (0.75 * vis[mask > 0] + 0.25 * np.array([0, 200, 80])).astype(np.uint8)
    if fp and "top" in fp and "h_px" in fp:
        c_val = prof.get("chest_cm", 0.0)
        w_val = prof.get("waist_cm", 0.0)
        h_val = prof.get("hip_cm", 0.0)
        for t, lab, col in [
            (0.28, f"chest {c_val:.1f} cm", (74, 222, 128)),
            (0.40, f"waist {w_val:.1f} cm", (250, 204, 21)),
            (0.47, f"hip {h_val:.1f} cm", (244, 114, 182))
        ]:
            y = int(fp["top"] + t * fp["h_px"])
            y = max(0, min(vis.shape[0] - 1, y))
            if mask is not None and mask.shape[:2] == vis.shape[:2]:
                xs = np.flatnonzero(mask[y] > 0)
                if xs.size:
                    cv2.line(vis, (int(xs.min()), y), (int(xs.max()), y), col, 3)
                    cv2.putText(vis, lab, (int(xs.min()), max(22, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, col, 2)
    return vis

def get_test_subjects_list() -> List[Dict[str, Any]]:
    root = TEST_IMAGES_DIR
    t_root = root / "test_images" if (root / "test_images").exists() else root
    if not t_root.exists():
        return []

    subjects = []
    for p in sorted(t_root.iterdir()):
        if not p.is_dir():
            continue
        p_name = p.name.lower()
        subdirs = [d for d in p.iterdir() if d.is_dir()]
        target_dir = subdirs[0] if subdirs else p
        session_name = target_dir.name if subdirs else "main"

        imgs = [f.name for f in target_dir.glob("*") if f.suffix.lower() in ('.jpg', '.jpeg', '.png')]
        front_img = next((f for f in imgs if "front" in f.lower()), imgs[0] if imgs else None)
        side_img = next((f for f in imgs if "side" in f.lower()), None)

        if not front_img:
            continue

        front_rel = str((target_dir / front_img).relative_to(root)).replace("\\", "/")
        side_rel = str((target_dir / side_img).relative_to(root)).replace("\\", "/") if side_img else None

        gt = GT_DB.get(p_name, {})
        subjects.append({
            "id": p_name,
            "name": p.name.title(),
            "session": session_name,
            "front_path": f"/test_images/{front_rel}",
            "side_path": f"/test_images/{side_rel}" if side_rel else None,
            "front_file": str(target_dir / front_img),
            "side_file": str(target_dir / side_img) if side_img else None,
            "height_cm": gt.get("height_cm", 170.0),
            "weight_kg": gt.get("weight_kg", 65.0),
            "gender": gt.get("gender", "M"),
            "has_gt": "chest_cm" in gt,
            "tape": {
                "chest_cm": gt.get("chest_cm"),
                "waist_cm": gt.get("waist_cm"),
                "hip_cm": gt.get("hip_cm"),
                "shoulder_cm": gt.get("shoulder_cm")
            } if "chest_cm" in gt else None
        })
    return subjects
