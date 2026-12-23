"""FitSense try-on worker: FASHN VTON v1.5 (fashn-ai/fashn-vton-1.5, Apache-2.0) behind a small HTTP API, for a free
Colab / Kaggle GPU (tryon_worker.ipynb embeds this file). Standard library + Pillow only, so the same file runs
locally with the stand-in engine for the app's tests.

ASYNCHRONOUS (6 Nov): no request lasts more than a moment, so the Cloudflare quick tunnel's ~100 s request limit
never cuts a slow image (fp32 on a T4) off.
    POST /tryon        Authorization: Bearer <token>
                       JSON {"person": "data:image/...", "garment_url": "https://..." | "garment": "data:image/...",
                       "category": "tops" | "bottoms" | "one-pieces", "garment_photo_type": "model" | "flat-lay",
                       "steps": 10-50 (default 12), "seed": 42, "dtype": "auto" | "fp16" | "fp32" (default auto),
                       "frame": "crop" (default) | "paste" | "off"  (see FRAMING below),
                       "segmentation_free": true (default) | false, "guidance_scale": 1.0-3.0 (default 1.5)}
                       (15 Nov: segmentation_free false = the model masks the person's own clothes in the garment's
                       area first; FASHN's model card: the maskless default can leave traces of the original garment
                       when going long -> short or bulky -> slim. Both are echoed in the job's status.)
                       -> 202 {"job": id, "boot": id, "position": n}   (400 bad input, 401 token, 503 queue full)
    GET  /tryon/<job>  -> {"state": "queued" | "running" | "done" | "error", "stage", "step", "steps", "position",
                       "elapsed", "eta", "precision", "boot"}; done: + "image" (JPEG data URL, quality 90), "seconds", "dtype",
                       "fallback" (null, or why float16 was redone in float32), "out_size",
                       "crop": {"frame", "box" [x0, y0, x1, y1] in the sent photo's pixels or null, "body", "size",
                       "source", "ms"};
                       error: + "kind" ("garment" | "oom" | "model" | "abandoned"), "error"
                       404 {"error": "unknown job", "boot"}: the worker restarted (or the result expired)
    GET  /health       -> {"ok", "model", "device", "dtype", "precision", "precisions", "fp16_off", "boot", "queue",
                       "busy", "served", "sec_per_step", "gpu", "weights", "compute", "usage"}
CORS is open (the shop's page calls the worker straight from the browser); the token protects it.

PRECISION (7 Nov; --dtype, and per request "dtype"): auto = bfloat16 on Ampere and newer; on older GPUs (T4: fp16
tensor cores) float16 under torch.autocast over float32 weights, with a NaN / Inf check after every step and a flat /
black picture check at the end: a bad float16 picture is redone in float32 automatically (2 in a row -> auto stays on
float32). fp16 = the same; fp32 = float32 only.

FRAMING (8 Nov): the model's frame is 576 x 864 (2:3) and the pipeline fits the whole photo into it, so the person
photo is first cropped around the body (the human parser's person pixels, hair and shoes included) + 8% of the body
height on every side, at 2:3, inside the photo, never cutting head or feet. "crop": the picture of that crop (the
default: the person fills the frame, no resampling, no seam); "paste": pasted back into the whole photo at the same
place with feathered edges; "off": the whole photo, as before. No crop when it would cover >= 90% of the photo.

Privacy: the person photo lives only in memory, for its job: dropped as soon as the picture is made (or the job
fails); a finished picture is kept at most 10 minutes for the shop to collect, then dropped. Nothing is written to disk
except the log, which has times, steps, errors and GPU memory, never an image.

    python worker.py --engine mock --token T [--port 8790] [--mock-seconds 110]   (local tests)
    python worker.py --engine fashn --weights-dir /content/weights --token T [--port 8000] [--dtype auto]
"""
import argparse
import base64
import io
import json
import queue
import secrets
import sys
import threading
import time
import traceback
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from PIL import Image

CATEGORIES = ("tops", "bottoms", "one-pieces")
MAX_BYTES = 12 * 1024 * 1024  # a request body larger than this is refused
MAX_QUEUE = 8
KEEP_DONE_S = 600  # a finished picture waits this long for the shop to collect it
ABANDON_S = 90  # a queued job nobody has asked about for this long is skipped (the shopper left)
DEFAULT_STEPS = 12  # T4 benchmark 7 Nov (fp16 autocast): 10 steps 26 s, 12 steps 26 s, 20 steps 44 s; fp32 88 / 110 / 183 s;
DEFAULT_GUIDANCE = 1.5  # FASHN VTON v1.5's own default (TryOnPipeline guidance_scale)
#                    no fp16 fallbacks, quality the same at 10 / 12 / 20 -> 12 (FASHN's README: 20 fast / 30 balanced / 50 quality)
UA = "Mozilla/5.0 (FitSense try-on worker)"
LOG_FILE = None


# ngrok's free plan (11 Nov): 20,000 HTTP requests and 1 GB of data a month. The worker counts what passes through it
# (requests and bytes both ways) per calendar month, in a small JSON file (on Drive when the notebook has it, so a
# restart keeps the count). Its own numbers: ngrok's dashboard is the reference.
FREE_REQUESTS = 20_000
FREE_BYTES = 1_000_000_000


class Usage:
    def __init__(self, path=None):
        self.path = path
        self.lock = threading.Lock()
        self.data = {"month": time.strftime("%Y-%m"), "requests": 0, "bytes_in": 0, "bytes_out": 0}
        self.saved = 0.0
        if path:
            try:
                d = json.loads(open(path, encoding="utf-8").read())
                if d.get("month") == self.data["month"]:
                    self.data.update({k: int(d.get(k, 0)) for k in ("requests", "bytes_in", "bytes_out")})
            except (OSError, ValueError):
                pass

    def add(self, bytes_in: int = 0, bytes_out: int = 0, request: bool = False):
        with self.lock:
            month = time.strftime("%Y-%m")
            if month != self.data["month"]:
                self.data = {"month": month, "requests": 0, "bytes_in": 0, "bytes_out": 0}
            self.data["requests"] += 1 if request else 0
            self.data["bytes_in"] += max(0, bytes_in)
            self.data["bytes_out"] += max(0, bytes_out)
            if self.path and time.time() - self.saved > 10:
                self._save()

    def _save(self):
        try:
            with open(self.path, "w", encoding="utf-8") as f:
                json.dump(self.data, f)
            self.saved = time.time()
        except OSError:
            pass

    def flush(self):
        with self.lock:
            if self.path:
                self._save()

    def summary(self) -> dict:
        with self.lock:
            d = dict(self.data)
        mb = (d["bytes_in"] + d["bytes_out"]) / 1e6
        return {**d, "mb": round(mb, 1), "requests_share": round(d["requests"] / FREE_REQUESTS, 4), "data_share": round(mb * 1e6 / FREE_BYTES, 4)}

    def text(self) -> str:
        s = self.summary()
        return (f"usage {s['month']}: {s['requests']:,} requests ({s['requests_share']:.1%} of ngrok's free 20,000), "
                f"{s['mb']:.0f} MB ({s['data_share']:.1%} of 1 GB)")


USAGE = Usage()


def log(msg: str):
    line = f"[worker] {time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    if LOG_FILE:
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(line + "\n")


class NonFinite(RuntimeError):
    """NaN / Inf in the model's output during a step (fp16 overflow): the picture would be black."""


PRECISIONS = {"auto": "auto", "fp16": "fp16", "float16": "fp16", "half": "fp16", "fp32": "fp32", "float32": "fp32", "bf16": "bf16", "bfloat16": "bf16"}
LABEL = {"fp16": "float16 (autocast)", "fp32": "float32", "bf16": "bfloat16"}


def bad_picture(img: Image.Image):
    """Why a finished picture is unusable (fp16 gone wrong), or None: flat (one colour) or all black."""
    g = img.convert("L")
    px = list(g.resize((64, 96)).getdata())
    if sum(px) / len(px) < 6:
        return "all-black picture"
    lo, hi = g.getextrema()
    if hi - lo < 8:
        return "flat picture"
    return None


class FashnEngine:
    """FASHN VTON v1.5, loaded once.
    dtype "auto": Ampere and newer -> bfloat16 (the library's own choice); older GPUs (T4) -> the weights in float32
    and the model run in float16 under torch.autocast (fp16 tensor cores; autocast keeps softmax / norms / reductions
    in float32), with an automatic float32 redo of a picture that comes out bad (NaN / Inf in a step, flat or black).
    "fp16": the same on any GPU. "fp32": float32 only (the slow, safe one; 9 s/step on a T4 on 6 Nov).
    The library itself picks bf16 whenever torch.cuda.is_bf16_supported(), which recent PyTorch also says on a T4
    (emulated bf16), so the weights are set explicitly."""

    name = "fashn-vton-1.5"

    def __init__(self, weights_dir: str, dtype: str = "auto"):
        import torch
        import fashn_vton.pipeline as fp
        from fashn_vton import TryOnPipeline

        self.torch = torch
        t0 = time.time()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.pipe = TryOnPipeline(weights_dir=weights_dir, device=self.device)
        cap = torch.cuda.get_device_capability() if self.device == "cuda" else (0, 0)
        mode = PRECISIONS.get(dtype, "auto")
        if mode == "bf16" or (mode == "auto" and cap[0] >= 8):
            weights, self.precisions, self.default = torch.bfloat16, ("bf16",), "bf16"
        else:  # float32 weights; fp16 = autocast over them (no second copy), fp32 = without
            weights, self.precisions = torch.float32, ("fp16", "fp32")
            self.default = "fp32" if mode == "fp32" or self.device != "cuda" else "fp16"
        if self.pipe.inference_dtype != weights:
            self.pipe.inference_dtype = weights
            self.pipe.tryon_model.to(dtype=weights)
        self.dtype = LABEL[self.default] + (", float32 fallback" if self.default == "fp16" else "")
        # step progress: the pipeline's sampling loop runs through tqdm (imported into fashn_vton.pipeline); count it
        self._progress = None
        orig = fp.tqdm

        def counting(it, *a, **k):
            total = k.get("total")
            for i, x in enumerate(orig(it, *a, **k)):
                if self._progress:
                    self._progress(i, total)
                yield x
            if self._progress:
                self._progress(total, total)

        fp.tqdm = counting
        # NaN / Inf check after every model call under fp16: a bad fp16 run stops at once instead of finishing
        self._check = False
        model = self.pipe.tryon_model
        fwd = model.forward_for_cfg

        def checked(*a, **k):
            pred = fwd(*a, **k)
            if self._check:
                for v in (pred.values() if isinstance(pred, dict) else [pred]):
                    if torch.is_tensor(v) and not bool(torch.isfinite(v).all()):
                        raise NonFinite("NaN / Inf in the model output")
            return pred

        model.forward_for_cfg = checked
        gpu = f"{torch.cuda.get_device_name()} compute {cap[0]}.{cap[1]}" if self.device == "cuda" else "no GPU"
        # 11 Nov: the library logs "Using dtype: bfloat16" while it loads (its own first choice); FitSense then sets the
        # weights to float32 and runs fp16 under autocast. Checked here, not assumed: a matmul under the same autocast,
        # and the model's weights after the switch.
        self.weights_dtype = str(next(self.pipe.tryon_model.parameters()).dtype).replace("torch.", "")
        if self.default == "fp16" and self.device == "cuda":
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                probe = torch.ones(8, 8, device="cuda") @ torch.ones(8, 8, device="cuda")
            self.compute_check = str(probe.dtype).replace("torch.", "")
        else:
            self.compute_check = "bfloat16" if self.default == "bf16" else "float32"
        note = " (autocast, float32 fallback). The library's own 'Using dtype: bfloat16' line above is its first choice, replaced here" \
            if self.default == "fp16" else ""
        log(f"{self.name} loaded on {self.device} ({gpu}) in {time.time() - t0:.0f} s: weights {self.weights_dtype}, computes in {self.compute_check}{note}")

    def resolve(self, want: str) -> str:
        p = PRECISIONS.get(want or "auto", "auto")
        return self.default if p == "auto" or p not in self.precisions else p

    def run(self, person, garment, category, photo_type, steps, seed, progress, precision="fp32", opts=None):
        import contextlib
        opts = opts or {}

        torch = self.torch
        if self.device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        self._progress = progress
        self._check = precision == "fp16"
        ctx = torch.autocast(device_type="cuda", dtype=torch.float16) if precision == "fp16" else contextlib.nullcontext()
        try:
            with ctx:
                out = self.pipe(person_image=person, garment_image=garment, category=category, garment_photo_type=photo_type,
                                num_samples=1, num_timesteps=steps, seed=seed,
                                segmentation_free=bool(opts.get("segmentation_free", True)),
                                guidance_scale=float(opts.get("guidance_scale", DEFAULT_GUIDANCE)))
        finally:
            self._progress = None
            self._check = False
        return out.images[0]

    def person_box(self, img: Image.Image):
        """The person's box from the pipeline's own human parser (every label but background: hair, face, body,
        clothes, shoes), on a copy at most 864 px, in the photo's pixels. (None, "parser: no person") if none."""
        import numpy as np

        try:
            from fashn_human_parser import LABELS_TO_IDS
            bg = LABELS_TO_IDS.get("background", 0)
        except Exception:  # noqa: BLE001
            bg = 0
        k = min(1.0, 864 / max(img.size))
        small = img.resize((round(img.width * k), round(img.height * k)), Image.BILINEAR) if k < 1 else img
        seg = np.asarray(self.pipe.hp_model.predict(np.array(small.convert("RGB"))))
        if seg.ndim == 3:
            seg = seg[0] if seg.shape[0] == 1 else seg.argmax(0)
        mask = Image.fromarray(((seg != bg) * 255).astype("uint8"), "L")
        if mask.size != small.size:
            mask = mask.resize(small.size, Image.NEAREST)
        bb = body_box_from_mask(mask)
        if not bb:
            return None, "parser: no person"
        return (round(bb[0] / k), round(bb[1] / k), min(img.width, round(bb[2] / k)), min(img.height, round(bb[3] / k))), "parser"

    def memory(self):
        if self.device != "cuda":
            return None
        t = self.torch.cuda
        return {"peak_gb": round(t.max_memory_allocated() / 1e9, 1), "now_gb": round(t.memory_allocated() / 1e9, 1),
                "total_gb": round(t.get_device_properties(0).total_memory / 1e9, 1)}

    def after_oom(self):
        if self.device == "cuda":
            self.torch.cuda.empty_cache()


class MockEngine:
    """Local tests only: the garment pasted over the torso of the person photo, marked MOCK. No model.
    `seconds`: how long one fp32 image takes (fp16: a third of it), spread over the steps, with progress.
    `fail`: "oom" / "crash" makes the next image fail. `bad_fp16`: "nan" (NaN at step 3) / "black" / "flat" makes
    fp16 pictures bad, to test the float32 fallback."""

    name = "mock (local tests)"
    device = "cpu"

    def __init__(self, seconds: float = 0.3, dtype: str = "auto"):
        self.seconds = seconds
        self.fail = None
        self.bad_fp16 = None
        self.precisions = ("fp16", "fp32")
        self.default = "fp32" if PRECISIONS.get(dtype) == "fp32" else "fp16"
        self.dtype = "mock " + LABEL[self.default]
        self.weights_dtype = "float32"
        self.compute_check = "float16" if self.default == "fp16" else "float32"

    def resolve(self, want: str) -> str:
        p = PRECISIONS.get(want or "auto", "auto")
        return self.default if p == "auto" or p not in self.precisions else p

    def run(self, person, garment, category, photo_type, steps, seed, progress, precision="fp32", opts=None):
        from PIL import ImageDraw
        opts = opts or {}

        total = self.seconds / 3 if precision == "fp16" else self.seconds
        prep = min(1.5, total * 0.3)
        time.sleep(prep)  # "preparing": pose + parsing in the real model
        for i in range(steps):
            progress(i, steps)
            if precision == "fp16" and self.bad_fp16 == "nan" and i == 3:
                raise NonFinite("NaN / Inf in the model output (mock)")
            time.sleep(max(0.0, total - prep) / steps)
        progress(steps, steps)
        fail, self.fail = self.fail, None
        if fail == "oom":
            raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB (mock)")
        if fail == "crash":
            raise ValueError("mock failure")
        if precision == "fp16" and self.bad_fp16 in ("black", "flat"):
            return Image.new("RGB", person.size, (0, 0, 0) if self.bad_fp16 == "black" else (128, 128, 128))
        img = person.convert("RGB").copy()
        w, h = img.size
        top = {"tops": 0.18, "bottoms": 0.48, "one-pieces": 0.18}[category]
        g = garment.convert("RGB")
        g.thumbnail((int(w * 0.5), int(h * 0.45)))
        img.paste(g, ((w - g.width) // 2, int(h * top)))
        ImageDraw.Draw(img).text((10, 10), f"MOCK {category} {steps} steps {precision} "
                                            f"segfree={bool(opts.get('segmentation_free', True))} g={opts.get('guidance_scale', DEFAULT_GUIDANCE)}", fill=(255, 0, 0))
        return img

    def person_box(self, img: Image.Image):
        """Local tests: the person = pixels clearly different from the photo's border colour (a plain wall)."""
        from PIL import ImageChops

        rgb = img.convert("RGB")
        w, h = rgb.size
        border = [rgb.getpixel((x, y)) for x in range(0, w, max(1, w // 40)) for y in (0, h - 1)]
        border += [rgb.getpixel((x, y)) for y in range(0, h, max(1, h // 40)) for x in (0, w - 1)]
        bg = tuple(sorted(c[i] for c in border)[len(border) // 2] for i in range(3))
        diff = ImageChops.difference(rgb, Image.new("RGB", rgb.size, bg)).convert("L").point(lambda v: 255 if v > 30 else 0)
        bb = body_box_from_mask(diff)
        return (bb, "outline (mock)") if bb else (None, "outline (mock): no person")

    def memory(self):
        return None

    def after_oom(self):
        pass


# --- framing the person (8 Nov) ----------------------------------------------------------------------------------
# The model works in a 576 x 864 frame (w:h = 2:3); the pipeline fits the WHOLE person photo into it and pads the rest,
# so in a landscape laptop photo the person is small. Before the model, the photo is cropped around the body (the
# human parser's person pixels, hair and shoes included) + MARGIN of the body height on every side, widened or
# heightened to the model's 2:3 and kept inside the photo (never cutting the head or the feet). frame "crop" (default)
# returns the try-on of that crop; "paste" pastes it back into the whole photo at the same place (feathered edges);
# "off" sends the photo as it is.
MODEL_ASPECT = 576 / 864  # width / height of the model's frame
MARGIN = 0.08
FRAMES = ("crop", "paste", "off")


def body_box_from_mask(mask: Image.Image):
    """The person's box from a mask (L, person > 0), ignoring specks: a small median filter on a <= 512 px copy."""
    from PIL import ImageFilter

    k = min(1.0, 512 / max(mask.size))
    small = mask.resize((max(1, round(mask.width * k)), max(1, round(mask.height * k))), Image.NEAREST) if k < 1 else mask
    small = small.point(lambda v: 255 if v > 0 else 0).filter(ImageFilter.MedianFilter(5))
    bb = small.getbbox()
    if not bb:
        return None
    return (round(bb[0] / k), round(bb[1] / k), min(mask.width, round(bb[2] / k)), min(mask.height, round(bb[3] / k)))


def frame_box(body, size, margin=MARGIN, aspect=MODEL_ASPECT):
    """The crop around a body box: + margin x body height on every side, then the model's aspect (grown, never
    shrunk), moved inside the photo; when the photo is too small in one direction, the whole of that direction (the
    pipeline pads the rest). Always contains the body box (head and feet)."""
    W, H = size
    x0, y0, x1, y1 = body
    m = margin * (y1 - y0)
    x0, y0, x1, y1 = x0 - m, y0 - m, x1 + m, y1 + m
    w, h = x1 - x0, y1 - y0
    if w / h < aspect:
        w = h * aspect
    else:
        h = w / aspect
    cx, cy = (body[0] + body[2]) / 2, (body[1] + body[3]) / 2
    w, h = min(w, W), min(h, H)
    x0 = min(max(cx - w / 2, 0), W - w)
    y0 = min(max(cy - h / 2, 0), H - h)
    box = (int(round(x0)), int(round(y0)), int(round(x0 + w)), int(round(y0 + h)))
    # rounding must not cut the body
    return (min(box[0], body[0]), min(box[1], body[1]), max(box[2], body[2]), max(box[3], body[3]))


def paste_back(original: Image.Image, result: Image.Image, box, feather=0.04) -> Image.Image:
    """The try-on of the crop pasted into the whole photo at the same place; the edges inside the photo fade over
    `feather` of the crop size, so there is no hard seam (edges on the photo's border stay sharp)."""
    from PIL import ImageDraw

    w, h = box[2] - box[0], box[3] - box[1]
    res = result.convert("RGB").resize((w, h), Image.LANCZOS)
    mask = Image.new("L", (w, h), 255)
    d = ImageDraw.Draw(mask)
    f = max(1, int(round(feather * min(w, h))))
    edges = {"l": box[0] > 0, "t": box[1] > 0, "r": box[2] < original.width, "b": box[3] < original.height}
    for i in range(f):
        a = int(255 * (i + 1) / (f + 1))
        if edges["l"]:
            d.line([(i, 0), (i, h - 1)], fill=a)
        if edges["r"]:
            d.line([(w - 1 - i, 0), (w - 1 - i, h - 1)], fill=a)
        if edges["t"]:
            d.line([(0, i), (w - 1, i)], fill=a)
        if edges["b"]:
            d.line([(0, h - 1 - i), (w - 1, h - 1 - i)], fill=a)
    # a corner pixel takes the smaller of its two ramps
    if f > 1:
        import itertools

        for i, j in itertools.product(range(f), range(f)):
            a = int(255 * (min(i, j) + 1) / (f + 1))
            for (cx, cy, on) in ((i, j, edges["l"] and edges["t"]), (w - 1 - i, j, edges["r"] and edges["t"]),
                                 (i, h - 1 - j, edges["l"] and edges["b"]), (w - 1 - i, h - 1 - j, edges["r"] and edges["b"])):
                if on:
                    mask.putpixel((cx, cy), min(mask.getpixel((cx, cy)), a))
    out = original.convert("RGB").copy()
    out.paste(res, box[:2], mask)
    return out


def frame_person(engine, person: Image.Image, frame: str):
    """(the image for the model, info): the crop around the person, or the photo itself (frame off, no person found,
    or a crop that would be (almost) the whole photo)."""
    t0 = time.time()
    info = {"frame": frame, "box": None, "body": None, "size": list(person.size), "source": None, "ms": 0}
    if frame == "off":
        return person, info
    body, source = engine.person_box(person)
    info["source"] = source
    if body:
        box = frame_box(body, person.size)
        info["body"] = list(body)
        area = (box[2] - box[0]) * (box[3] - box[1]) / (person.width * person.height)
        if area < 0.9:
            info["box"] = list(box)
    info["ms"] = round((time.time() - t0) * 1000)
    return (person.crop(tuple(info["box"])) if info["box"] else person), info


def data_url_to_image(s, what="person") -> Image.Image:
    if not isinstance(s, str) or not s.startswith("data:image/") or "," not in s:
        raise ValueError(f"{what} must be a data:image/... URL")
    return Image.open(io.BytesIO(base64.b64decode(s.split(",", 1)[1]))).convert("RGB")


def fetch_image(url: str) -> Image.Image:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=30) as r:
        return Image.open(io.BytesIO(r.read(MAX_BYTES))).convert("RGB")


def is_oom(e: BaseException) -> bool:
    return type(e).__name__ == "OutOfMemoryError" or "out of memory" in str(e).lower()


class Jobs:
    """The queue and the one GPU thread: one image at a time, in order."""

    def __init__(self, engine):
        self.engine = engine
        self.boot = secrets.token_hex(4)  # new on every start: the shop sees a restart as an unknown job + new boot
        self.jobs = {}
        self.order = []  # queued job ids, in order
        self.lock = threading.Lock()
        self.q = queue.Queue()
        self.served = 0
        self.busy = None
        self.pace = {}  # precision -> seconds per step of the last images (for the ETA)
        self.fallbacks_in_a_row = 0
        self.fp16_off = False  # after 2 fp16 fallbacks in a row, "auto" uses float32 (saves the wasted fp16 try)
        threading.Thread(target=self._loop, daemon=True).start()

    def sec_per_step(self, precision=None):
        p = self.pace.get(precision or self.auto_precision(), [])
        return round(sum(p) / len(p), 2) if p else None

    def auto_precision(self):
        p = self.engine.resolve("auto")
        return "fp32" if p == "fp16" and self.fp16_off else p

    def submit(self, person, garment_url, garment, category, photo_type, steps, seed, dtype="auto", frame="crop",
               segmentation_free=True, guidance_scale=None):
        want = PRECISIONS.get(dtype or "auto", "auto")
        precision = self.auto_precision() if want == "auto" else self.engine.resolve(want)
        with self.lock:
            self._sweep()
            if len(self.order) >= MAX_QUEUE:
                return None
            jid = secrets.token_hex(6)
            self.jobs[jid] = {"state": "queued", "stage": "waiting for the GPU", "step": 0, "steps": steps, "created": time.time(),
                              "polled": time.time(), "category": category, "precision": precision, "frame": frame,
                              "segmentation_free": bool(segmentation_free),
                              "guidance_scale": float(DEFAULT_GUIDANCE if guidance_scale is None else guidance_scale),
                              "_in": (person, garment_url, garment, photo_type, seed)}
            self.order.append(jid)
            pos = len(self.order) - 1 + (1 if self.busy else 0)
        self.q.put(jid)
        log(f"job {jid} queued: {category}, {steps} steps, {precision}, segmentation_free {bool(segmentation_free)}"
            + (f", guidance {guidance_scale}" if guidance_scale is not None else "") + (f" ({pos} ahead)" if pos else ""))
        return jid, pos

    def status(self, jid):
        with self.lock:
            j = self.jobs.get(jid)
            if not j:
                return None
            j["polled"] = time.time()
            out = {k: v for k, v in j.items() if not k.startswith("_") and k not in ("polled", "created")}
            now = time.time()
            if j["state"] == "queued":
                out["position"] = self.order.index(jid) + (1 if self.busy else 0) if jid in self.order else 0
            out["elapsed"] = round(now - j.get("started", j["created"]), 1)
            sps = j.get("sps") or self.sec_per_step(j.get("precision"))
            if j["state"] == "running" and sps and j["step"]:
                out["eta"] = round((j["steps"] - j["step"]) * sps)
            out["boot"] = self.boot
            return out

    def _sweep(self):
        now = time.time()
        for jid in [k for k, j in self.jobs.items() if j["state"] in ("done", "error") and now - j.get("ended", now) > KEEP_DONE_S]:
            del self.jobs[jid]

    def _loop(self):
        while True:
            jid = self.q.get()
            with self.lock:
                j = self.jobs.get(jid)
                if jid in self.order:
                    self.order.remove(jid)
                if not j:
                    continue
                if time.time() - j["polled"] > ABANDON_S:  # nobody is waiting for it any more
                    j.update(state="error", kind="abandoned", error="nobody asked for this picture any more", ended=time.time())
                    j.pop("_in", None)
                    log(f"job {jid} skipped: abandoned")
                    continue
                person, garment_url, garment, photo_type, seed = j.pop("_in")
                j.update(state="running", stage="fetching the garment photo", started=time.time())
                self.busy = jid
            self._run(jid, j, person, garment_url, garment, photo_type, seed)
            del person, garment  # the customer's photo goes with its job
            with self.lock:
                self.busy = None

    def _run(self, jid, j, person, garment_url, garment, photo_type, seed):
        t0 = time.time()
        try:
            if garment is None:
                try:
                    garment = fetch_image(garment_url)
                except Exception as e:  # noqa: BLE001
                    raise _Garment(f"{type(e).__name__}: {e}") from None
            # frame the person (8 Nov): the crop around the body for the model's 576 x 864 frame
            j["stage"] = "finding you in the photo"
            try:
                model_in, crop = frame_person(self.engine, person, j.get("frame", "crop"))
            except Exception as e:  # noqa: BLE001  (no crop is better than no picture)
                model_in, crop = person, {"frame": j.get("frame"), "box": None, "body": None, "size": list(person.size), "source": f"failed: {type(e).__name__}", "ms": 0}
            log(f"job {jid} frame {crop['frame']}: " + (f"crop {crop['box']} of {crop['size'][0]}x{crop['size'][1]} (body {crop['body']}, {crop['source']}, {crop['ms']} ms)"
                                                       if crop["box"] else f"whole photo ({crop['source'] or 'frame off'})"))
            precision = j["precision"]
            fallback = None
            while True:
                out, first = self._attempt(j, model_in, garment, photo_type, seed, precision, redo=fallback is not None)
                why = None
                if isinstance(out, NonFinite):
                    why = "NaN / Inf during sampling"
                elif precision == "fp16":
                    why = bad_picture(out)
                elif bad_picture(out):  # float32 / bf16 bad too: not a precision problem
                    raise RuntimeError(f"the model returned an unusable picture ({bad_picture(out)})")
                if not why:
                    break
                if precision != "fp16" or "fp32" not in self.engine.precisions:
                    raise RuntimeError(f"the model returned an unusable picture ({why})")
                # fp16 went wrong: the same picture again in float32
                fallback = f"float16 gave a bad picture ({why}), redone in float32"
                log(f"job {jid} {fallback}")
                self.fallbacks_in_a_row += 1
                if self.fallbacks_in_a_row >= 2 and not self.fp16_off:
                    self.fp16_off = True
                    log("float16 failed twice in a row: 'auto' uses float32 from now on (restart the worker to try float16 again)")
                precision = "fp32"
                j.update(step=0, sps=None)
            if j["precision"] == "fp16" and not fallback:
                self.fallbacks_in_a_row = 0
            if crop["box"] and crop["frame"] == "paste":
                out = paste_back(person, out, crop["box"])
            del model_in
            buf = io.BytesIO()
            out.convert("RGB").save(buf, format="JPEG", quality=90)  # 11 Nov: JPEG ~90 (a PNG is several times the data)
            secs = time.time() - t0
            sampling = time.time() - first.get("t", t0)
            sps = sampling / max(1, j["steps"])
            self.pace[precision] = (self.pace.get(precision, []) + [sps])[-5:]
            self.served += 1
            mem = self.engine.memory()
            with self.lock:
                j.update(state="done", stage="done", step=j["steps"], seconds=round(secs, 1), dtype=LABEL.get(precision, precision),
                         precision=precision, fallback=fallback, ended=time.time(), crop=crop, out_size=list(out.size),
                         image="data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode())
            log(f"job {jid} done: {j['category']}, {j['steps']} steps, {LABEL.get(precision, precision)}{' (after fallback)' if fallback else ''}, "
                f"{secs:.1f} s (sampling {sampling:.1f} s = {sps:.2f} s/step), "
                f"person {person.width}x{person.height}" + (f" -> crop {crop['box'][2] - crop['box'][0]}x{crop['box'][3] - crop['box'][1]}" if crop["box"] else "")
                + f", out {out.width}x{out.height}, garment {garment.width}x{garment.height}" + (f", {gpu_text(mem)}" if mem else ""))
            log(USAGE.text())
            USAGE.flush()
        except _Garment as e:
            self._fail(jid, j, "garment", f"the garment image could not be fetched ({e})", t0)
        except Exception as e:  # noqa: BLE001
            if is_oom(e):
                self.engine.after_oom()
                self._fail(jid, j, "oom", "the GPU ran out of memory", t0, e)
            else:
                self._fail(jid, j, "model", f"the model failed: {type(e).__name__}: {e}", t0, e)

    def _attempt(self, j, person, garment, photo_type, seed, precision, redo=False):
        """One run of the model; a NaN / Inf stop comes back as the NonFinite exception (the caller falls back).
        Stages: "preparing (...)" -> "dressing"; the float32 redo: "preparing again in float32 (...)" -> "dressing in
        float32 (redo)" (the shop shows the steps for every stage that starts with "dressing")."""
        j["stage"] = "preparing again in float32 (the float16 picture was bad)" if redo else "preparing (pose and body parts)"
        first = {}

        def progress(i, total):
            if i == 0 and "t" not in first:
                first["t"] = time.time()
                j["stage"] = "dressing in float32 (redo)" if redo else "dressing"
            j["step"], j["steps"] = i, total or j["steps"]
            if i and "t" in first:
                j["sps"] = round((time.time() - first["t"]) / i, 2)

        try:
            return self.engine.run(person, garment, j["category"], photo_type, j["steps"], seed, progress, precision,
                                   {"segmentation_free": j["segmentation_free"], "guidance_scale": j["guidance_scale"]}), first
        except NonFinite as e:
            return e, first

    def _fail(self, jid, j, kind, msg, t0, exc=None):
        mem = self.engine.memory()
        with self.lock:
            j.update(state="error", kind=kind, error=msg, ended=time.time())
        log(f"job {jid} FAILED after {time.time() - t0:.1f} s [{kind}]: {msg}" + (f", {gpu_text(mem)}" if mem else ""))
        if exc is not None and kind == "model":
            log("".join(traceback.format_exception_only(type(exc), exc)).strip())


class _Garment(Exception):
    pass


def gpu_text(m):
    return f"GPU memory peak {m['peak_gb']} / {m['total_gb']} GB (now {m['now_gb']} GB)"


def make_handler(jobs: Jobs, token: str):
    engine = jobs.engine

    class H(BaseHTTPRequestHandler):
        def _send(self, code: int, body: dict):
            data = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self._cors()
            self.end_headers()
            self.wfile.write(data)
            USAGE.add(bytes_out=len(data))

        def _cors(self):
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            # ngrok-skip-browser-warning: the shop sends it so ngrok's free plan answers the API, not its warning page
            self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type, ngrok-skip-browser-warning")

        def _authorised(self) -> bool:
            return secrets.compare_digest(self.headers.get("Authorization", ""), f"Bearer {token}")

        def do_OPTIONS(self):
            USAGE.add(request=True)
            self.send_response(204)
            self._cors()
            self.end_headers()

        def do_GET(self):
            USAGE.add(request=True)
            path = self.path.split("?")[0]
            if not self._authorised():
                return self._send(401, {"error": "wrong or missing token"})
            if path == "/health":
                return self._send(200, {"ok": True, "model": engine.name, "device": engine.device, "dtype": engine.dtype, "boot": jobs.boot,
                                        "queue": len(jobs.order), "busy": jobs.busy is not None, "served": jobs.served,
                                        "sec_per_step": jobs.sec_per_step(), "precision": jobs.auto_precision(), "precisions": list(engine.precisions),
                                        "fp16_off": jobs.fp16_off, "gpu": engine.memory(),
                                        "weights": getattr(engine, "weights_dtype", None), "compute": getattr(engine, "compute_check", None), "usage": USAGE.summary()})
            if path.startswith("/tryon/"):
                st = jobs.status(path[len("/tryon/"):])
                return self._send(200, st) if st else self._send(404, {"error": "unknown job", "boot": jobs.boot})
            self._send(404, {"error": "not found"})

        def do_POST(self):
            USAGE.add(request=True, bytes_in=int(self.headers.get("Content-Length") or 0))
            # read the body BEFORE any refusal: answering while the photo is still being uploaded resets the
            # connection, and the browser then reports a network error ("offline") instead of e.g. "wrong token"
            n = int(self.headers.get("Content-Length") or 0)
            if n > MAX_BYTES:
                self.close_connection = True
                return self._send(400, {"error": "empty or too large request"})
            raw = self.rfile.read(n) if n > 0 else b""
            if self.path.split("?")[0] != "/tryon":
                return self._send(404, {"error": "not found"})
            if not self._authorised():
                return self._send(401, {"error": "wrong or missing token"})
            if not raw:
                return self._send(400, {"error": "empty or too large request"})
            try:
                req = json.loads(raw)
                category = req.get("category")
                if category not in CATEGORIES:
                    return self._send(400, {"error": f"category must be one of {', '.join(CATEGORIES)}"})
                photo_type = req.get("garment_photo_type", "model")
                if photo_type not in ("model", "flat-lay"):
                    return self._send(400, {"error": "garment_photo_type must be model or flat-lay"})
                frame = req.get("frame", "crop")
                if frame not in FRAMES:
                    return self._send(400, {"error": "frame must be crop, paste or off"})
                steps = max(10, min(50, int(req.get("steps", DEFAULT_STEPS))))
                seed = int(req.get("seed", 42))
                seg_free = req.get("segmentation_free", True)
                if not isinstance(seg_free, bool):
                    return self._send(400, {"error": "segmentation_free must be true or false"})
                guidance = req.get("guidance_scale")
                if guidance is not None:
                    guidance = float(guidance)
                    if not 1.0 <= guidance <= 3.0:
                        return self._send(400, {"error": "guidance_scale must be between 1.0 and 3.0"})
                person = data_url_to_image(req.get("person"))
                garment_url, garment = req.get("garment_url"), None
                if req.get("garment"):
                    garment = data_url_to_image(req["garment"], "garment")
                elif not isinstance(garment_url, str) or not garment_url.startswith(("http://", "https://")):
                    return self._send(400, {"error": "garment_url must be an http(s) URL"})
            except (ValueError, TypeError, json.JSONDecodeError, OSError) as e:
                return self._send(400, {"error": f"bad request: {e}"})
            got = jobs.submit(person, garment_url, garment, category, photo_type, steps, seed, str(req.get("dtype") or "auto"), frame,
                              seg_free, guidance)
            if not got:
                return self._send(503, {"error": "the queue is full: try again in a minute"})
            self._send(202, {"job": got[0], "boot": jobs.boot, "position": got[1]})

        def log_message(self, *a):
            pass  # no request log with URLs; the job lines are the log

    return H


def make_server(engine, token: str, port: int, host: str = "0.0.0.0"):
    jobs = Jobs(engine)
    srv = ThreadingHTTPServer((host, port), make_handler(jobs, token))
    srv.jobs = jobs
    return srv


def serve(engine: str = "mock", token: str = "", port: int = 8000, weights_dir: str = "./weights", background: bool = False,
          dtype: str = "auto", mock_seconds: float = 0.3, log_file: str | None = None, usage_file: str | None = None):
    global LOG_FILE, USAGE
    if not token:
        raise SystemExit("give a --token")
    LOG_FILE = log_file
    USAGE = Usage(usage_file)
    eng = FashnEngine(weights_dir, dtype) if engine == "fashn" else MockEngine(mock_seconds, dtype)
    srv = make_server(eng, token, port)
    log(f"{eng.name} listening on port {port} (boot {srv.jobs.boot}); {USAGE.text()}")
    if background:
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        return srv
    srv.serve_forever()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", choices=["fashn", "mock"], default="mock")
    ap.add_argument("--token", required=True)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--weights-dir", default="./weights")
    ap.add_argument("--dtype", choices=sorted(PRECISIONS), default="auto")
    ap.add_argument("--mock-seconds", type=float, default=0.3)
    ap.add_argument("--log-file")
    ap.add_argument("--usage-file")
    a = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)
    serve(a.engine, a.token, a.port, a.weights_dir, dtype=a.dtype, mock_seconds=a.mock_seconds, log_file=a.log_file, usage_file=a.usage_file)
