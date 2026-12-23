# Virtual Try-On Setup & Architecture

FitSense AI uses **FASHN VTON v1.5** (`fashn-ai/fashn-vton-1.5`, **Apache-2.0**) for virtual try-on. This document describes **only** the try-on components present in this repository (`tryon_worker/worker.py`, `tryon_worker/tryon_worker.ipynb`, `final/static/fitsense_tryon/tryon.js`, and `/api/tryon/*` in `final/app.py`).

## How It Works (Two Paths)

### 1. Primary Path — Your Own Free Colab / Kaggle T4 GPU Worker
- Runs **`tryon_worker/tryon_worker.ipynb`** (which embeds `tryon_worker/worker.py`) on a free Google Colab or Kaggle T4 GPU.
- Exposed temporarily via a **Cloudflare quick tunnel** (`trycloudflare.com`, or optional ngrok tunnel in step 5).
- Connected to the local Flask app via `.env` variables:
  - `TRYON_WORKER_URL` — temporary tunnel URL printed by notebook step 5
  - `TRYON_WORKER_TOKEN` — secret token matching `MY_TOKEN` in notebook step 0 (**leave empty in git; keep private**)

### 2. Fallback Path — Free Hugging Face Space (No Worker Configured)
- When `TRYON_WORKER_URL` is not set, `/api/tryon/proxy/<path:sub>` falls back to calling `fashn-ai/fashn-vton-1.5` via **`gradio_client`** (requires internet; subject to Hugging Face ZeroGPU daily quotas and queue waits).
- Can be toggled with `FITSENSE_FREE_TRYON` (default `1`) and `FREE_TRYON_SPACES`.

### 3. Hosted Live Demo (`deploy/modal_site.py`)
As confirmed in `deploy/modal_site.py` (module docstring), the hosted live demo on Modal runs the Flask app on CPU and calls the **fallback free engine** in `final/app.py` — **FASHN VTON v1.5 on Hugging Face Space (`fashn-ai/fashn-vton-1.5`) via `gradio_client`**.

*(Legacy VITON-HD checkpoints and runner are not included in this repository.)*

## Worker Design (Verified in `tryon_worker/worker.py`)

- **Asynchronous job + polling:** `POST /tryon` returns `202 {"job": id, "boot": id, "position": n}` immediately; the client polls `GET /tryon/<job>`. This avoids Cloudflare quick tunnel's ~100 s single-request timeout.
- **Bearer authentication:** Requests to `/tryon` require `Authorization: Bearer <token>`.
- **Precision & safety fallback (`FashnEngine`):** Uses `bfloat16` on Ampere+ GPUs and `float16` via `torch.autocast` over `float32` weights on older GPUs (T4). Checks for `NaN`/`Inf` after every sampling step and checks for all-black/flat images at the end; a failed `fp16` picture is automatically redone in `float32`. Two consecutive fallbacks switch `auto` mode to `float32` until restart.
- **Person crop:** Crops around the person detected by `fashn_human_parser` (`+8%` margin, 2:3 aspect ratio matching the model's `576×864` frame, skipped when the person already fills `>= 90%` of the frame). Supports `frame="crop"` (default), `"paste"`, or `"off"`.
- **In-memory privacy:** Person and garment images live **only in memory** for the job (`del person, garment` after completion). Completed output images are kept in memory at most `600 s` (`KEEP_DONE_S`) for client collection, then swept. Nothing is written to disk except numeric logs (timings, steps, errors, GPU memory — never images).
- **Default parameters:** `steps=12` (range `10–50`), `guidance_scale=1.5`, `segmentation_free=True`, `MAX_QUEUE=8`, `MAX_BYTES=12 MB`.

## Running the Worker on Google Colab (Based on `tryon_worker/tryon_worker.ipynb`)

1. Open [Google Colab](https://colab.research.google.com) → **File → Upload notebook** → `tryon_worker/tryon_worker.ipynb`.
2. **Runtime → Change runtime type → T4 GPU → Save.**
3. In **Step 0 (`Your settings`)**, set `MY_TOKEN` to a strong random string (16+ characters). It is **empty** in the repo. Leave `USE_DRIVE = True` if you want Colab to cache the ~2 GB weights in Drive.
4. Click **Runtime → Run all**:
   - **Step 1:** Checks GPU availability.
   - **Step 2:** Installs `fashn-vton-1.5` and downloads ~2 GB weights (cached across sessions when Drive is enabled).
   - **Steps 3–4:** Writes `/content/worker.py`, loads the model, and starts the local HTTP server (`DTYPE = "auto"`).
   - **Step 5:** Starts the Cloudflare quick tunnel (or ngrok if configured) and prints the temporary HTTPS URL.
   - **Step 5b / 6:** Connects to the app and verifies `/health` through the tunnel.
   - **Steps 6b–6c (optional):** Speed/quality and crop tests (`RUN_TESTS = True`).
   - **Step 7 (optional):** Tails `/content/worker.log`.
5. Put the tunnel URL and token in your local `.env` (`TRYON_WORKER_URL`, `TRYON_WORKER_TOKEN`) or enter them in **Settings → Try-on** (`/settings/try-on`).
6. Kaggle T4 works similarly (without Drive weight caching; link changes on every restart).

## Speed Benchmarks (Author-Reported)

*Measured by the authors on a free Colab T4 — source: project try-on guide, 5 Nov 2026. **Not independently re-run during this audit.***

| Setting | Time per Picture |
|---|---:|
| `float32`, 30 steps | 276 s |
| `float32`, 20 steps | 183 s |
| `float16` (autocast), 20 steps | 44 s |
| `float16` (autocast), 12 steps (default) | 26 s (~30 s in app with crop) |

## Note on Demo / Helper Files
- `tryon_worker/tryon_demo.py` is included in this repository.
- Demo assets folder (`final/static/tryon_demo/`) is gitignored and not included in the repository.
