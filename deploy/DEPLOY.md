# FitSense AI on the internet (free, works with the laptop switched off)

**Live link:** `https://<your-modal-username>--fitsense-ai-web.us-east.modal.run`

* Website + every CPU AI model run on **Modal** (`deploy/modal_site.py`), free monthly credit, no card.
  It sleeps 10 minutes after the last visitor and wakes in ~20 s on the next visit.
* Virtual try-on: FASHN VTON v1.5 on FASHN's official Hugging Face Space (free ZeroGPU), called by the server.
* Update after changing code (from the project folder):
  ```powershell
  python -m modal deploy deploy/modal_site.py
  ```
* Hugging Face Docker Spaces now need a paid PRO plan, so the Space route below is kept only for reference.

---

# FitSense AI on the internet (works with the laptop switched off)

```
customer's phone ──https──▶  Hugging Face Space  (website + body scan + size models, CPU, free)
                                     │  /api/tryon/proxy
                                     ▼
                 FASHN's official Space fashn-ai/fashn-vton-1.5 (FASHN VTON v1.5, Hugging Face's free ZeroGPU)
                 (optional instead: your own worker on Modal, needs a card on file)
```

* **Website**: `https://<your-hf-username>-fitsense-ai.hf.space`, one link for Android, iPhone, tablet and desktop.
  Installable: Android shows **Install app**; on iPhone use **Share → Add to Home Screen**.
* **All AI runs in the cloud**: MediaPipe pose, YOLO (DeepFashion2 + YOLOv8), the size ensemble, BodyM, VITON-HD
  on the Space; the FASHN try-on on Modal. Nothing needs the laptop, Kaggle, Colab, ngrok or a QR code.
* **Costs**: nothing. The Space is free (2 CPU, 16 GB RAM) and the try-on uses Hugging Face's free ZeroGPU
  (about 30 s a picture). Free GPU time has a daily limit per visitor; when it is used up the page says to try later.

## One-time setup (about 30 minutes, most of it waiting)

### 1. (Optional, needs a card) your own GPU try-on worker on Modal
Skip this: the free engine is used when no worker is set.

1. Create an account at https://modal.com (sign in with GitHub or Google).
2. In PowerShell, in the project folder:
   ```powershell
   pip install modal
   modal token new
   ```
   (opens the browser: approve it)
3. Choose a long random token (20+ letters and digits) and store it at Modal (only you know it):
   ```powershell
   modal secret create fitsense-tryon FITSENSE_TOKEN=<your-long-random-token>
   ```
4. Deploy (the first build downloads FASHN VTON and its 2 GB weights into the image: 10-15 minutes):
   ```powershell
   modal deploy tryon_worker/modal_app.py
   ```
   It prints the worker link, like `https://<you>--fitsense-tryon-web.modal.run`.
5. Put both in the project's `.env` (never in chat, never in git):
   ```
   CLOUD_TRYON_WORKER_URL=https://<you>--fitsense-tryon-web.modal.run
   CLOUD_TRYON_WORKER_TOKEN=<your-long-random-token>
   ```

### 2. The website on Hugging Face Spaces
1. Create an account at https://huggingface.co, then a token with **Write** access:
   https://huggingface.co/settings/tokens
2. Log in once:
   ```powershell
   hf auth login
   ```
3. Publish (uploads ~1.1 GB of models and data the first time; later runs upload only changes):
   ```powershell
   python deploy/deploy_space.py --space <your-hf-username>/fitsense-ai
   ```
4. Wait for the build (about 10 minutes) at `https://huggingface.co/spaces/<your-hf-username>/fitsense-ai`.
   Then open `https://<your-hf-username>-fitsense-ai.hf.space` on your phone.

## Updating later
Change the code on the laptop as usual, then run step 2.3 again.

## Good to know
* **Free Space sleep**: a free Space sleeps after 48 hours without visitors; the next visitor wakes it (1-2 minutes).
  To never sleep: Space **Settings → Hardware → CPU upgrade** (paid, a few cents an hour) and set the sleep time to never.
* **Abuse limit**: 40 new try-on pictures per visitor per hour (`TRYON_MAX_PER_HOUR` variable in the Space settings).
* **Privacy**: the try-on photo goes from the phone to your Space and on to FASHN's public Space on Hugging Face to
  make the picture. Your Space does not store it.
* **The laptop version still works** exactly as before: `START_FITSENSE.bat` with the Kaggle / Colab notebook.
