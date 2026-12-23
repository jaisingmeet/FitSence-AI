# Virtual Try-On (FASHN VTON v1.5) — how to run it

After the scan recommends a size, the shopper sees **that exact Myntra product on their own photo**, really worn
(folds, logo, body shape): not a cut-out pasted on top. Same approach as the FitSense_AI build (see
`FitSense_Virtual_TryOn_Guide.pdf`).

```
Shopper's browser (python run_app.py, localhost:5000)        Free cloud GPU (Colab / Kaggle, T4)
1. Scan -> clean front photo, kept in the tab's memory only
2. "✨ Try on" on a product / "See size M on you"
3. photo + product photo URL + category + token  ------>    4. tryon_worker/worker.py (FASHN VTON v1.5)
                                                               crop around the person, fp16, 12 steps
5. polls the job every 3 s (real progress)        <------      returns the picture, deletes the photo
6. "On you" in the studio, before/after viewer, Fitting room, "Ready on you" on cards
```

Measurement and sizing stay on this computer. Only the try-on runs on the GPU, reached through an https tunnel.

## Files

| File | What it is |
|---|---|
| `tryon_worker/worker.py` | The worker (HTTP API, async jobs, fp16 + fallback, person crop, Bearer token). Same file as FitSense_AI. |
| `tryon_worker/tryon_worker.ipynb` | The Colab / Kaggle notebook: installs FASHN, embeds `worker.py`, starts the tunnel. `SHOP_URL` = `http://localhost:5000`. |
| `tryon_worker/tryon_demo.py` | Makes demo pictures in advance (Demo mode, no GPU needed during a presentation). |
| `final/static/fitsense_tryon/tryon.js`, `tryon.css` | The browser side: settings, jobs + polling, cache, stage, viewer, fitting room, card badges. |
| `final/app.py` | `/settings/try-on` (the notebook's one-click link) and `/api/tryon/diagnose` (why a link does not answer). |

## Start the worker (every time, ~2 minutes)

1. Open <https://colab.research.google.com> → **File → Upload notebook** → `tryon_worker/tryon_worker.ipynb`.
2. **Runtime → Change runtime type → T4 GPU → Save.**
3. First time only — key icon on the left → add secrets (Notebook access on):
   `FITSENSE_TOKEN` (your own token, 16+ characters), and for a permanent link `NGROK_AUTHTOKEN` + `NGROK_DOMAIN`
   (free at ngrok.com). Without the ngrok secrets you get a Cloudflare quick tunnel (new link every start).
4. **Runtime → Run all.** Wait for `READY: https://…`.
5. Start the app: `python run_app.py` → open <http://localhost:5000/tryon>.
6. Notebook step **5b → "Use this link in the shop"** (opens the studio, asks you to confirm), or in the studio press
   **⚙ Try-on settings**, paste the link + token → **Test connection** → **Save**.

## One-click start (after the first setup)

Fill these once in the project's `.env`: `TRYON_WORKER_URL` (your ngrok link), `TRYON_WORKER_TOKEN` (same as the
notebook's `FITSENSE_TOKEN` secret), optionally `TRYON_NOTEBOOK_URL` (your Kaggle / Colab notebook page).
Then double-click **`START_FITSENSE.bat`**: it opens the notebook (press Run all), starts the app, and opens
http://localhost:5000/tryon, which connects to the worker by itself ("Worker online" chip).

## Use it (customer flow)

1. Scan yourself (camera or photo). Your size is recommended; the first 3 recommendations are prepared in the
   background (if the worker answers).
2. Press **✨ Try on** on any product → the studio scrolls to **Virtual Try-On**, shows the live progress
   ("Waiting for the GPU", "step 5 of 12 · about 12 s left"), then the picture: **On model | ✨ On you**.
3. Tap the picture → full-screen **before / after** slider, **Download**.
4. **👗 Fitting room** (bottom right): every try-on of the session, size, **Buy on Myntra**, compare 2–3 side by side.
5. Cards show **✨ Ready on you**; hover (desktop) or tap (phone) flips the card photo to you wearing it.
6. No scan? **Choose a photo** (full body, front, good light) in the try-on section.

Privacy: the person photo is only in the tab's memory (never saved, never sent to this app's server); it goes only to
your own worker link, which deletes it after the picture. Only `https://<name>.ngrok-free.dev|.app`,
`https://<name>.trycloudflare.com` or localhost links are accepted.

## Demo mode (presentations without Colab)

With the worker and the app running:

```
python tryon_worker/tryon_demo.py --worker <link> --token <token> --person demo.jpg --pick 10
```

Pictures go to `final/static/tryon_demo/` (git-ignored). Tick **Demo mode** in Try-on settings.

## Local test without a GPU

```
python tryon_worker/worker.py --engine mock --token localtesttoken1234 --port 8790 --mock-seconds 8
```

Then in Try-on settings: link `http://localhost:8790`, token `localtesttoken1234`. The mock returns a placeholder
picture (the product pasted on a grey figure) through the same API, to test the whole flow.

## Troubleshooting

| Symptom | Fix |
|---|---|
| "The try-on worker is offline" | The notebook stopped or restarted: Run all again, use its new link (step 5b). |
| "refused the token" | Paste the same token as the notebook's `FITSENSE_TOKEN` secret. |
| Very slow (3–4 min) | Not on a T4 GPU (Runtime → Change runtime type), or quality set to Best. |
| "Waiting for the GPU: N pictures ahead" | Background try-ons are running; yours is next. |
| Free session ended | Colab ends idle sessions after ~90 min; Run all again. |
