# FitSense AI — Smart Fashion & Fitting Studio

![Python 3.10](https://img.shields.io/badge/Python-3.10-blue)
![Flask](https://img.shields.io/badge/Flask-3.0.3-black)
![License: AGPL-3.0](https://img.shields.io/badge/License-AGPL--3.0-green)

**AI body measurement (in cm), leakage-audited brand size recommendation, and virtual try-on in one Flask + PWA web application.**

<!-- LIVE_LINK_START -->
> **Live demo (mobile / PWA):** https://ruchitdamor007--fitsense-ai-web.us-east.modal.run  
> Hosted on a teammate's cloud account; it may be offline or rate-limited. Please do not upload photos of other people.
<!-- LIVE_LINK_END -->

---

## Problem & Solution

**Problem:** Online apparel shoppers deal with inconsistent sizing across brands (e.g., Roadster vs. Van Heusen vs. INVICTUS), causing sizing guesswork and returns. Brand charts usually require manual tape measurements and still leave buyers unsure how a garment looks on them.

**Solution:** FitSense AI estimates body measurements from a full-body photo calibrated with height (and optional weight), maps them to wearing-ease sizes and brand catalog products, and offers an in-browser virtual try-on studio.

## Key Features

- **Photo-Based Body Measurement (cm):** Front (and optional side) full-body photo → YOLOv8n-seg silhouette extraction → Ridge + HistGradientBoosting ensemble (`fitsense_v2_models.joblib`) → affine calibration (`calibration.json`) for chest, waist, hip, and shoulder (cm).
- **Garment Detection & Cropping:** YOLOv8 DeepFashion2 (`best.pt`) detects the worn garment class for automatic category selection (`auto` mode) and segments/crops garment images for the try-on helper.
- **Manual Size & Measurement Input:** Optional `"I know my size"` mode allowing direct entry of size or custom measurements in inches/cm.
- **Brand-Aware Size Recommendation:** Wearing-ease sizing engine (`XS`–`XXXL` across Slim, Regular, and Oversized fits + jeans waist in inches) paired with a RandomForest + XGBoost size classifier and filterable product cards (Brand, Category, Fit, Color).
- **Virtual Try-On Studio:** Browser UI (`final/static/fitsense_tryon/tryon.js`) backed by `/api/tryon/proxy` using **FASHN VTON v1.5** (Apache-2.0). Primary path: **your own free Colab/Kaggle T4 GPU worker** (`tryon_worker/tryon_worker.ipynb`). Fallback path: **free Hugging Face Space** (`fashn-ai/fashn-vton-1.5` via `gradio_client`, internet required, quota-limited). See [docs/TRYON.md](docs/TRYON.md).
- **Mobile-Ready PWA:** Installable web app (`manifest.webmanifest`, `sw.js`, `mobile.css`).

## Architecture

```mermaid
flowchart TD
    U["User Browser / Mobile PWA (localhost:5000)"] --> BAT["START_FITSENSE.bat -> run_app.py"]
    BAT --> FLASK["Flask App: final/app.py"]

    subgraph Scan["1. Body Measurement Pipeline"]
        IMG["Front (+ optional Side) Photo + Height/Weight"] --> MP["MediaPipe Pose (pose_landmarker_full.task)"]
        IMG --> V2["fitsense_v2_engine.py: YOLOv8n-seg + Ridge/HGB"]
        V2 --> CAL["Affine Calibration -> Chest, Waist, Hip, Shoulder (cm)"]
    end

    subgraph Size["2. Size & Catalog"]
        CAL --> RULE["Wearing-Ease Engine (XS-XXXL + Jeans Waist)"]
        CAL --> MLSIZE["size_best_model.pkl (RF + XGB)"]
        RULE --> CAT["Catalog Indexes + Brand Filters"]
        MLSIZE --> CAT
    end

    subgraph TryOn["3. Virtual Try-On Studio (docs/TRYON.md)"]
        SEL["Person Photo + Garment"] --> JS["tryon.js -> /api/tryon/proxy"]
        JS --> WK["Primary: Own Colab/Kaggle GPU Worker (tryon_worker/)"]
        JS --> HF["Fallback: Free HF Space (fashn-ai/fashn-vton-1.5)"]
    end

    FLASK --> Scan
    Scan --> Size
    Size --> U
    TryOn --> U
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for full details.

## Screenshots

| Home Hero | Body Scan Result |
|---|---|
| ![Home page hero and feature cards](docs/screenshots/01_home_hero.png)<br>*Home page with 3D scan CTA, feature summary, and PWA install banner.* | ![Body scan result from uploaded photo](docs/screenshots/02_body_scan_result.png)<br>*Photo-based body scan with recommended size, fit breakdown, and pose overlay.* |

| Brand-by-Brand Size Charts | Virtual Try-On |
|---|---|
| ![Brand-by-brand AI size recommendations and charts](docs/screenshots/03_size_and_catalog.png)<br>*Interactive brand size charts with ease evaluation and matched catalog filters.* | ![Virtual try-on preview on user photo](docs/screenshots/04_virtual_tryon.png)<br>*Virtual Try-On result ("On you · size M", generated in 30.8 s) with download and product link.* |

| Calibrated Measurements | Manual Measurement Input |
|---|---|
| ![Calibrated body measurements cards](docs/screenshots/05_calibrated_measurements.png)<br>*Calibrated measurements displayed in both inches and centimeters.* | ![Manual size and custom body measurement input](docs/screenshots/06_manual_measurement_input.png)<br>*Manual input mode for users who already know their size or custom measurements.* |

| Garments Catalog |
|---|
| ![Matched garments catalog carousel](docs/screenshots/07_garments_catalog.png)<br>*Product carousel and supported brand cards.* |

*Product images shown belong to their respective owners. This is an educational project and is not affiliated with Myntra.*

## Quick Start (Windows 10/11)

See [docs/SETUP_WINDOWS.md](docs/SETUP_WINDOWS.md) for troubleshooting.

### Prerequisites
- **Python 3.10** (3.11 also works; **do not use Python 3.13/3.14** — MediaPipe `0.10.21` requires Python ≤ 3.12).
- **Microsoft Visual C++ 2015–2022 Redistributable (x64)** — required to avoid `WinError 1114` (`c10.dll` / MediaPipe DLL initialization errors).
- Internet access for setup and Virtual Try-On.

### Setup & Run
```powershell
git clone https://github.com/jaisingmeet/FitSence-AI.git
cd FitSence-AI

# 1. Create .venv and install PyTorch (CPU) + tested package versions (10-20 min first time)
.\SETUP_FIRST_TIME.bat

# 2. Download runtime model weights (SHA256 verified)
py -3.10 scripts\download_models.py

# 3. Launch app (first start takes ~30-60 s to load models and open http://localhost:5000)
.\START_FITSENSE.bat
```

## Download models

Runtime model weights are hosted outside git in GitHub Release **`v1.0-models`** at:

```text
https://github.com/jaisingmeet/FitSence-AI/releases/download/v1.0-models/<filename>
```

Run `python scripts/download_models.py` to download and SHA256-verify all 10 runtime files using the committed `scripts/models_manifest.json` (MediaPipe `pose_landmarker_full.task` downloads directly from Google's official storage; `yolov8n-seg.pt` auto-downloads from Ultralytics on first Body Scan).

Useful flags:
- `--verify-only` — verify SHA256 hashes of already-installed model files.
- `--local-dir <folder>` — copy files from a local release-assets folder instead of downloading.

*(If you see a `404` on the release URL, ensure the `v1.0-models` release assets have been uploaded, or pass `--local-dir` with your local downloaded folder.)*

### Optional Environment Variables (`.env.example`)
Running locally requires **no `.env` file** — Virtual Try-On falls back to the free Hugging Face Space (`fashn-ai/fashn-vton-1.5`, internet needed, quota-limited). For full speed and privacy using **your own Colab/Kaggle T4 GPU worker**, copy `.env.example` to `.env` and set `TRYON_WORKER_URL` and `TRYON_WORKER_TOKEN` (see [docs/TRYON.md](docs/TRYON.md)).

Other supported env var names: `TRYON_NOTEBOOK_URL`, `GEMINI_API_KEY`, `FAL_KEY`, `HF_TOKEN`, `PORT`, `HOST`, `FITSENSE_PUBLIC`, `FITSENSE_FREE_TRYON`, `FREE_TRYON_SPACES`, `FREE_TRYON_PARALLEL`, `TRYON_MAX_PER_HOUR`.

## Results

Full audit and provenance are in [docs/RESULTS.md](docs/RESULTS.md). Because notebook outputs in `notebooks/` are stripped for privacy, the exact aggregate tables behind the numbers below are preserved in [docs/metrics/](docs/metrics/README.md).

### 1. Benchmark Results (subject-level / product-grouped splits)

**BodyM Subject-Level Held-Out MAE (cm)** — source: `notebooks/18_try_measurement_pipeline.ipynb` (`cell 7`) / [bodym_heldout_mae.csv](docs/metrics/bodym_heldout_mae.csv):

| Variant | Split | Chest (cm) | Waist (cm) | Hip (cm) | Shoulder (cm) |
|---|---|---:|---:|---:|---:|
| `BASELINE (H,W,G only)` | `testA` | 2.82 | 3.20 | 1.95 | 0.76 |
| `FS_W` (Front+Side+Weight) | `testA` | **2.03** | **1.93** | **1.26** | **0.50** |
| `S_W` (Side+Weight) | `testA` | 2.37 | 2.49 | 1.82 | 0.75 |
| `HWG` (Height+Weight+Gender) | `testA` | 2.78 | 3.23 | 1.94 | 0.75 |
| `BASELINE (H,W,G only)` | `testB` | 3.21 | 3.48 | 2.41 | 0.82 |
| `FS_W` (Front+Side+Weight) | `testB` | **2.47** | 3.30 | 1.95 | **0.70** |
| `F_W` (Front+Weight) | `testB` | 2.84 | **3.19** | **1.93** | **0.70** |
| `S_W` (Side+Weight) | `testB` | 2.61 | 3.30 | 2.32 | 0.80 |
| `HWG` (Height+Weight+Gender) | `testB` | 3.15 | 3.45 | 2.33 | 0.81 |

**Product-Grouped Size Classification (0 product overlap)** — source: `notebooks/train_baseline_vs_ml_v3.ipynb` / [size_classification_product_grouped.csv](docs/metrics/size_classification_product_grouped.csv) (`Roadster` + `HERE_NOW`, 1,774 rows, 383 unique products; 306 train / 77 test products). *Note: this split covers only two brands and different products within one brand may share size charts, so treat it as an indicative lower-leakage estimate, not a guarantee.*

| Model | Accuracy |
|---|---:|
| Random Forest (ML) | **74.5%** |
| Decision Tree (ML) | 73.4% |
| Gradient Boosting (ML) | 73.4% |
| k-NN (ML) | 63.6% |
| MLP Neural Network (DL) | 40.4% |
| Logistic Regression (ML) | 29.2% |
| SVM (ML) | 26.4% |
| Distance-based Baseline | 15.2% |

**BodyM Auxiliary Weight & Gender Models** (487 combined `testA` + `testB` subjects) — source: `notebooks/BodyM.ipynb` (`cells 4 & 6`):

| Model | Weight RMSE (kg) | Weight MAE (kg) | Weight R² | Gender Accuracy |
|---|---:|---:|---:|---:|
| RandomForest *(used in app)* | 3.1503 | 2.0807 | 0.9700 | 98.56% |
| XGBoost *(not loaded)* | 3.1695 | 2.1087 | 0.9696 | 97.13% |

**Not evaluated in this repository:** `GroupKFold`, Leave-One-Brand-Out (LOBO), `BodyM CNN`, `YOLOv8 DeepFashion2 mAP50`, and quantitative Virtual Try-On metrics (FID/SSIM/LPIPS).

### 2. Real-Photo Evaluation (Small Sample, n = 7, Optimistic)

Source: `notebooks/18_try_measurement_pipeline.ipynb` (`cell 12`, self-measured tape values; 21/24 scanned photos had arms close to torso):

| Measurement | Raw LOO MAE (cm) | Bias-Calibrated LOO MAE (cm) | Selected Offset |
|---|---:|---:|---|
| Chest | 7.25 | 3.62 | `-7.3 cm` (`-6.5 cm` in active `calibration.json`) |
| Waist | 5.63 | 7.84 | `0.0 cm` (raw kept) |
| Hip | 5.23 | 5.73 | `0.0 cm` (raw kept) |
| Shoulder | 14.34 | 3.79 | `+14.3 cm` (`+13.0 cm` in active `calibration.json`) |

> **Numbers to treat with caution:** Earlier ungrouped experiments in `notebooks/03_size_recommendation.ipynb` and `final/Models/model_info.json` reported `85.00%` (RF), `85.53%` (XGB), and `86.24%` (VotingClassifier) on a random `train_test_split` with `LabelEncoder` fit before splitting. Its 5-fold CV dropped to `70.05%` (RF) and `72.81%` (XGB), confirming product/size-chart leakage.

## Limitations & Future Work

- Real-photo calibration relies on only **7 self-measured subjects** (two readings flagged as noisy in `18_try_measurement_pipeline.ipynb`).
- Arms close to the torso trigger `S_W`/`HWG` fallback, reducing silhouette benefit.
- Full dataset (`master_size_dataset.csv`, excluded from git) has heavy sparsity (48.2% missing category/title/waist/hip/price, 83.3% missing rating, 100% missing gender).
- Size model lacks `GroupKFold` and Leave-One-Brand-Out evaluation across all brands.
- Fallback free Virtual Try-On depends on Hugging Face ZeroGPU availability and daily quotas unless a Colab/Kaggle GPU worker is connected.

## Datasets & Model Credits (Verified Licenses)

Full details in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

| Asset | Official Source | Verified License |
|---|---|---|
| Amazon BodyM | https://registry.opendata.aws/bodym | CC BY-NC 4.0 |
| DeepFashion2 | https://github.com/switchablenorms/DeepFashion2 | Non-commercial research & educational use (code: Simplified BSD) |
| ANSUR II *(reference literature)* | U.S. Army Anthropometric Survey II | Public Domain (tabular data; CC0 on Kaggle) |
| Ultralytics YOLOv8 | https://github.com/ultralytics/ultralytics | AGPL-3.0 (commercial license required for closed use) |
| MediaPipe Pose | https://developers.google.com/mediapipe | Apache-2.0 |
| FASHN VTON v1.5 | https://huggingface.co/fashn-ai/fashn-vton-1.5 | Apache-2.0 |

*Background / literature (not used in the current release):* VITON-HD (`https://github.com/shadow2496/VITON-HD`, CC BY-NC 4.0) was referenced during coursework exploration only; its checkpoints and runner are not included in this release.

## Data Collection (Optional)

The optional Node.js + Playwright catalog scraper lives under [`scraper/`](scraper/README.md) (`package.json` at the repo root). **It is not required to run the FitSense AI web app**, and no scraped bulk datasets or login cookies are stored in this repository. See [scraper/README.md](scraper/README.md) for prerequisites, environment variables, usage, and responsible-use disclaimers.

## Folder Structure

```text
FitSence-AI/
├── run_app.py, START_FITSENSE.bat, SETUP_FIRST_TIME.bat
├── requirements-laptop.txt, package.json, package-lock.json
├── final/                 # Flask app, v2 engine, static UI/PWA, metadata, sample CSVs
├── tryon_worker/          # Colab/Kaggle/Modal FASHN VTON v1.5 GPU worker
├── deploy/                # Modal & Hugging Face Space deployment configs
├── scraper/               # Optional Node.js + Playwright scraper (educational reference)
├── scripts/               # download_models.py + models_manifest.json
├── notebooks/             # Cleaned training & evaluation notebooks (outputs stripped)
├── samples/               # Optional owner demo photos (EXIF stripped)
└── docs/                  # Architecture, setup, try-on guide, results, privacy, screenshots
```

## Project Documents

- Presentation deck: [docs/Fitsense AI ppt.pptx](docs/Fitsense%20AI%20ppt.pptx)
- Project report (PDF, public redacted copy): [docs/Fitsense AI report.pdf](docs/Fitsense%20AI%20report.pdf)

<!-- TODO: Meet to confirm wording -->
The report and presentation were prepared for the MSc coursework submission; implementation details evolved between versions (the report describes a Next.js storefront with a MediaPipe/CNN measurement flow, while this repository contains the Flask application with YOLOv8-seg measurement and FASHN VTON try-on). Where they differ, the code in this repository is authoritative.

## Model Weights & Licences

*Notice (not legal advice):* The repository source code is licensed under **AGPL-3.0**. The separately downloadable weights (`v1.0-models`) were trained on or derived from **Amazon BodyM (CC BY-NC 4.0)**, **Myntra product size charts** (proprietary source; sample schema only in git), and **DeepFashion2** (`best.pt`, non-commercial research & educational use), and are provided for **non-commercial research and educational use only** unless the respective source licences permit broader use. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Privacy & Ethics

See [docs/PRIVACY_AND_ETHICS.md](docs/PRIVACY_AND_ETHICS.md). No unconsented personal photos, tape-measured ground-truth dictionaries (`GT_DB`, `REAL_TAGS`), cookies (`myntra-auth.json`), or bulk scraped Myntra catalogs are included. Only small schema-preserving sample CSVs (≤ 30 rows/brand) are provided under `final/data/sample/`.

- When **run locally**, body-scan processing runs inside the local Flask app (`final/app.py`, in memory only; uploaded scan photos are not saved to disk).
- **Virtual Try-On** sends the person photo **off the local machine** — either to your own Colab/Kaggle GPU worker (Google/Kaggle infrastructure, in memory only in `tryon_worker/worker.py`) or, on the fallback path, to a public Hugging Face Space (`fashn-ai/fashn-vton-1.5` via temporary JPEG deleted in `finally:`).
- The **hosted live demo** processes photos on a cloud server (**Modal**, `deploy/modal_site.py`).

## Credits

<!-- TODO: confirm with Ruchit and Niyati -->
- **Meet Jaising**, **Ruchit Damor**, **Niyati Suthar** (team members, MSc AI & ML, Gujarat University)
- Open-source models & datasets: FASHN VTON v1.5, MediaPipe, Ultralytics YOLOv8, Amazon BodyM, DeepFashion2.

## License

Licensed under the **GNU Affero General Public License v3.0 (AGPL-3.0)** — see [LICENSE](LICENSE) — for compatibility with Ultralytics YOLOv8. Contributions are welcome via pull request; please do not submit personal photos, API keys, or scraped datasets.
