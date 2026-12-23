# Architecture Overview

FitSense AI is a single-service Flask + PWA application backed by modular CV, ML, and virtual try-on pipelines.

## End-to-End Pipeline

```mermaid
flowchart TD
    U["User Browser / Mobile PWA"] --> BAT["START_FITSENSE.bat -> run_app.py"]
    BAT --> FLASK["Flask Server: final/app.py (26 routes)"]

    subgraph Scan["1. Body Measurement (final/fitsense_v2_engine.py)"]
        IMG["Front (+ optional Side) Photo + Height/Weight"] --> DEC["cv2.imdecode + resize max 1280px"]
        DEC --> MP["MediaPipe Pose (pose_landmarker_full.task)"]
        DEC --> SEG["YOLOv8n-seg Silhouette Mask"]
        SEG --> PROF["Width Profile -> Ridge + HistGradientBoosting (fitsense_v2_models.joblib)"]
        PROF --> CAL["Affine Calibration (calibration.json) + Shoulder Clamp"]
    end

    subgraph Size["2. Size Recommendation & Catalog"]
        CAL --> RULE["size_candidates() Wearing-Ease Rule (XS-XXXL + Jeans Waist)"]
        CAL --> ML["size_best_model.pkl (VotingClassifier RF + XGB)"]
        RULE --> CAT["Catalog Filter (Brand, Category, Fit, Color)"]
        ML --> CAT
    end

    subgraph TryOn["3. Virtual Try-On Studio (/tryon, /studio)"]
        SEL["Person Photo + Garment Image"] --> JS["final/static/fitsense_tryon/tryon.js"]
        JS --> PROXY["/api/tryon/proxy/*"]
        PROXY --> HF["Default: HF Space fashn-ai/fashn-vton-1.5 (gradio_client)"]
        PROXY --> WK["Optional: Self-hosted GPU Worker (tryon_worker/worker.py)"]
    end

    FLASK --> Scan
    Scan --> Size
    Size --> U
    TryOn --> U
```

## Note on Legacy Workflow Figure
An earlier figure (`fitsence_workflow.png`) showed only the legacy MediaPipe-only path and was intentionally omitted from this public repo. The diagram above reflects the current runtime architecture (YOLOv8n-seg + Ridge/HGB + FASHN VTON v1.5).

## Garment Detection (`best.pt`)
`final/app.py` loads Ultralytics YOLOv8 DeepFashion2 (`best.pt`) for garment class detection (`auto` category mapping in `run_yolo_clothing_detection()`) and garment masking/cropping inside `_resolve_and_segment_garment()`.

## Key Routes
- **Pages:** `/`, `/fit`, `/tryon`, `/try-on`, `/studio`, `/settings/try-on`
- **PWA:** `/manifest.webmanifest`, `/sw.js`
- **Body Scan API:** `/api/analyze_image`, `/api/analyze_frame`, `/api/auto_detect_height`, `/api/check_camera_frame`
- **Catalog API:** `/api/recommendations`, `/api/myntra/trending_men`, `/api/myntra/wardrobe_men`
- **Try-On API:** `/api/tryon/config`, `/api/tryon/proxy/<path:sub>`, `/api/tryon/diagnose`, `/api/try_on`, `/api/try_on_live`
- **Health / Test Subjects:** `/health`, `/api/model_info`, `/api/test_subjects`, `/api/scan_test_subject`, `/test_images/<path:filename>` *(graceful empty/404 when no local `test_images/` folder is present)*
