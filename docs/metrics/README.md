# Metrics Provenance

These CSV files hold **aggregate evaluation tables only** — extracted from the original notebook outputs before those outputs were stripped from `notebooks/` for privacy (no per-person rows, no names, and no raw tape values are included).

| File | Original Source Notebook (cell) | Contents |
|---|---|---|
| `bodym_heldout_mae.csv` | `final/18_try.ipynb` (cell 7; identical in `final/111.ipynb`) | Subject-level held-out MAE (cm) on BodyM `testA` and `testB` (16 variant/split rows). |
| `bodym_80pct_error_bands.csv` | `final/18_try.ipynb` (cell 7; identical in `final/111.ipynb`) | 80th-percentile error bands (cm) per measurement variant (7 rows). |
| `size_classification_product_grouped.csv` | `train_baseline_vs_ml_v3.ipynb` (cells 10 & 16) | Product-grouped size classification accuracy on `Roadster` + `HERE_NOW` (8 models, 0 product overlap). |
| `bodym_weight_gender_aux.csv` | `final/NOTEBOOKS/BodyM.ipynb` (cells 4 & 6) | Weight regression & gender classification metrics on combined `testA` + `testB` (487 subjects). |
| `real_photo_loo_summary.csv` | `final/18_try.ipynb` (cell 12) + `final/Models/calibration.json` | Aggregate leave-one-person-out MAE summary (n = 7, small sample, optimistic) plus active calibration offsets. |
