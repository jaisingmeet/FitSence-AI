# Results & Honest Evaluation

Every metric below comes from real notebook outputs or JSON files in this repository. Where an experiment was not run or saved, it is marked **not evaluated**.

## 1. Verified Benchmark Results (Leakage-Free)

### BodyM Held-Out Subject-Level MAE (cm)
Source: `notebooks/18_try_measurement_pipeline.ipynb` (`cell 7`, identical outputs in original `final/111.ipynb`).

| Variant | Split | Chest (cm) | Waist (cm) | Hip (cm) | Shoulder (cm) |
|---|---|---:|---:|---:|---:|
| `BASELINE (H,W,G only)` | `testA` | 2.82 | 3.20 | 1.95 | 0.76 |
| `FS_W` (Front+Side+Weight) | `testA` | **2.03** | **1.93** | **1.26** | **0.50** |
| `FS_nW` | `testA` | 2.50 | 2.35 | 1.73 | 0.57 |
| `F_W` | `testA` | 2.29 | 2.29 | 1.31 | 0.52 |
| `F_nW` | `testA` | 2.92 | 3.29 | 2.13 | 0.57 |
| `HWG` | `testA` | 2.78 | 3.23 | 1.94 | 0.75 |
| `S_W` | `testA` | 2.37 | 2.49 | 1.82 | 0.75 |
| `S_nW` | `testA` | 3.21 | 3.41 | 3.11 | 0.89 |
| `BASELINE (H,W,G only)` | `testB` | 3.21 | 3.48 | 2.41 | 0.82 |
| `FS_W` (Front+Side+Weight) | `testB` | **2.47** | 3.30 | 1.95 | **0.70** |
| `FS_nW` | `testB` | 2.99 | 3.78 | 2.72 | 0.74 |
| `F_W` | `testB` | 2.84 | **3.19** | **1.93** | **0.70** |
| `F_nW` | `testB` | 3.60 | 3.61 | 2.92 | 0.75 |
| `HWG` | `testB` | 3.15 | 3.45 | 2.33 | 0.81 |
| `S_W` | `testB` | 2.61 | 3.30 | 2.32 | 0.80 |
| `S_nW` | `testB` | 3.97 | 4.94 | 3.97 | 0.99 |

### Product-Grouped Size Classification (Leakage-Free)
Source: `notebooks/train_baseline_vs_ml_v3.ipynb` (Roadster + HERE_NOW, 1,774 rows, 383 unique products; 306 train / 77 test products, **0 product overlap**).

- Random Forest (ML): **74.5%**
- Decision Tree (ML): **73.4%**
- Gradient Boosting (ML): **73.4%**
- k-NN (ML): **63.6%**
- MLP Neural Network (DL): **40.4%**
- Logistic Regression (ML): **29.2%**
- SVM (ML): **26.4%**
- Baseline (distance-based): **15.2%**

### BodyM Weight & Gender Auxiliary Models
Source: `notebooks/BodyM.ipynb` (`cells 4 & 6`; support = 487 subjects):
- RandomForest *(loaded in app)*: Weight RMSE `3.1503 kg`, MAE `2.0807 kg`, R² `0.9700`, Gender Acc `98.56%`.
- XGBoost *(not loaded in app)*: Weight RMSE `3.1695 kg`, MAE `2.1087 kg`, R² `0.9696`, Gender Acc `97.13%`.

### Not Evaluated
- `GroupKFold` size-classification CV: **not evaluated**
- Leave-One-Brand-Out (LOBO): **not evaluated**
- BodyM CNN: **not evaluated**
- YOLOv8 DeepFashion2 `mAP50` / `mAP50-95`: **not evaluated**
- Quantitative Virtual Try-On metrics (FID / SSIM / LPIPS): **not evaluated**

## 2. Real-Photo Evaluation (Small Sample, n = 7, Optimistic)
Source: `notebooks/18_try_measurement_pipeline.ipynb` (`cell 12`; self-measured tape values; 21/24 scanned photos had arms touching torso):

| Measurement | Raw LOO MAE (cm) | Bias-Calibrated LOO MAE (cm) | Active `calibration.json` Offset |
|---|---:|---:|---|
| Chest | 7.25 | 3.62 | `-6.5 cm` (LOO MAE recorded: `2.66 cm`) |
| Waist | 5.63 | 7.84 | `0.0 cm` (LOO MAE recorded: `4.30 cm`) |
| Hip | 5.23 | 5.73 | `0.0 cm` (LOO MAE recorded: `4.29 cm`) |
| Shoulder | 14.34 | 3.79 | `+13.0 cm` (LOO MAE recorded: `2.10 cm`) |

## 3. Numbers to Treat With Caution
- `notebooks/03_size_recommendation.ipynb` and `final/Models/model_info.json` report `85.00%` (RF), `85.53%` (XGB), and `86.24%` (VotingClassifier) using an ungrouped random `train_test_split` with `LabelEncoder` fit before splitting. 5-fold CV dropped to `70.05%` (RF) and `72.81%` (XGB), indicating product/size-chart leakage.
- An older UI template hardcoded `"98.9% Accuracy"` as a static badge; that placeholder was removed.
