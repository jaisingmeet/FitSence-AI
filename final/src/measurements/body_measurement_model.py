"""
body_measurement_model.py
-------------------------
Regression model architecture for predicting real-world body measurements
(chest, waist, hip, shoulder-breadth, arm-length) using BodyM training data.
Integrates user height, weight, and extracted visual proportions.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import pandas as pd
import joblib

from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from ..utils.paths import MODELS_DIR, BODYM_DIR


class BodyMeasurementModel:
    """
    Manages training, saving, loading, and inference for BodyM-based
    body measurement regression models.
    """

    TARGET_MEASUREMENTS = [
        "chest",
        "waist",
        "hip",
        "shoulder-breadth",
        "arm-length",
    ]

    def __init__(self, model_dir: Optional[Path] = None):
        self.model_dir = model_dir or (MODELS_DIR / "body_measurement")
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.models: Dict[str, Any] = {}
        self.feature_columns: List[str] = [
            "height_cm",
            "weight_kg",
            "is_male",
        ]

    def load_dataset(self, bodym_path: Optional[Path] = None) -> pd.DataFrame:
        """
        Loads and merges BodyM train measurements and demographic metadata.
        """
        base_dir = bodym_path or BODYM_DIR
        train_dir = base_dir / "train"

        meas_path = train_dir / "measurements.csv"
        hwg_path = train_dir / "hwg_metadata.csv"

        if not meas_path.exists() or not hwg_path.exists():
            raise FileNotFoundError(
                f"BodyM train CSV files not found in {train_dir}. "
                f"Expected measurements.csv and hwg_metadata.csv."
            )

        df_meas = pd.read_csv(meas_path)
        df_hwg = pd.read_csv(hwg_path)

        # Merge on subject_id
        merged = pd.merge(df_meas, df_hwg, on="subject_id", how="inner")
        # Feature engineering
        merged["is_male"] = (merged["gender"].str.lower() == "male").astype(int)

        return merged

    def train_baselines(
        self,
        df: pd.DataFrame,
        model_family: str = "random_forest",
        test_size: float = 0.2,
        random_state: int = 42,
    ) -> Dict[str, Dict[str, float]]:
        """
        Trains baseline regressors for each target measurement on BodyM.
        Returns evaluation metrics (MAE, RMSE, R2) for each target.
        """
        metrics: Dict[str, Dict[str, float]] = {}
        X = df[self.feature_columns]

        for target in self.TARGET_MEASUREMENTS:
            if target not in df.columns:
                continue

            y = df[target]
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=random_state
            )

            if model_family == "gradient_boosting":
                reg = GradientBoostingRegressor(
                    n_estimators=100, max_depth=4, random_state=random_state
                )
            else:
                reg = RandomForestRegressor(
                    n_estimators=100, max_depth=10, random_state=random_state, n_jobs=-1
                )

            reg.fit(X_train, y_train)
            y_pred = reg.predict(X_test)

            mae = mean_absolute_error(y_test, y_pred)
            rmse = np.sqrt(mean_squared_error(y_test, y_pred))
            r2 = r2_score(y_test, y_pred)

            metrics[target] = {
                "mae_cm": round(float(mae), 2),
                "rmse_cm": round(float(rmse), 2),
                "r2": round(float(r2), 4),
            }

            self.models[target] = reg

        return metrics

    def save(self):
        """Saves all trained models and metadata to models/body_measurement/."""
        for target, model in self.models.items():
            file_name = f"{target.replace('-', '_')}_model.joblib"
            joblib.dump(model, self.model_dir / file_name)

        meta = {
            "feature_columns": self.feature_columns,
            "target_measurements": list(self.models.keys()),
        }
        joblib.dump(meta, self.model_dir / "metadata.joblib")

    def load(self) -> bool:
        """Loads trained models from disk if available."""
        meta_path = self.model_dir / "metadata.joblib"
        if not meta_path.exists():
            return False

        meta = joblib.load(meta_path)
        self.feature_columns = meta.get("feature_columns", self.feature_columns)

        for target in meta.get("target_measurements", []):
            file_name = f"{target.replace('-', '_')}_model.joblib"
            path = self.model_dir / file_name
            if path.exists():
                self.models[target] = joblib.load(path)

        return len(self.models) > 0

    def predict(
        self,
        height_cm: float,
        weight_kg: float,
        is_male: int = 1,
    ) -> Dict[str, float]:
        """
        Predicts physical body measurements given height, weight, and gender.
        Falls back to anthropometric empirical formulas if model is not yet trained.
        """
        if self.models:
            input_df = pd.DataFrame([{
                "height_cm": height_cm,
                "weight_kg": weight_kg,
                "is_male": is_male,
            }])[self.feature_columns]

            preds = {}
            for target, model in self.models.items():
                preds[target.replace("-", "_")] = round(
                    float(model.predict(input_df)[0]), 1
                )
            return preds

        # Standard anthropometric empirical baseline for Men (when offline or before training)
        # Height and weight based estimation
        bmi = weight_kg / ((height_cm / 100.0) ** 2) if height_cm > 0 else 22.0
        est_chest = round(0.53 * height_cm + 0.45 * weight_kg, 1)
        est_waist = round(0.44 * height_cm + 0.52 * weight_kg, 1)
        est_hip = round(0.50 * height_cm + 0.38 * weight_kg, 1)
        est_shoulder = round(0.24 * height_cm + 0.05 * weight_kg, 1)
        est_arm = round(0.32 * height_cm, 1)

        return {
            "chest": est_chest,
            "waist": est_waist,
            "hip": est_hip,
            "shoulder_breadth": est_shoulder,
            "arm_length": est_arm,
            "is_empirical_fallback": True,
        }
