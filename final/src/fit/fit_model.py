"""
fit_model.py
------------
Two-Stage Fit Prediction Architecture:

STAGE A (Primary Production Baseline):
  - Transparent analytical ease engine (FitRuleEngine)
  - Uses real body measurements and real garment dimensions
  - Predicts TIGHT, REGULAR, LOOSE based on tailoring ease standards

STAGE B (Supervised Machine Learning):
  - RandomForestClassifier / GradientBoosting
  - To be trained ONLY when genuine human try-on feedback observations are collected
  - Strict policy: Does NOT use synthetic random data for final models
  - Save location: models/fit/
"""

from pathlib import Path
from typing import Dict, Optional, Any, Tuple
import pandas as pd
import numpy as np
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

from ..utils.paths import PROJECT_ROOT, MODELS_DIR
from .fit_rules import FitRuleEngine

FIT_MODELS_DIR = PROJECT_ROOT / "models" / "fit"
FIT_MODELS_DIR.mkdir(parents=True, exist_ok=True)


class FitSupervisedModel:
    """
    Stage B: Supervised machine learning classifier for empirical fit prediction.
    Will only train when genuine empirical wearing data is supplied.
    """

    FEATURE_COLS = [
        "body_chest_cm",
        "body_shoulder_cm",
        "body_waist_cm",
        "garment_chest_cm",
        "garment_shoulder_cm",
        "chest_ease_cm",
        "shoulder_ease_cm",
    ]

    def __init__(self, model_save_path: Optional[Path] = None):
        self.model_path = model_save_path or (FIT_MODELS_DIR / "fit_classifier.joblib")
        self.model: Optional[RandomForestClassifier] = None
        self.rule_engine = FitRuleEngine()

    def train_on_dataset(
        self,
        csv_path: Path,
        allow_synthetic: bool = False,
        test_size: float = 0.2,
        random_state: int = 42,
    ) -> Dict[str, Any]:
        """
        Trains model on a verified empirical dataset.
        Rejects synthetic datasets unless explicitly passed allow_synthetic=True for dry-run testing.
        """
        if not csv_path.exists():
            raise FileNotFoundError(f"Fit training CSV not found at {csv_path}")

        # Safety audit to prevent synthetic training data in production
        if "synthetic" in csv_path.name.lower() or "fit_training.csv" in csv_path.name.lower():
            if not allow_synthetic:
                raise ValueError(
                    f"DATA INTEGRITY VIOLATION: Refusing to train final model on synthetic file: {csv_path}. "
                    f"Final ML model requires real human try-on observations. "
                    f"Use Stage A (FitRuleEngine) for production fit recommendations."
                )

        df = pd.read_csv(csv_path)
        if len(df) < 30:
            raise ValueError(
                f"Insufficient real training observations ({len(df)} samples). "
                f"Need at least 30 verified observations. "
                f"ML training dataset collection is the next step."
            )

        if "chest_ease_cm" not in df.columns:
            df["chest_ease_cm"] = df["garment_chest_cm"] - df["body_chest_cm"]
        if "shoulder_ease_cm" not in df.columns:
            df["shoulder_ease_cm"] = df["garment_shoulder_cm"] - df["body_shoulder_cm"]

        X = df[self.FEATURE_COLS].fillna(0)
        y = df["fit_class"]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )

        clf = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=random_state)
        clf.fit(X_train, y_train)

        y_pred = clf.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        report = classification_report(y_test, y_pred, output_dict=True)

        self.model = clf
        self.save()

        return {
            "status": "trained",
            "accuracy": round(float(acc), 4),
            "report": report,
            "train_samples": len(X_train),
            "test_samples": len(X_test),
        }

    def save(self):
        """Saves trained model to models/fit/."""
        if self.model:
            self.model_path.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(self.model, self.model_path)

    def load(self) -> bool:
        """Loads model from models/fit/ if present."""
        if self.model_path.exists():
            self.model = joblib.load(self.model_path)
            return True
        return False

    def predict(
        self,
        body_chest_cm: float,
        body_shoulder_cm: float,
        body_waist_cm: float,
        garment_chest_cm: float,
        garment_shoulder_cm: float,
    ) -> Dict[str, Any]:
        """
        Stage A & B Prediction:
        If trained ML model exists, runs ML inference;
        Otherwise executes Stage A (Transparent FitRuleEngine) on actual measurements.
        """
        chest_ease = round(garment_chest_cm - body_chest_cm, 1) if (garment_chest_cm and body_chest_cm) else None
        shoulder_ease = round(garment_shoulder_cm - body_shoulder_cm, 1) if (garment_shoulder_cm and body_shoulder_cm) else None

        # If ML model is loaded from real empirical data
        if self.model is not None and chest_ease is not None and shoulder_ease is not None:
            features = pd.DataFrame([{
                "body_chest_cm": body_chest_cm,
                "body_shoulder_cm": body_shoulder_cm,
                "body_waist_cm": body_waist_cm,
                "garment_chest_cm": garment_chest_cm,
                "garment_shoulder_cm": garment_shoulder_cm,
                "chest_ease_cm": chest_ease,
                "shoulder_ease_cm": shoulder_ease,
            }])[self.FEATURE_COLS]

            pred_class = self.model.predict(features)[0]
            probs = self.model.predict_proba(features)[0]
            classes = self.model.classes_
            prob_dict = {cls_name: round(float(prob), 3) for cls_name, prob in zip(classes, probs)}

            return {
                "predicted_fit": pred_class,
                "probabilities": prob_dict,
                "stage": "STAGE_B_SUPERVISED_ML",
                "chest_ease_cm": chest_ease,
            }

        # Stage A: Transparent Rule Engine
        res = self.rule_engine.evaluate_fit(
            body_measurements={"chest_cm": body_chest_cm, "waist_cm": body_waist_cm, "shoulder_cm": body_shoulder_cm},
            garment_measurements={"chest_cm": garment_chest_cm, "shoulder_cm": garment_shoulder_cm},
        )

        return {
            "predicted_fit": res.fit_label,
            "stage": "STAGE_A_RULE_BASELINE",
            "chest_ease_cm": res.chest_ease_cm,
            "shoulder_ease_cm": res.shoulder_ease_cm,
            "overall_score": res.overall_score,
            "reasoning": res.reasoning,
        }
