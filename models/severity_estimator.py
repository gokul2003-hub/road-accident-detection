# ==========================================
# models/severity_estimator.py
# Severity model with runtime-compatible auto rebuild
# ==========================================

import json
import os
import sys

import joblib
import numpy as np
import sklearn
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


MODEL_DIR = "models/saved"
MODEL_PATH = os.path.join(MODEL_DIR, "severity_model.pkl")
META_MODEL_PATH = os.path.join(MODEL_DIR, "severity_meta.json")
os.makedirs(MODEL_DIR, exist_ok=True)


SEVERITY_MAP = {
    0: "LOW",
    1: "MEDIUM",
    2: "SEVERE",
}

HIGH_DECELERATION = 6.0
HIGH_ENERGY = 4.0
HIGH_IMPACT_STRENGTH = 0.75


class SeverityEstimator:
    def __init__(self):
        self.model = None

    def train(self, X, y):
        self.model = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "gradient_boosting",
                    GradientBoostingClassifier(
                        n_estimators=250,
                        max_depth=6,
                        learning_rate=0.05,
                        random_state=42,
                    ),
                ),
            ]
        )
        self.model.fit(X, y)
        joblib.dump(self.model, MODEL_PATH)

        metadata = {
            "sklearn_version": sklearn.__version__,
            "python_version": f"{sys.version_info.major}.{sys.version_info.minor}",
            "feature_count": int(np.asarray(X).shape[1]) if np.asarray(X).ndim == 2 else 4,
        }
        with open(META_MODEL_PATH, "w", encoding="utf-8") as fh:
            json.dump(metadata, fh, indent=2)

    def _metadata_is_compatible(self):
        if not os.path.exists(META_MODEL_PATH):
            return False

        try:
            with open(META_MODEL_PATH, "r", encoding="utf-8") as fh:
                metadata = json.load(fh) or {}
        except Exception:
            return False

        current_python = f"{sys.version_info.major}.{sys.version_info.minor}"
        return (
            metadata.get("sklearn_version") == sklearn.__version__
            and metadata.get("python_version") == current_python
        )

    def _retrain_for_current_runtime(self):
        print(
            "Info: Saved severity model was built for a different Python/scikit-learn version."
        )
        print("Info: Rebuilding models for the current runtime...")
        from train_models import train_all_models

        train_all_models()

    def load(self):
        if not os.path.exists(MODEL_PATH):
            print("Warning: Severity model not found. Using fallback.")
            self._use_fallback()
            return

        try:
            if not self._metadata_is_compatible():
                self._retrain_for_current_runtime()
                if not self._metadata_is_compatible():
                    raise RuntimeError(
                        "Severity model retraining did not produce compatible metadata"
                    )
            self.model = joblib.load(MODEL_PATH)
        except Exception as exc:
            print(f"Warning: Severity ML model load failed: {exc}")
            self._use_fallback()

    def _use_fallback(self):
        class DummySeverityModel:
            def predict(self, X):
                return np.array([0])

            def predict_proba(self, X):
                return np.array([[0.6, 0.3, 0.1]])

        self.model = DummySeverityModel()

    def predict_severity(self, impact_info):
        if self.model is None:
            self.load()

        iou = impact_info.get("iou", 0.0)
        decel = impact_info.get("deceleration", 0.0)
        energy = impact_info.get("impact_energy", 0.0)
        strength = impact_info.get("impact_strength", 0.0)

        X = np.array([[iou, decel, energy, strength]], dtype=float)

        try:
            probs = self.model.predict_proba(X)[0]
            severity_idx = int(np.argmax(probs))
            confidence = float(probs[severity_idx])
            return SEVERITY_MAP.get(severity_idx, "LOW"), confidence
        except Exception:
            return "LOW", 0.0


def predict_severity_from_damage(damage_percentage, impact_info=None):
    if damage_percentage <= 20:
        heuristic_label = "NORMAL ACCIDENT"
        heuristic_score = 0
    elif damage_percentage <= 50:
        heuristic_label = "MEDIUM ACCIDENT"
        heuristic_score = 1
    else:
        heuristic_label = "HIGH ACCIDENT"
        heuristic_score = 2

    if impact_info:
        ml_label, _ml_confidence = severity_model.predict_severity(impact_info)
        ml_score_map = {"LOW": 0, "MEDIUM": 1, "SEVERE": 2}
        ml_score = ml_score_map.get(ml_label, 0)

        final_score = round(0.7 * heuristic_score + 0.3 * ml_score)
        final_map = {
            0: "NORMAL ACCIDENT",
            1: "MEDIUM ACCIDENT",
            2: "HIGH ACCIDENT",
        }
        return final_map.get(final_score, heuristic_label)

    return heuristic_label


severity_model = SeverityEstimator()


def load_severity_model():
    severity_model.load()
    return severity_model
