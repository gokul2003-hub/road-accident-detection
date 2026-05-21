# ==========================================
# models/tare_ml.py
# TARE-ML: Temporal Accident Risk Estimation
# Stable ensemble for the local project environment
# ==========================================

import os
import json
import sys
import joblib
import numpy as np
import sklearn

from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    IsolationForest,
    RandomForestClassifier,
    StackingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Keep joblib quiet on Windows when it cannot infer physical cores.
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 1))


MODEL_DIR = "models/saved"
ENSEMBLE_MODEL_PATH = os.path.join(MODEL_DIR, "ensemble_model.pkl")
ISO_MODEL_PATH = os.path.join(MODEL_DIR, "iso_model.pkl")
META_MODEL_PATH = os.path.join(MODEL_DIR, "tare_meta.json")

os.makedirs(MODEL_DIR, exist_ok=True)


class TAREML:
    def __init__(self):
        self.ensemble = None
        self.iso = None
        self.is_dummy = False
        self.expected_features = 32

    def _build_estimators(self):
        hist_pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "gradient_boosting",
                    GradientBoostingClassifier(
                        learning_rate=0.08,
                        max_depth=5,
                        n_estimators=100,
                        random_state=42,
                    ),
                ),
            ]
        )

        rf_pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "rf",
                    RandomForestClassifier(
                        n_estimators=100,
                        max_depth=10,
                        min_samples_leaf=2,
                        class_weight="balanced_subsample",
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        )

        extra_pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "extra_trees",
                    ExtraTreesClassifier(
                        n_estimators=100,
                        max_depth=12,
                        min_samples_leaf=2,
                        class_weight="balanced",
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        )

        mlp_pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "mlp",
                    MLPClassifier(
                        hidden_layer_sizes=(48, 24),
                        activation="relu",
                        alpha=1e-4,
                        max_iter=400,
                        random_state=42,
                    ),
                ),
            ]
        )

        estimators = [
            ("gradient_boosting", hist_pipe),
            ("rf", rf_pipe),
            ("extra_trees", extra_pipe),
            ("mlp", mlp_pipe),
        ]

        stacking = StackingClassifier(
            estimators=estimators,
            final_estimator=LogisticRegression(
                C=0.5,
                class_weight="balanced",
                max_iter=1000,
            ),
            cv=3,
            n_jobs=-1,
        )

        calibrated = CalibratedClassifierCV(
            estimator=stacking,
            method="sigmoid",
            cv=2,
            n_jobs=-1,
        )
        return calibrated

    def train(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=int)

        self.expected_features = int(X.shape[1]) if X.ndim == 2 and X.size else 32

        self.ensemble = self._build_estimators()
        self.ensemble.fit(X, y)

        self.iso = IsolationForest(
            n_estimators=200,
            contamination=0.05,
            random_state=42,
        )
        self.iso.fit(X)
        self.is_dummy = False

        joblib.dump(self.ensemble, ENSEMBLE_MODEL_PATH)
        joblib.dump(self.iso, ISO_MODEL_PATH)
        metadata = {
            "expected_features": self.expected_features,
            "sklearn_version": sklearn.__version__,
            "python_version": f"{sys.version_info.major}.{sys.version_info.minor}",
        }
        with open(META_MODEL_PATH, "w", encoding="utf-8") as fh:
            json.dump(metadata, fh, indent=2)

    def _set_dummy_models(self):
        class DummyModel:
            def predict_proba(self, X):
                X = np.asarray(X)
                return np.tile(np.array([[0.5, 0.5]]), (len(X), 1))

            def decision_function(self, X):
                X = np.asarray(X)
                return np.zeros(len(X))

        self.ensemble = DummyModel()
        self.iso = DummyModel()
        self.is_dummy = True
        self.expected_features = 32

    def _metadata_is_compatible(self):
        if not os.path.exists(META_MODEL_PATH):
            return False

        try:
            with open(META_MODEL_PATH, "r", encoding="utf-8") as fh:
                metadata = json.load(fh) or {}
        except Exception:
            return False

        self.expected_features = int(metadata.get("expected_features", 32) or 32)
        current_python = f"{sys.version_info.major}.{sys.version_info.minor}"
        return (
            metadata.get("sklearn_version") == sklearn.__version__
            and metadata.get("python_version") == current_python
        )

    def _retrain_for_current_runtime(self):
        print(
            "Info: Saved risk model was built for a different Python/scikit-learn version."
        )
        print("Info: Rebuilding models for the current runtime...")
        from train_models import train_all_models

        train_all_models()

    def load(self):
        try:
            if not os.path.exists(ENSEMBLE_MODEL_PATH) or not os.path.exists(ISO_MODEL_PATH):
                raise FileNotFoundError("Model files not found")

            if not self._metadata_is_compatible():
                self._retrain_for_current_runtime()
                if not self._metadata_is_compatible():
                    raise RuntimeError("Risk model retraining did not produce compatible metadata")

            self.ensemble = joblib.load(ENSEMBLE_MODEL_PATH)
            self.iso = joblib.load(ISO_MODEL_PATH)
            self.expected_features = int(getattr(self.ensemble, "n_features_in_", self.expected_features) or self.expected_features)

            self.is_dummy = False
        except Exception as exc:
            print(f"Warning: TARE-ML model loading failed: {exc}")
            print("Warning: Using demo fallback model")
            self._set_dummy_models()

    def _coerce_features(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(1, -1)

        expected = int(self.expected_features or 32)
        if X.shape[1] < expected:
            pad = np.zeros((X.shape[0], expected - X.shape[1]), dtype=float)
            X = np.hstack([X, pad])
        elif X.shape[1] > expected:
            X = X[:, :expected]

        return np.nan_to_num(X, nan=0.0, posinf=1.0, neginf=0.0)

    def predict_proba(self, X):
        if self.ensemble is None or self.iso is None:
            self.load()

        X = self._coerce_features(X)

        try:
            ensemble_probs = self.ensemble.predict_proba(X)[:, 1]
        except Exception:
            ensemble_probs = np.full(X.shape[0], 0.5, dtype=float)

        try:
            iso_scores = -self.iso.decision_function(X)
            iso_probs = np.clip(iso_scores, 0.0, 1.0)
        except Exception:
            iso_probs = np.zeros(X.shape[0], dtype=float)

        risk_probs = np.clip(0.85 * ensemble_probs + 0.15 * iso_probs, 0.0, 1.0)
        return np.column_stack([1.0 - risk_probs, risk_probs])


tare_ml_model = TAREML()


def load_trained_model():
    tare_ml_model.load()
    return tare_ml_model
