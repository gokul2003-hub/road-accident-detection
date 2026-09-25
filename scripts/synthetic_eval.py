import os
import sys

import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from models.risk_estimator import predict_risk_ml
from models.tare_ml import load_trained_model


def make_safe_case(rng):
    X = np.zeros(32, dtype=float)
    X[:8] = rng.uniform(0.0, 0.2, 8)
    X[8:16] = rng.uniform(-0.1, 0.1, 8)
    X[16:24] = rng.uniform(0.0, 0.2, 8)
    X[24:32] = rng.uniform(-0.1, 0.1, 8)
    return X


def make_risky_case(rng):
    X = np.zeros(32, dtype=float)
    X[:8] = rng.uniform(0.65, 1.0, 8)
    X[8:16] = rng.uniform(0.1, 0.45, 8)
    X[16:24] = rng.uniform(0.45, 0.85, 8)
    X[24:32] = rng.uniform(0.05, 0.35, 8)
    return X


def make_ambiguous_case(rng):
    return rng.uniform(0.3, 0.6, 32)


def evaluate_predictions(n_tests=50, seed=42):
    rng = np.random.default_rng(seed)
    model = load_trained_model()

    print("\n" + "=" * 50)
    print("SYSTEMATIC PREDICTION ACCURACY EVALUATION")
    print("=" * 50)

    safe_hits = 0
    risky_hits = 0
    ambiguous_risks = []

    print("\nTesting safe scenarios (far away, stable)...")
    for _ in range(n_tests):
        risk = predict_risk_ml(make_safe_case(rng), model)
        if risk < 30:
            safe_hits += 1

    print("Testing risky scenarios (close, fast approaching, sudden trend)...")
    risky_samples = []
    for _ in range(n_tests):
        risk = predict_risk_ml(make_risky_case(rng), model)
        risky_samples.append(risk)
        if risk > 50:
            risky_hits += 1

    print(
        f"   [DEBUG] Sample Risky Risk: {risky_samples[0]:.2f}% "
        f"(Avg: {np.mean(risky_samples):.2f}%)"
    )

    print("Testing ambiguous scenarios (medium distance, low confidence)...")
    for _ in range(n_tests):
        ambiguous_risks.append(predict_risk_ml(make_ambiguous_case(rng), model))

    safe_score = (safe_hits / n_tests) * 100
    risky_score = (risky_hits / n_tests) * 100
    overall = (safe_hits + risky_hits) / (n_tests * 2)

    print("\n" + "-" * 50)
    print(f"Safe Scenarios (Specificity): {safe_score:.2f}%")
    print(f"Risky Scenarios (Sensitivity): {risky_score:.2f}%")
    print(f"Average Ambiguous Risk: {np.mean(ambiguous_risks):.2f}%")
    print("-" * 50)
    print(f"OVERALL PROJECT PREDICTION ACCURACY: {overall * 100:.2f}%")

    if overall < 0.85:
        print("\n[WARNING] Accuracy below threshold! Retraining required.")
        return False

    print("\n[OK] Prediction accuracy is within optimal range.")
    return True


if __name__ == "__main__":
    evaluate_predictions(n_tests=50)
