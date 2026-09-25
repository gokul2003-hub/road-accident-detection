import sys
import os
import numpy as np

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from models.tare_ml import TAREML

from sklearn.metrics import classification_report, roc_auc_score, f1_score, confusion_matrix
from sklearn.model_selection import train_test_split

FAILURE_LOG = os.path.join("data", "logs", "prediction_failures.csv")

def load_failure_data():
    """Loads previously missed cases for 'Active Learning' retraining."""
    if not os.path.exists(FAILURE_LOG):
        return None, None
    
    try:
        data = np.loadtxt(FAILURE_LOG, delimiter=",")
        if data.ndim == 1:
            data = data.reshape(1, -1)
        
        y = data[:, 0]
        X = data[:, 1:]
        print(f"Loaded {len(X)} failure cases from {FAILURE_LOG}")
        return X, y
    except Exception as e:
        print(f"Error loading failures: {e}")
        return None, None

def generate_synthetic_data(n_samples=3000):
    """
    Generates complex synthetic road accident risk features.
    16 features: [dominant(8), average(8)]
    """
    np.random.seed(42)
    X = np.random.rand(n_samples, 16)
    y = np.zeros(n_samples)
    
    # --- MIX IN REAL FAILURES IF ANY ---
    X_fail, y_fail = load_failure_data()
    if X_fail is not None:
        # Overweight the failure cases (e.g., 5x)
        X = np.vstack([X, np.tile(X_fail, (5, 1))])
        y = np.hstack([y, np.tile(y_fail, (5))])
    
    # ... (rest of synthetic generation)
    
    # 1. High-Speed Collision (Dominant: high dist_norm, high future_norm, high ttc_norm)
    collision_mask = (X[:, 0] > 0.75) & (X[:, 1] > 0.8) & (X[:, 2] > 0.75)
    
    # 2. Sudden Braking / Rapid Approach (Dominant: high trend in future_norm and ttc_norm)
    sudden_mask = (X[:, 5] > 0.4) & (X[:, 6] > 0.4) & (X[:, 1] > 0.5)
    
    # 3. Cornering / Intersection Risk (Dominant: low confidence but high future_norm)
    intersection_mask = (X[:, 3] < 0.4) & (X[:, 1] > 0.85) & (X[:, 2] > 0.6)
    
    # 4. Average Scene Congestion (Average: high dist_norm and future_norm)
    congestion_mask = (X[:, 8] > 0.6) & (X[:, 9] > 0.7) & (X[:, 10] > 0.5)
    
    y[collision_mask | sudden_mask | intersection_mask | congestion_mask] = 1
    
    # Add noise (flipping labels)
    noise_indices = np.random.choice(n_samples, size=int(n_samples * 0.03), replace=False)
    y[noise_indices] = 1 - y[noise_indices]
    
    return X, y

def evaluate_model(model, X_test, y_test):
    """Comprehensive evaluation of the model."""
    y_pred_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_pred_prob > 0.5).astype(int)
    
    print("\n--- Model Evaluation ---")
    print(f"ROC-AUC Score: {roc_auc_score(y_test, y_pred_prob):.4f}")
    print(f"F1 Score: {f1_score(y_test, y_pred):.4f}")
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

def main():
    print("Generating complex synthetic data for TARE-ML...")
    X, y = generate_synthetic_data(10000)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"Dataset: {len(X_train)} train, {len(X_test)} test")
    print(f"Class Balance: {int(sum(y))} risky, {int(len(y)-sum(y))} safe")
    
    model = TAREML()
    print("\nTraining Advanced Ensemble (XGB + LGBM + LR)...")
    model.train(X_train, y_train)
    
    print("\nEvaluating Prediction Accuracy...")
    evaluate_model(model, X_test, y_test)
    
    print("\nSaving final optimized model...")
    # Model is already saved inside train()
    
    # Quick Test Scenarios
    print("\n--- Verification Scenarios ---")
    safe_scene = np.array([[0.1, 0.1, 0.1, 0.5, 0, 0, 0, 0, 0.2, 0.2, 0.2, 0.5, 0, 0, 0, 0]])
    risky_scene = np.array([[0.8, 0.9, 0.8, 0.8, 0.4, 0.4, 0.3, 0.1, 0.6, 0.7, 0.6, 0.8, 0.2, 0.2, 0.1, 0]])
    
    print(f"Safe Scenario Risk: {model.predict_proba(safe_scene)[0][1]:.2%}")
    print(f"Risky Scenario Risk: {model.predict_proba(risky_scene)[0][1]:.2%}")

if __name__ == "__main__":
    main()
