
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from models.risk_estimator import predict_risk_ml
from models.tare_ml import TAREML
from train_models import generate_synthetic_data

def validate_model():
    print("Loading model...")
    model = TAREML()
    model.load()
    
    if model.is_dummy:
        print("Warning: Model is in dummy mode. Validation will not be meaningful.")
    
    print("Generating validation data...")
    X_val, y_val = generate_synthetic_data(1000)
    
    print("Predicting risk...")
    y_pred = np.array([1 if predict_risk_ml(x, model) >= 50 else 0 for x in X_val])
    
    print("\n--- Validation Results ---")
    print(f"Accuracy: {accuracy_score(y_val, y_pred):.4f}")
    print("\nClassification Report:")
    print(classification_report(y_val, y_pred))
    
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_val, y_pred))

if __name__ == "__main__":
    validate_model()
