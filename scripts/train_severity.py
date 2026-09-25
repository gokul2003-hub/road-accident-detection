import sys
import os
import numpy as np

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from models.severity_estimator import severity_model

def generate_severity_data(n_samples=500):
    """
    Generates synthetic accident severity data.
    Features: (iou, deceleration, impact_energy, impact_strength)
    Labels: (0: Low, 1: Medium, 2: Severe)
    """
    np.random.seed(42)
    
    # Generate random features
    # iou: 0 to 1
    # deceleration: 0 to 100
    # impact_energy: 0 to 5
    # impact_strength: 0 to 1
    X = np.random.rand(n_samples, 4)
    X[:, 1] *= 100 # scale deceleration
    X[:, 2] *= 5   # scale energy
    
    y = np.zeros(n_samples, dtype=int)
    
    # Rule for Severe (2)
    severe_mask = (X[:, 1] > 60) & (X[:, 2] > 3.0) & (X[:, 3] > 0.7)
    y[severe_mask] = 2
    
    # Rule for Medium (1)
    medium_mask = (~severe_mask) & ((X[:, 1] > 30) | (X[:, 2] > 1.5) | (X[:, 3] > 0.4))
    y[medium_mask] = 1
    
    # Rule for Low (0) - already initialized to 0
    
    return X, y

def main():
    print("Generating synthetic data for Severity ML training...")
    X, y = generate_severity_data(1000)
    print(f"Generated {len(X)} samples ({int(sum(y==0))} Low, {int(sum(y==1))} Medium, {int(sum(y==2))} Severe)")
    
    print("Training the improved Severity model (GradientBoosting)...")
    severity_model.train(X, y)
    print("Model saved to models/saved/severity_model.pkl")
    
    # Quick test
    print("\nTesting severity model with sample scenarios:")
    
    # Low impact
    low_impact = {"iou": 0.1, "deceleration": 10, "impact_energy": 0.2, "impact_strength": 0.1}
    # Medium impact
    medium_impact = {"iou": 0.3, "deceleration": 40, "impact_energy": 2.0, "impact_strength": 0.5}
    # High impact
    high_impact = {"iou": 0.5, "deceleration": 80, "impact_energy": 4.5, "impact_strength": 0.9}
    
    low_label, low_conf = severity_model.predict_severity(low_impact)
    med_label, med_conf = severity_model.predict_severity(medium_impact)
    high_label, high_conf = severity_model.predict_severity(high_impact)
    
    print(f"Low impact prediction: {low_label} (Confidence: {low_conf:.2%})")
    print(f"Medium impact prediction: {med_label} (Confidence: {med_conf:.2%})")
    print(f"High impact prediction: {high_label} (Confidence: {high_conf:.2%})")

if __name__ == "__main__":
    main()
