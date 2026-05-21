import json
import os

import numpy as np
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

from models.severity_estimator import SeverityEstimator
from models.tare_ml import TAREML


TRAINING_METRICS_PATH = os.path.join("models", "saved", "training_metrics.json")


def generate_synthetic_data(n_samples=3000, seed=42):
    rng = np.random.default_rng(seed)
    X = []
    y = []

    def norm_helper(val, vmin, vmax):
        return max(0.0, min(1.0, (val - vmin) / (vmax - vmin + 1e-6)))

    for idx in range(n_samples):
        # We will determine the class: accident (1) vs safe/occluded/stopping (0)
        is_accident = rng.random() > 0.75 # ~25% accidents
        
        # We will simulate a sequence of 6 frames (which is what risk_estimator tracks via history)
        frames = 6
        seq_dist = []
        seq_future_dist = []
        seq_ttc = []
        seq_closing = []
        seq_rel_speed = []
        seq_decel = []
        seq_angle = []
        seq_conf = []
        
        if is_accident:
            # Type of collision: Head-on (0), T-bone (1), Rear-end (2)
            col_type = rng.choice([0, 1, 2])
            
            initial_dist = rng.uniform(200, 350)
            final_dist = rng.uniform(0, 15) # collision!
            
            v1 = rng.uniform(30, 70)
            v2 = rng.uniform(20, 60)
            
            max_braking = rng.uniform(6.0, 12.0)
            angle = rng.uniform(0.6, 1.0) if col_type in [0, 1] else rng.uniform(0.1, 0.3)
            
            for f in range(frames):
                t = f / (frames - 1)
                dist = initial_dist - t * (initial_dist - final_dist)
                dist = max(1.0, dist + rng.normal(0, 2.0))
                
                fut = max(0.0, dist - rng.uniform(15, 35) * (1 - t))
                closing = max(0.0, (initial_dist - final_dist) / frames + rng.normal(0, 0.5))
                ttc = dist / (closing + 1e-6)
                decel = t * max_braking + rng.uniform(0, 1.0)
                
                seq_dist.append(dist)
                seq_future_dist.append(fut)
                seq_ttc.append(ttc)
                seq_closing.append(closing)
                seq_rel_speed.append(abs(v1 - v2) + rng.normal(0, 1.0))
                seq_decel.append(decel)
                seq_angle.append(angle)
                seq_conf.append(rng.uniform(0.75, 0.98))
                
            label = 1
        else:
            # Safe cases: 0=Overtaking, 1=Traffic stop, 2=Occlusion, 3=Safe free-flow
            safe_type = rng.choice([0, 1, 2, 3])
            
            if safe_type == 0: # Overtaking
                initial_dist = rng.uniform(150, 250)
                for f in range(frames):
                    t = f / (frames - 1)
                    dist = initial_dist - 4 * t * (1 - t) * 80
                    dist = max(30.0, dist + rng.normal(0, 1.0))
                    fut = dist + rng.uniform(10, 20)
                    closing = max(0.0, -8 * (0.5 - t) * 10)
                    ttc = dist / (closing + 1e-6)
                    seq_dist.append(dist)
                    seq_future_dist.append(fut)
                    seq_ttc.append(ttc)
                    seq_closing.append(closing)
                    seq_rel_speed.append(rng.uniform(15, 30))
                    seq_decel.append(rng.uniform(0.1, 1.5))
                    seq_angle.append(rng.uniform(0.05, 0.2))
                    seq_conf.append(rng.uniform(0.8, 0.98))
            elif safe_type == 1: # Traffic Stop (gradual deceleration)
                initial_dist = rng.uniform(100, 180)
                final_dist = rng.uniform(40, 80)
                v = rng.uniform(30, 50)
                for f in range(frames):
                    t = f / (frames - 1)
                    dist = initial_dist - t * (initial_dist - final_dist)
                    fut = final_dist
                    closing = max(0.0, (initial_dist - final_dist) / frames * (1 - t))
                    ttc = dist / (closing + 1e-6)
                    seq_dist.append(dist)
                    seq_future_dist.append(fut)
                    seq_ttc.append(ttc)
                    seq_closing.append(closing)
                    seq_rel_speed.append(v * (1 - t))
                    seq_decel.append(rng.uniform(2.0, 4.0))
                    seq_angle.append(rng.uniform(0.0, 0.15))
                    seq_conf.append(rng.uniform(0.8, 0.98))
            elif safe_type == 2: # Occlusion passing
                for f in range(frames):
                    t = f / (frames - 1)
                    dist = rng.uniform(150, 300) # real 3D distance remains safe
                    fut = dist
                    closing = rng.uniform(0, 3.0)
                    ttc = 12.0
                    seq_dist.append(dist)
                    seq_future_dist.append(fut)
                    seq_ttc.append(ttc)
                    seq_closing.append(closing)
                    seq_rel_speed.append(rng.uniform(10, 25))
                    seq_decel.append(rng.uniform(0.0, 1.0))
                    seq_angle.append(rng.uniform(0.3, 0.7))
                    seq_conf.append(rng.uniform(0.7, 0.95))
            else: # Safe free-flow
                for f in range(frames):
                    seq_dist.append(rng.uniform(250, 400))
                    seq_future_dist.append(rng.uniform(240, 380))
                    seq_ttc.append(12.0)
                    seq_closing.append(0.1)
                    seq_rel_speed.append(rng.uniform(0, 10))
                    seq_decel.append(rng.uniform(0.0, 0.5))
                    seq_angle.append(rng.uniform(0.0, 0.1))
                    seq_conf.append(rng.uniform(0.8, 0.99))
            
            label = 0

        # Normalization and Feature extraction for the LAST frame in sequence (mimics real-time inference)
        d_norm = 1 - norm_helper(seq_dist[-1], 50, 450)
        f_norm = 1 - norm_helper(seq_future_dist[-1], 30, 350)
        t_norm = 1 - norm_helper(seq_ttc[-1], 0.2, 8.0)
        c_norm = norm_helper(seq_closing[-1], 0, 20)
        rs_norm = norm_helper(seq_rel_speed[-1], 0, 80)
        dec_norm = norm_helper(seq_decel[-1], 0, 10)
        ang_norm = seq_angle[-1]
        conf = seq_conf[-1]
        
        base = np.array([d_norm, f_norm, t_norm, c_norm, rs_norm, dec_norm, ang_norm, conf])
        
        # Calculate trends (difference between last and first frame)
        trends = []
        trends.append((1 - norm_helper(seq_dist[-1], 50, 450)) - (1 - norm_helper(seq_dist[0], 50, 450)))
        trends.append((1 - norm_helper(seq_future_dist[-1], 30, 350)) - (1 - norm_helper(seq_future_dist[0], 30, 350)))
        trends.append((1 - norm_helper(seq_ttc[-1], 0.2, 8.0)) - (1 - norm_helper(seq_ttc[0], 0.2, 8.0)))
        trends.append(norm_helper(seq_closing[-1], 0, 20) - norm_helper(seq_closing[0], 0, 20))
        trends.append(norm_helper(seq_rel_speed[-1], 0, 80) - norm_helper(seq_rel_speed[0], 0, 80))
        trends.append(norm_helper(seq_decel[-1], 0, 10) - norm_helper(seq_decel[0], 0, 10))
        trends.append(seq_angle[-1] - seq_angle[0])
        trends.append(seq_conf[-1] - seq_conf[0])
        
        trends = np.array(trends)
        
        full_vector = np.concatenate([base, trends])
        
        # Align features perfectly with dominant and average vectors in inference (models/risk_estimator.py)
        # For a single-interaction synthetic scene, dominant == average == full_vector
        scene_vector = np.concatenate([full_vector, full_vector])
        
        X.append(scene_vector)
        y.append(label)
        
    return np.asarray(X, dtype=float), np.asarray(y, dtype=int)


def generate_severity_data(n_samples=1500, seed=42):
    rng = np.random.default_rng(seed)
    X = []
    y = []

    for _ in range(n_samples):
        r = rng.random()
        if r > 0.7:
            iou = rng.uniform(0.3, 0.8)
            decel = rng.uniform(5.0, 15.0)
            energy = rng.uniform(5.0, 20.0)
            strength = rng.uniform(0.8, 1.0)
            label = 2
        elif r > 0.3:
            iou = rng.uniform(0.1, 0.4)
            decel = rng.uniform(2.0, 6.0)
            energy = rng.uniform(1.0, 6.0)
            strength = rng.uniform(0.4, 0.8)
            label = 1
        else:
            iou = rng.uniform(0.0, 0.2)
            decel = rng.uniform(0.0, 3.0)
            energy = rng.uniform(0.0, 2.0)
            strength = rng.uniform(0.1, 0.5)
            label = 0

        X.append([iou, decel, energy, strength])
        y.append(label)

    return np.asarray(X, dtype=float), np.asarray(y, dtype=int)


def train_all_models():
    print("Generating synthetic risk training data...")
    X, y = generate_synthetic_data()
    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=42,
        stratify=y,
    )

    risk_model = TAREML()
    print("Training improved TARE-ML ensemble...")
    risk_model.train(X_train, y_train)
    val_pred = risk_model.predict_proba(X_val)[:, 1] >= 0.5
    risk_accuracy = accuracy_score(y_val, val_pred)
    print(f"Risk validation accuracy: {risk_accuracy:.4f}")

    print("Generating synthetic severity training data...")
    X_sev, y_sev = generate_severity_data()
    X_sev_train, X_sev_val, y_sev_train, y_sev_val = train_test_split(
        X_sev,
        y_sev,
        test_size=0.25,
        random_state=42,
        stratify=y_sev,
    )

    sev_model = SeverityEstimator()
    print("Training severity model...")
    sev_model.train(X_sev_train, y_sev_train)
    sev_model.load()
    sev_pred = sev_model.model.predict(X_sev_val)
    severity_accuracy = accuracy_score(y_sev_val, sev_pred)
    print(f"Severity validation accuracy: {severity_accuracy:.4f}")

    metrics = {
        "risk_accuracy": round(float(risk_accuracy), 4),
        "severity_accuracy": round(float(severity_accuracy), 4),
        "risk_report": classification_report(y_val, val_pred.astype(int), output_dict=True),
    }
    os.makedirs(os.path.dirname(TRAINING_METRICS_PATH), exist_ok=True)
    with open(TRAINING_METRICS_PATH, "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)

    print(f"Training metrics saved to {TRAINING_METRICS_PATH}")
    print("Training complete. Models saved to models/saved/")


if __name__ == "__main__":
    train_all_models()
