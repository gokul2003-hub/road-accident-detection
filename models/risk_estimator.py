# ==========================================
# models/risk_estimator.py
# TARE-ML (Stage 2): HIGH-ACCURACY RISK ENGINE
# Physics + Temporal + Dominant-Pair Aware
# ==========================================

import math
import numpy as np
from itertools import combinations
from collections import defaultdict, deque

# ==============================
# TEMPORAL MEMORY
# ==============================
PAIR_FEATURE_HISTORY = defaultdict(lambda: deque(maxlen=6))
SCENE_FEATURE_HISTORY = deque(maxlen=8)


def reset_risk_state():
    PAIR_FEATURE_HISTORY.clear()
    SCENE_FEATURE_HISTORY.clear()

# ==============================
# BASIC GEOMETRY
# ==============================
def euclidean(p1, p2):
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def normalize(val, vmin, vmax):
    return max(0.0, min(1.0, (val - vmin) / (vmax - vmin + 1e-6)))


def trend(values):
    if len(values) < 2:
        return 0.0
    return values[-1] - values[0]


# =====================================================
# FEATURE EXTRACTION (32 FEATURES – ENHANCED)
# =====================================================
def extract_risk_features(centers, future_paths, speeds=None, accels=None):
    """
    Converts vehicle interactions into ML-ready feature vector.
    Enhanced with closing speed, relative speed, and angle.

    Output:
        np.array of shape (32,)
    """
    if speeds is None: speeds = {}
    if accels is None: accels = {}

    if len(centers) < 2:
        return np.zeros(32)

    pair_vectors = []

    # -----------------------------
    # PAIRWISE INTERACTION FEATURES
    # -----------------------------
    for (id1, c1), (id2, c2) in combinations(centers.items(), 2):

        pair_id = tuple(sorted((id1, id2)))

        # 1. CURRENT DISTANCE
        dist_now = euclidean(c1, c2)
        dist_norm = 1 - normalize(dist_now, 50, 450)

        # 2. FUTURE DISTANCE
        future_dist = dist_now
        confidence = 0.0
        angle_norm = 0.5 # default: neutral

        if id1 in future_paths and id2 in future_paths:
            p1 = future_paths[id1]
            p2 = future_paths[id2]

            confidence = min(p1.get("confidence", 0.0), p2.get("confidence", 0.0))

            if confidence > 0.3:
                path1 = p1["path"]
                path2 = p2["path"]
                
                future_dist = min(euclidean(a, b) for a, b in zip(path1, path2))
                
                # Angle of approach (simplified)
                v1 = (path1[-1][0] - path1[0][0], path1[-1][1] - path1[0][1])
                v2 = (path2[-1][0] - path2[0][0], path2[-1][1] - path2[0][1])
                
                mag1 = math.hypot(*v1)
                mag2 = math.hypot(*v2)
                
                if mag1 > 1e-3 and mag2 > 1e-3:
                    dot = (v1[0]*v2[0] + v1[1]*v2[1]) / (mag1 * mag2)
                    # dot close to -1 means head-on (high risk)
                    # dot close to 1 means same direction
                    angle_norm = (1 - dot) / 2.0 

        future_norm = 1 - normalize(future_dist, 30, 350)

        # 3. TTC PROXY
        closing = max(0.0, dist_now - future_dist)
        ttc = dist_now / (closing + 1e-6)
        ttc_norm = 1 - normalize(ttc, 0.2, 8.0)

        # 4. CLOSING SPEED
        # (How fast they are approaching each other)
        closing_speed = closing # this is px/frame approx
        closing_norm = normalize(closing_speed, 0, 20)

        # 5. RELATIVE SPEED & ACCEL
        s1, s2 = speeds.get(id1, 0), speeds.get(id2, 0)
        rel_speed = abs(s1 - s2)
        rel_speed_norm = normalize(rel_speed, 0, 80)

        a1, a2 = accels.get(id1, 0), accels.get(id2, 0)
        max_decel = min(0, min(a1, a2)) # deceleration is negative
        decel_norm = normalize(abs(max_decel), 0, 10)

        # -------------------------
        # BASE PAIR FEATURES (8)
        # -------------------------
        base_vector = [
            dist_norm,
            future_norm,
            ttc_norm,
            closing_norm,
            rel_speed_norm,
            decel_norm,
            angle_norm,
            confidence
        ]

        PAIR_FEATURE_HISTORY[pair_id].append(base_vector)

        # -------------------------
        # TEMPORAL TRENDS (8)
        # -------------------------
        temporal = [
            trend([v[i] for v in PAIR_FEATURE_HISTORY[pair_id]])
            for i in range(8)
        ]

        full_pair_vector = base_vector + temporal
        pair_vectors.append(full_pair_vector)

    # -----------------------------
    # SCENE-LEVEL AGGREGATION
    # -----------------------------
    pair_vectors = np.array(pair_vectors)

    dominant = np.max(pair_vectors, axis=0)   # 16 features
    average = np.mean(pair_vectors, axis=0)    # 16 features

    scene_vector = np.concatenate([dominant, average])

    SCENE_FEATURE_HISTORY.append(scene_vector)

    # -----------------------------
    # TEMPORAL SCENE SMOOTHING
    # -----------------------------
    final_scene = np.mean(np.array(SCENE_FEATURE_HISTORY), axis=0)

    # Ensure it's exactly 32 features
    if len(final_scene) < 32:
        final_scene = np.pad(final_scene, (0, 32 - len(final_scene)))
    elif len(final_scene) > 32:
        final_scene = final_scene[:32]

    return final_scene


# =====================================================
# ML RISK PREDICTION (CALIBRATED)
# =====================================================
def predict_risk_ml(scene_features, ml_model):
    """
    Args:
        scene_features : np.array (32,)
        ml_model       : trained TARE-ML model

    Returns:
        risk_percent : int (0–100)
    """

    X = scene_features.reshape(1, -1)

    try:
        prob = ml_model.predict_proba(X)[0][1]
    except:
        # Fallback if model doesn't match feature size
        prob = 0.5

    # -----------------------------
    # PHYSICS HEURISTIC FUSION
    # -----------------------------
    # Features 0, 1, 2, 3, 4 are: dist, future, ttc, closing speed, rel speed
    core_physics = (
        0.1 * scene_features[0] + 
        0.1 * scene_features[1] + 
        0.1 * scene_features[2] +
        0.4 * scene_features[3] +
        0.3 * scene_features[4]
    )
    
    # Trend influence (if danger is increasing)
    trend_influence = max(0, scene_features[8] * 0.2 + scene_features[10] * 0.2)
    
    heuristic_prob = min(1.0, core_physics + trend_influence)
    
    # Blend ML model with Physics Heuristic
    # Use max blend to allow either the ML model or the physics-based pre-collision indicators to trigger
    final_prob = max(prob, heuristic_prob)

    # -----------------------------
    # PROBABILITY CALIBRATION
    # -----------------------------
    calibrated = 1 / (1 + math.exp(-8 * (final_prob - 0.25)))

    risk = int(100 * calibrated)
    return max(5, min(98, risk))
