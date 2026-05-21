# utils/motion_analysis.py
# ----------------------------------
# Temporal Motion Feature Extraction
# For TARE-ML Algorithm
# ----------------------------------

import math
from collections import defaultdict, deque

# ==============================
# CONFIGURATION
# ==============================
WINDOW_SIZE = 8   # temporal window (frames)

# ==============================
# TEMPORAL STORAGE
# ==============================
trajectory_memory = defaultdict(lambda: deque(maxlen=WINDOW_SIZE))
velocity_memory = defaultdict(lambda: deque(maxlen=WINDOW_SIZE))

# ==============================
# BASIC GEOMETRY
# ==============================
def euclidean(p1, p2):
    return math.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)


def compute_velocity(p_prev, p_curr):
    return (p_curr[0] - p_prev[0], p_curr[1] - p_prev[1])


def magnitude(v):
    return math.sqrt(v[0]**2 + v[1]**2)


# ==============================
# MAIN FEATURE FUNCTION
# ==============================
def extract_temporal_features(vehicle_centers):
    """
    Args:
        vehicle_centers: dict
            {vehicle_id: (x, y)}

    Returns:
        pair_features: dict
            {(id1, id2): feature_vector}
    """

    pair_features = {}

    # ------------------------------
    # Update trajectories
    # ------------------------------
    for vid, center in vehicle_centers.items():
        trajectory_memory[vid].append(center)

        if len(trajectory_memory[vid]) >= 2:
            v = compute_velocity(
                trajectory_memory[vid][-2],
                trajectory_memory[vid][-1]
            )
            velocity_memory[vid].append(v)

    vehicle_ids = list(vehicle_centers.keys())

    # ------------------------------
    # Pairwise feature extraction
    # ------------------------------
    for i in range(len(vehicle_ids)):
        for j in range(i + 1, len(vehicle_ids)):
            id1, id2 = vehicle_ids[i], vehicle_ids[j]

            p1 = vehicle_centers[id1]
            p2 = vehicle_centers[id2]

            # Distance
            distance = euclidean(p1, p2)

            # Relative speed
            if velocity_memory[id1] and velocity_memory[id2]:
                v1 = velocity_memory[id1][-1]
                v2 = velocity_memory[id2][-1]
                rel_speed = magnitude((v1[0] - v2[0], v1[1] - v2[1]))
            else:
                rel_speed = 0.0

            # Time To Collision (TTC)
            ttc = distance / (rel_speed + 1e-6)

            # Distance trend (approaching or separating)
            if len(trajectory_memory[id1]) >= 2 and len(trajectory_memory[id2]) >= 2:
                prev_d = euclidean(
                    trajectory_memory[id1][-2],
                    trajectory_memory[id2][-2]
                )
                dist_trend = prev_d - distance
            else:
                dist_trend = 0.0

            # Collision angle
            angle = math.atan2(p2[1] - p1[1], p2[0] - p1[0])

            # Final ML feature vector
            feature_vector = [
                distance,
                rel_speed,
                ttc,
                dist_trend,
                angle
            ]

            pair_features[(id1, id2)] = feature_vector

    return pair_features
