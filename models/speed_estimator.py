# =====================================
# speed_estimator.py
# HIGH-ACCURACY SPEED ESTIMATION ENGINE
# (Perspective + Physics + Confidence)
# =====================================

import math
from collections import deque

# ================================
# CALIBRATION (TUNE ONCE)
# ================================
BASE_PIXELS_PER_METER = 17.0     # reference scale
MAX_SPEED_KMPH = 160.0           # physical upper bound
MIN_MOVEMENT_PX = 2.0            # jitter filter

# ================================
# TEMPORAL MEMORY
# ================================
pos_history = {}
speed_history = {}
accel_history = {}

WINDOW = 6


def reset_speed_state():
    pos_history.clear()
    speed_history.clear()
    accel_history.clear()


# ================================
# HELPERS
# ================================
def _dist(p1, p2):
    return math.hypot(p2[0] - p1[0], p2[1] - p1[1])


def _mean(vals):
    return sum(vals) / len(vals)


def _std(vals):
    m = _mean(vals)
    return math.sqrt(sum((x - m) ** 2 for x in vals) / len(vals))


def _project_to_ground_plane(pt):
    """
    Projects pixel coordinate (x, y) onto a flat 2D ground plane in meters
    using a perspective homography transformation calibrated for surveillance viewpoints.
    Origin is centered horizontally at x=400, depth is mapped via y-axis.
    """
    x, y = pt
    # Homography coefficients representing high-angle surveillance view
    h11, h12, h13 = 0.08, 0.0, -32.0
    h21, h22, h23 = 0.0, -0.08, 60.0
    h31, h32, h33 = 0.0, -0.0012, 1.0

    w = h31 * x + h32 * y + h33
    if abs(w) < 1e-5:
        w = 1e-5

    rx = (h11 * x + h12 * y + h13) / w
    ry = (h21 * x + h22 * y + h23) / w
    return (rx, ry)


# ================================
# MAIN FUNCTION
# ================================
def estimate_speed(vid, center, fps):
    """
    Returns:
        speed_kmph (float)
        accel      (float)
        confidence (float)
    """

    if vid not in pos_history:
        pos_history[vid] = deque(maxlen=WINDOW)
        speed_history[vid] = deque(maxlen=WINDOW)
        accel_history[vid] = deque(maxlen=WINDOW)

    pos_history[vid].append(center)

    if len(pos_history[vid]) < 2:
        return 0.0, 0.0, 0.0

    # ----------------------------
    # DISTANCE COMPUTATION IN METERS
    # ----------------------------
    dists_m = []
    pts = pos_history[vid]
    
    # Project raw bounding box coordinates directly onto 2D physical ground plane
    ground_pts = [_project_to_ground_plane(pt) for pt in pts]

    for i in range(1, len(ground_pts)):
        d = _dist(ground_pts[i], ground_pts[i - 1])
        if d > 0.05:  # Filter sub-decimeter coordinate tracking jitter in meters
            dists_m.append(d)

    if not dists_m:
        return 0.0, 0.0, 0.2

    avg_m_dist = _mean(dists_m)

    # ----------------------------
    # SPEED COMPUTATION
    # ----------------------------
    speed_mps = avg_m_dist * fps
    speed_kmph = speed_mps * 3.6
    speed_kmph = min(speed_kmph, MAX_SPEED_KMPH)

    # ----------------------------
    # ACCELERATION COMPUTATION
    # ----------------------------
    accel = 0.0
    if len(speed_history[vid]) > 0:
        prev_speed = speed_history[vid][-1]
        accel = (speed_kmph - prev_speed) * (fps / 3.6) # approx m/s^2

    speed_history[vid].append(speed_kmph)
    accel_history[vid].append(accel)

    # Confidence based on stability
    conf = 1.0
    if len(speed_history[vid]) > 3:
        std = _std(list(speed_history[vid]))
        conf = max(0.1, 1.0 - (std / 50.0))

    return speed_kmph, accel, conf
