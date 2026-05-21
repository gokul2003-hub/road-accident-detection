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


def _perspective_scale(y):
    """
    Perspective correction:
    lower y (far objects) → higher scale
    higher y (near objects) → lower scale
    """
    return BASE_PIXELS_PER_METER * (1.0 + (y / 720.0))


# ================================
# MAIN FUNCTION
# ================================
def estimate_speed(vid, center, fps):
    """
    Returns:
        speed_kmph (float)
        confidence  (0–1)
    """

    if vid not in pos_history:
        pos_history[vid] = deque(maxlen=WINDOW)
        speed_history[vid] = deque(maxlen=WINDOW)
        accel_history[vid] = deque(maxlen=WINDOW)

    pos_history[vid].append(center)

    if len(pos_history[vid]) < 2:
        return 0.0, 0.0, 0.0

    # ----------------------------
    # DISTANCE COMPUTATION
    # ----------------------------
    dists = []
    pts = pos_history[vid]

    for i in range(1, len(pts)):
        d = _dist(pts[i], pts[i - 1])
        if d > MIN_MOVEMENT_PX:  # filter jitter
            dists.append(d)

    if not dists:
        return 0.0, 0.0, 0.2

    avg_px_dist = _mean(dists)

    # ----------------------------
    # PERSPECTIVE SCALING
    # ----------------------------
    ppm = _perspective_scale(center[1])
    meters = avg_px_dist / ppm

    # ----------------------------
    # SPEED COMPUTATION
    # ----------------------------
    speed_mps = meters * fps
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
