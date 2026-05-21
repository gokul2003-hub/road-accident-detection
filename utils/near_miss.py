# =====================================
# near_miss.py
# FINAL HIGH-ACCURACY NEAR-MISS ENGINE
# (TTC + Distance + Risk + Temporal)
# =====================================

import math
from collections import defaultdict, deque

# -------------------------------------
# TEMPORAL MEMORY
# -------------------------------------
PAIR_DISTANCE_HISTORY = defaultdict(lambda: deque(maxlen=6))
PAIR_SCORE_HISTORY = defaultdict(lambda: deque(maxlen=6))
PAIR_COOLDOWN = defaultdict(int)

# -------------------------------------
# TUNED PARAMETERS
# -------------------------------------
MIN_DIST = 100
MAX_DIST = 450
TTC_CRITICAL = 3.5
MIN_CONFIRM_FRAMES = 3
COOLDOWN_FRAMES = 10
MIN_SCORE_GATE = 0.15

# -------------------------------------
# HELPERS
# -------------------------------------
def _normalize(v, vmin, vmax):
    return max(0.0, min(1.0, (v - vmin) / (vmax - vmin + 1e-6)))

def _ttc(dist, closing_speed):
    if closing_speed <= 0:
        return float("inf")
    return dist / (closing_speed + 1e-6)

# -------------------------------------
# CORE FUNCTION
# -------------------------------------
def detect_near_miss(pair_id, risk_percent, accident_flag):
    """
    Returns:
        near_miss_percent (0–100)
    """

    if accident_flag:
        PAIR_DISTANCE_HISTORY.clear()
        PAIR_SCORE_HISTORY.clear()
        PAIR_COOLDOWN.clear()
        return 0

    history = PAIR_DISTANCE_HISTORY[pair_id]
    if len(history) < 2:
        return 0

    prev_d = history[-2]
    curr_d = history[-1]
    closing_speed = prev_d - curr_d

    ttc = _ttc(curr_d, closing_speed)

    proximity = 1 - _normalize(curr_d, MIN_DIST, MAX_DIST)
    ttc_score = 1 - _normalize(ttc, 0.8, TTC_CRITICAL)
    risk_score = risk_percent / 100.0

    raw_score = (
        0.45 * proximity +
        0.35 * ttc_score +
        0.20 * risk_score
    )

    if raw_score < MIN_SCORE_GATE:
        PAIR_SCORE_HISTORY[pair_id].append(0.0)
        return 0

    PAIR_SCORE_HISTORY[pair_id].append(raw_score)

    recent = PAIR_SCORE_HISTORY[pair_id]
    strong = sum(1 for s in recent if s > 0.55)

    if strong >= MIN_CONFIRM_FRAMES:
        PAIR_COOLDOWN[pair_id] = COOLDOWN_FRAMES

    if PAIR_COOLDOWN[pair_id] > 0:
        PAIR_COOLDOWN[pair_id] -= 1

    score = min(1.0, sum(recent) / len(recent))
    return int(score * 100)

# -------------------------------------
# REQUIRED BY main.py
# -------------------------------------
def update_pair_distance(pair_id, distance):
    PAIR_DISTANCE_HISTORY[pair_id].append(distance)
