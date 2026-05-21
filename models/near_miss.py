# =====================================
# near_miss.py
# FINAL HIGH-ACCURACY NEAR-MISS ENGINE
# (TTC + Distance + Risk + Temporal)
# =====================================

import math
from collections import defaultdict, deque

# -------------------------------------
# TEMPORAL MEMORY (ORIGINAL)
# -------------------------------------
PAIR_DISTANCE_HISTORY = defaultdict(lambda: deque(maxlen=6))
PAIR_SCORE_HISTORY = defaultdict(lambda: deque(maxlen=6))
PAIR_COOLDOWN = defaultdict(int)

# -------------------------------------
# 🆕 TEMPORAL DECAY MEMORY (NEW)
# -------------------------------------
PAIR_DECAY_MEMORY = defaultdict(float)
DECAY_FACTOR = 0.85

# -------------------------------------
# TUNED PARAMETERS (ORIGINAL)
# -------------------------------------
MIN_DIST = 100
MAX_DIST = 450
TTC_CRITICAL = 3.5
MIN_CONFIRM_FRAMES = 3
COOLDOWN_FRAMES = 10
MIN_SCORE_GATE = 0.15

# -------------------------------------
# HELPERS (ORIGINAL)
# -------------------------------------
def _normalize(v, vmin, vmax):
    return max(0.0, min(1.0, (v - vmin) / (vmax - vmin + 1e-6)))

def _ttc(dist, closing_speed):
    if closing_speed <= 0:
        return float("inf")
    return dist / (closing_speed + 1e-6)

# -------------------------------------
# 🆕 SEVERITY CLASSIFIER (NEW)
# -------------------------------------
def _severity(ttc, score):
    if ttc < 1.2 and score > 0.75:
        return "CRITICAL"
    elif ttc < 2.5 and score > 0.55:
        return "SERIOUS"
    return "MILD"

# -------------------------------------
# CORE FUNCTION (ENHANCED, NOT REPLACED)
# -------------------------------------
def detect_near_miss(pair_id, risk_percent, accident_flag):
    """
    Returns:
        near_miss_percent (0–100)
        severity (str)
    """

    if accident_flag:
        PAIR_DISTANCE_HISTORY.clear()
        PAIR_SCORE_HISTORY.clear()
        PAIR_COOLDOWN.clear()
        PAIR_DECAY_MEMORY.clear()
        return 0, None

    history = PAIR_DISTANCE_HISTORY[pair_id]
    if len(history) < 2:
        return 0, None

    prev_d = history[-2]
    curr_d = history[-1]

    # -------------------------------
    # 🆕 Directional closing check
    # -------------------------------
    closing_speed = prev_d - curr_d
    if closing_speed <= 0:
        PAIR_SCORE_HISTORY[pair_id].append(0.0)
        return 0, None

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
        PAIR_DECAY_MEMORY[pair_id] *= DECAY_FACTOR
        return 0, None

    # -------------------------------
    # 🆕 Temporal decay accumulation
    # -------------------------------
    PAIR_DECAY_MEMORY[pair_id] = (
        PAIR_DECAY_MEMORY[pair_id] * DECAY_FACTOR + raw_score
    )

    PAIR_SCORE_HISTORY[pair_id].append(raw_score)

    recent = PAIR_SCORE_HISTORY[pair_id]

    # -------------------------------
    # 🆕 Adaptive confirmation
    # -------------------------------
    adaptive_frames = (
        2 if raw_score > 0.75 else
        3 if raw_score > 0.55 else
        4
    )

    strong = sum(1 for s in recent if s > 0.55)

    if strong >= adaptive_frames:
        PAIR_COOLDOWN[pair_id] = COOLDOWN_FRAMES

    if PAIR_COOLDOWN[pair_id] > 0:
        PAIR_COOLDOWN[pair_id] -= 1

    score = min(1.0, PAIR_DECAY_MEMORY[pair_id] / adaptive_frames)
    severity = _severity(ttc, score)

    return int(score * 100), severity

# -------------------------------------
# REQUIRED BY main.py (UNCHANGED)
# -------------------------------------
def update_pair_distance(pair_id, distance):
    PAIR_DISTANCE_HISTORY[pair_id].append(distance)
