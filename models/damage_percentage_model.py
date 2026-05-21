# =====================================
# damage_percentage_model.py
# FINAL PHYSICS-AWARE DAMAGE MODEL
# (Delta-V + Severity + Role)
# =====================================

import math

MAX_DAMAGE = 100
MIN_IMPACT_DELTA_V = 8        # km/h
SEVERE_DELTA_V = 45           # km/h

previous_speed = {}
damage_memory = {}
impact_latched = set()

# -------------------------------------
# HELPER
# -------------------------------------
def _sigmoid(x):
    return 1 / (1 + math.exp(-x))


# -------------------------------------
# CORE FUNCTION
# -------------------------------------
def estimate_damage_percentage(
    vid,
    speed,
    impact_detected,
    role="direct",
    severity="LOW",
    impact_strength=0.0
):
    """
    Physics-based damage estimation using delta-V

    Parameters preserved from original version.
    Only severity & impact_strength are added (optional).
    """

    # -----------------------------
    # INITIALIZATION
    # -----------------------------
    if vid not in previous_speed:
        previous_speed[vid] = speed
        damage_memory[vid] = 0
        return 0

    # -----------------------------
    # DELTA-V COMPUTATION
    # -----------------------------
    delta_v = max(0, previous_speed[vid] - speed)
    previous_speed[vid] = speed

    # -----------------------------
    # NO REAL IMPACT → NO DAMAGE
    # -----------------------------
    if not impact_detected:
        return 0

    # Prevent repeated damage accumulation
    if vid in impact_latched:
        return damage_memory[vid]

    # Near-miss or very light contact
    if delta_v < MIN_IMPACT_DELTA_V:
        return 0

    # -----------------------------
    # NORMALIZE DELTA-V
    # -----------------------------
    norm = (delta_v - MIN_IMPACT_DELTA_V) / (SEVERE_DELTA_V - MIN_IMPACT_DELTA_V)
    norm = max(0.0, min(norm, 1.0))

    # -----------------------------
    # BASE DAMAGE (SIGMOID)
    # -----------------------------
    base_damage = _sigmoid(6 * (norm - 0.5)) * 100

    # -----------------------------
    # SEVERITY SCALING (NEW – SAFE)
    # -----------------------------
    if severity == "LOW":
        base_damage *= 0.35
    elif severity == "MEDIUM":
        base_damage *= 0.65
    elif severity == "SEVERE":
        base_damage *= 1.0

    # -----------------------------
    # IMPACT STRENGTH SCALING
    # -----------------------------
    base_damage *= (0.7 + 0.3 * min(1.0, impact_strength))

    # -----------------------------
    # ROLE ADJUSTMENT
    # -----------------------------
    if role == "secondary":
        base_damage *= 0.6

    # -----------------------------
    # FINALIZE
    # -----------------------------
    damage_memory[vid] = min(int(base_damage), MAX_DAMAGE)
    impact_latched.add(vid)

    return damage_memory[vid]
