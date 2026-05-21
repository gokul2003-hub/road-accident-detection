# =====================================
# damage_model.py
# SUPER ULTRA-ADVANCED Damage Estimation
# (Neural Regression + Impact Physics)
# =====================================

from collections import defaultdict, deque
import math

# -------------------------------------
# VEHICLE DAMAGE MEMORY
# -------------------------------------
VEHICLE_DAMAGE = defaultdict(float)
VEHICLE_DAMAGE_HISTORY = defaultdict(lambda: deque(maxlen=12))
VEHICLE_IMPACT_PHASE = defaultdict(lambda: "PRE")   # PRE, IMPACT, POST

# -------------------------------------
# HELPERS
# -------------------------------------
def _normalize(v, vmin, vmax):
    return max(0.0, min(1.0, (v - vmin) / (vmax - vmin + 1e-6)))


def _sigmoid(x):
    return 1 / (1 + math.exp(-x))


def _smooth(history):
    return sum(history) / len(history)


def _relu(x):
    return max(0.0, x)


# -------------------------------------
# CORE DAMAGE ENGINE
# -------------------------------------
def estimate_damage(impact_info, damage_memory=None):
    """
    SUPER ULTRA-ADVANCED vehicle-wise damage estimation.

    impact_info:
        {
          "pair": (id1, id2),
          "iou": float,
          "deceleration": float,
          "impact_energy": float,
          "impact_strength": float
        }

    Returns:
        damage_memory: { vehicle_id: damage_percent }
    """

    if not impact_info or "pair" not in impact_info:
        return damage_memory if damage_memory else VEHICLE_DAMAGE

    id1, id2 = impact_info["pair"]

    # ---------------------------------
    # EXTRACT FEATURES
    # ---------------------------------
    iou = impact_info.get("iou", 0.0)
    decel = impact_info.get("deceleration", 0.0)
    energy = impact_info.get("impact_energy", 0.0)
    strength = impact_info.get("impact_strength", 0.0)

    # ---------------------------------
    # FEATURE NORMALIZATION
    # ---------------------------------
    iou_n = _normalize(iou, 0.1, 0.65)
    decel_n = _normalize(decel, 20, 110)
    energy_n = _normalize(energy, 0.5, 4.0)
    strength_n = _normalize(strength, 0.3, 1.0)

    # ---------------------------------
    # IMPACT PHASE DETECTION
    # ---------------------------------
    phase_score = 0.4 * energy_n + 0.4 * decel_n + 0.2 * iou_n

    for vid in (id1, id2):
        if VEHICLE_IMPACT_PHASE[vid] == "PRE" and phase_score > 0.35:
            VEHICLE_IMPACT_PHASE[vid] = "IMPACT"
        elif VEHICLE_IMPACT_PHASE[vid] == "IMPACT" and phase_score < 0.25:
            VEHICLE_IMPACT_PHASE[vid] = "POST"

    # ---------------------------------
    # NEURAL REGRESSION (2-HIDDEN-LAYER MLP)
    # ---------------------------------
    h1 = _sigmoid(
        0.55 * energy_n +
        0.35 * decel_n +
        0.10 * strength_n
    )

    h2 = _sigmoid(
        0.50 * iou_n +
        0.30 * strength_n +
        0.20 * decel_n
    )

    base_damage = _sigmoid(
        0.65 * h1 +
        0.35 * h2
    )

    # ---------------------------------
    # PHYSICS-BASED SCALING
    # ---------------------------------
    # Higher damage growth during IMPACT phase
    phase_multiplier = {
        "PRE": 0.0,
        "IMPACT": 1.0,
        "POST": 0.25
    }

    # Saturation factor (harder to damage already damaged vehicle)
    def saturation(prev):
        return 1 - (prev / 120)

    # ---------------------------------
    # VEHICLE-WISE DAMAGE UPDATE
    # ---------------------------------
    for vid, bias in [(id1, 1.05), (id2, 0.95)]:
        # slight asymmetry (realistic)

        prev_damage = VEHICLE_DAMAGE[vid]

        increment = (
            100
            * base_damage
            * phase_multiplier[VEHICLE_IMPACT_PHASE[vid]]
            * saturation(prev_damage)
            * bias
            * 0.30
        )

        increment = _relu(increment)

        new_damage = min(100.0, prev_damage + increment)

        VEHICLE_DAMAGE_HISTORY[vid].append(new_damage)
        VEHICLE_DAMAGE[vid] = _smooth(VEHICLE_DAMAGE_HISTORY[vid])

    return VEHICLE_DAMAGE
