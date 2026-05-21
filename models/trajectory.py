# =====================================
# trajectory.py
# ADVANCED TRAJECTORY PREDICTION ENGINE
# (Heading + Curvature + Acceleration)
# =====================================

import math
from collections import defaultdict, deque
from config import TRAJECTORY_HISTORY, FUTURE_PRED_STEPS

# -------------------------------------
# INTERNAL MEMORY
# -------------------------------------
position_history = defaultdict(
    lambda: deque(maxlen=TRAJECTORY_HISTORY)
)
POSITION_HISTORY = position_history   # exposed for other modules

velocity_history = defaultdict(lambda: deque(maxlen=6))
accel_history = defaultdict(lambda: deque(maxlen=5))
heading_history = defaultdict(lambda: deque(maxlen=6))


def reset_trajectory_state():
    position_history.clear()
    velocity_history.clear()
    accel_history.clear()
    heading_history.clear()

# -------------------------------------
# BASIC HELPERS
# -------------------------------------
def _distance(p1, p2):
    return math.hypot(p2[0] - p1[0], p2[1] - p1[1])


def _velocity(p1, p2):
    return (p2[0] - p1[0], p2[1] - p1[1])


def _acceleration(v1, v2):
    return (v2[0] - v1[0], v2[1] - v1[1])


def _heading(v):
    return math.atan2(v[1], v[0])


def _mean(vals):
    return sum(vals) / len(vals)


def _std(vals):
    m = _mean(vals)
    return math.sqrt(sum((x - m) ** 2 for x in vals) / len(vals))


# -------------------------------------
# MAIN CLASS
# -------------------------------------
class TrajectoryPredictor:
    """
    Advanced trajectory predictor with:
    - temporal smoothing
    - heading & curvature awareness
    - acceleration & jerk cues
    - confidence-weighted prediction
    """

    # -----------------------------
    # UPDATE MEMORY
    # -----------------------------
    def update(self, centers):
        """
        Update position, velocity, acceleration, and heading histories
        """
        for vid, center in centers.items():
            hist = position_history[vid]
            hist.append(center)

            if len(hist) >= 2:
                v = _velocity(hist[-2], hist[-1])
                velocity_history[vid].append(v)
                heading_history[vid].append(_heading(v))

            if len(velocity_history[vid]) >= 2:
                a = _acceleration(
                    velocity_history[vid][-2],
                    velocity_history[vid][-1]
                )
                accel_history[vid].append(a)

    # -----------------------------
    # PREDICT FUTURE TRAJECTORY
    # -----------------------------
    def predict(self):
        """
        Predict future trajectories with metadata

        Returns:
        {
          vid: {
            "path": [(x,y), ...],
            "confidence": 0–1,
            "curvature": float,
            "braking_risk": 0–1
          }
        }
        """

        outputs = {}

        for vid, hist in position_history.items():

            # -------------------------
            # BASIC VALIDATION
            # -------------------------
            if len(hist) < 5:
                continue

            v_hist = velocity_history.get(vid, [])
            if len(v_hist) < 4:
                continue

            speeds = [math.hypot(vx, vy) for vx, vy in v_hist]
            speed_mean = _mean(speeds)
            speed_std = _std(speeds)

            # Vehicle almost stationary
            if speed_mean < 1.2:
                continue

            # -------------------------
            # STABILITY & CONFIDENCE
            # -------------------------
            stability = max(0.0, 1.0 - speed_std / (speed_mean + 1e-6))
            history_factor = min(1.0, len(hist) / TRAJECTORY_HISTORY)

            confidence = round(stability * history_factor, 2)
            if confidence < 0.45:
                continue

            # -------------------------
            # HEADING & CURVATURE
            # -------------------------
            headings = list(heading_history.get(vid, []))
            if len(headings) < 3:
                continue

            # heading change = curvature proxy
            heading_deltas = [
                abs(headings[i] - headings[i - 1])
                for i in range(1, len(headings))
            ]
            curvature = round(_mean(heading_deltas), 3)

            # -------------------------
            # ACCELERATION / BRAKING RISK
            # -------------------------
            accs = accel_history.get(vid, [])
            braking_risk = 0.0
            if accs:
                acc_mags = [math.hypot(ax, ay) for ax, ay in accs]
                neg_acc = sum(1 for a in acc_mags if a < -0.5)
                braking_risk = min(1.0, neg_acc / len(acc_mags))

            # -------------------------
            # FUTURE PREDICTION
            # -------------------------
            avg_vx = _mean([v[0] for v in v_hist])
            avg_vy = _mean([v[1] for v in v_hist])
            avg_heading = _mean(headings)

            cx, cy = hist[-1]
            future_path = []

            for _ in range(FUTURE_PRED_STEPS):
                # curvature-aware turn
                avg_heading += curvature * 0.6
                cx += speed_mean * math.cos(avg_heading)
                cy += speed_mean * math.sin(avg_heading)
                future_path.append((int(cx), int(cy)))

            outputs[vid] = {
                "path": future_path,
                "confidence": confidence,
                "curvature": curvature,
                "braking_risk": round(braking_risk, 2)
            }

        return outputs
