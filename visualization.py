# =====================================
# visualization.py
# SUPER ULTRA-ADVANCED Visualization Engine
# (Research / Industry Grade)
# =====================================

import cv2
import math
from collections import defaultdict, deque

# -------------------------------------
# STATE COLORS (SEMANTIC)
# -------------------------------------
STATE_COLORS = {
    "SAFE": (0, 200, 0),          # Green
    "IMMINENT": (0, 215, 255),    # Amber
    "ACCIDENT": (0, 0, 255),      # Red
    "POST": (140, 0, 140)         # Purple
}

# -------------------------------------
# TEMPORAL SMOOTHING (UI STABILITY)
# -------------------------------------
UI_HISTORY = defaultdict(lambda: deque(maxlen=5))


# -------------------------------------
# HELPERS
# -------------------------------------
def _smooth(key, value):
    UI_HISTORY[key].append(value)
    return int(sum(UI_HISTORY[key]) / len(UI_HISTORY[key]))


def _damage_color(dmg):
    """
    Green → Yellow → Red gradient
    """
    r = min(255, int(2.2 * dmg))
    g = min(255, int(255 - 2.0 * dmg))
    return (0, g, r)


def _draw_glow_box(frame, x1, y1, x2, y2, color):
    """
    Draws soft glow (cinematic effect).
    """
    for t in range(4, 0, -1):
        cv2.rectangle(frame, (x1 - t, y1 - t), (x2 + t, y2 + t), color, 1)


# -------------------------------------
# DASHBOARD (TOP-LEFT PANEL)
# -------------------------------------
def draw_dashboard(frame, state, risk, near_miss, severity):
    """
    Professional dashboard with temporal stability.
    """

    h, w = frame.shape[:2]
    panel_w, panel_h = 360, 140

    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (10 + panel_w, 10 + panel_h), (0, 0, 0), -1)
    frame[:] = cv2.addWeighted(overlay, 0.35, frame, 0.65, 0)

    color = STATE_COLORS.get(state, (255, 255, 255))

    risk = _smooth("risk", risk)
    near_miss = _smooth("near", near_miss)

    lines = [
        ("ACCIDENT", state),
        ("NEAR MISS", f"{near_miss} %"),
        ("RISK LEVEL", f"{risk} %"),
        ("SEVERITY", severity)
    ]

    y = 40
    for key, val in lines:
        cv2.putText(
            frame,
            f"{key} : {val}",
            (25, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            color,
            2,
            cv2.LINE_AA
        )
        y += 28


# -------------------------------------
# VEHICLE VISUALIZATION
# -------------------------------------
def draw_vehicles(frame, tracks, damage_map, state):
    """
    Draw vehicle bounding boxes with damage labels.
    """

    for vid, box in tracks.items():
        x1, y1, x2, y2 = map(int, box)

        # --- DAMAGE VALUE ---
        damage = int(damage_map.get(vid, 0))
        damage = _smooth(f"dmg_{vid}", damage)

        # --- COLOR BASED ON DAMAGE ---
        box_color = _damage_color(damage)

        # Glow for risky states
        if state in ("IMMINENT", "ACCIDENT"):
            _draw_glow_box(frame, x1, y1, x2, y2, box_color)

        # Main bounding box
        cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)

        # Label
        label = f"V{vid} | Damage: {damage}%"
        (tw, th), _ = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2
        )

        # Label background
        cv2.rectangle(
            frame,
            (x1, y1 - th - 8),
            (x1 + tw + 6, y1),
            box_color,
            -1
        )

        # Label text
        cv2.putText(
            frame,
            label,
            (x1 + 3, y1 - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 0),
            2,
            cv2.LINE_AA
        )
# -------------------------------------
# TRAJECTORY VISUALIZATION
# -------------------------------------
def draw_trajectories(frame, future_paths):
    """
    Draw probabilistic future trajectories with confidence fading.
    """

    for vid, data in future_paths.items():
        path = data.get("path", [])
        conf = data.get("confidence", 0.0)

        if conf < 0.35:
            continue

        alpha = min(1.0, conf)
        thickness = max(1, int(3 * conf))

        for i in range(1, len(path)):
            intensity = int(255 * (i / len(path)))
            color = (intensity, 50, 255 - intensity)

            cv2.line(
                frame,
                path[i - 1],
                path[i],
                color,
                thickness
            )


# -------------------------------------
# XAI RISK DIAGNOSTICS PANEL
# -------------------------------------
def draw_xai_panel(frame, scene_features, attributions=None):
    """
    Draws a visual Explainable AI (XAI) risk diagnostics/contribution panel
    on the top-right of the frame with mini bar charts.
    """
    if scene_features is None or len(scene_features) < 8:
        return

    h, w = frame.shape[:2]
    panel_w, panel_h = 280, 145
    x_offset = w - panel_w - 10
    y_offset = 10

    # Draw semi-transparent panel background
    overlay = frame.copy()
    cv2.rectangle(overlay, (x_offset, y_offset), (x_offset + panel_w, y_offset + panel_h), (15, 15, 25), -1)
    frame[:] = cv2.addWeighted(overlay, 0.5, frame, 0.5, 0)

    # Resolve factors and panel title
    if attributions:
        factors = [
            ("Proximity", float(attributions.get("Proximity", scene_features[0]))),
            ("Closing Speed", float(attributions.get("Closing Speed", scene_features[3]))),
            ("Deceleration", float(attributions.get("Deceleration", scene_features[5]))),
            ("Approach Angle", float(attributions.get("Approach Angle", scene_features[6]))),
            ("Path Collision", float(attributions.get("Path Collision", scene_features[1])))
        ]
        panel_title = "XAI RISK CONTRIBUTIONS"
    else:
        factors = [
            ("Proximity", float(scene_features[0])),
            ("Closing Speed", float(scene_features[3])),
            ("Deceleration", float(scene_features[5])),
            ("Approach Angle", float(scene_features[6])),
            ("Path Collision", float(scene_features[1]))
        ]
        panel_title = "XAI RISK DIAGNOSTICS"

    # Title
    cv2.putText(
        frame,
        panel_title,
        (x_offset + 15, y_offset + 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (0, 215, 255), # Golden/Amber
        2,
        cv2.LINE_AA
    )

    y_bar = y_offset + 38
    for name, val in factors:
        val = max(0.0, min(1.0, val))
        percent = int(val * 100)

        # Label
        cv2.putText(
            frame,
            f"{name}: {percent}%",
            (x_offset + 15, y_bar + 9),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.32,
            (255, 255, 255),
            1,
            cv2.LINE_AA
        )

        # Bar track (Background)
        cv2.rectangle(
            frame,
            (x_offset + 120, y_bar),
            (x_offset + 260, y_bar + 10),
            (50, 50, 50),
            -1
        )

        # Bar fill (Color goes Green -> Orange -> Red depending on severity)
        bar_w = int(140 * val)
        if val < 0.35:
            color = (0, 220, 0) # Green
        elif val < 0.7:
            color = (0, 165, 255) # Orange
        else:
            color = (0, 0, 255) # Red

        if bar_w > 0:
            cv2.rectangle(
                frame,
                (x_offset + 120, y_bar),
                (x_offset + 120 + bar_w, y_bar + 10),
                color,
                -1
            )

        y_bar += 20
