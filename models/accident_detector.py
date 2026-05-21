# =====================================
# accident_detector.py
# HIGH-ACCURACY ACCIDENT DETECTION ENGINE
# (Visual + Physics + 3D-Aware Occlusion Filter)
# =====================================

import math
from collections import defaultdict, deque

PAIR_COLLISION_HISTORY = defaultdict(lambda: deque(maxlen=6))
PAIR_DISTANCE_HISTORY = defaultdict(lambda: deque(maxlen=6))
PAIR_DECEL_HISTORY = defaultdict(lambda: deque(maxlen=6))
PAIR_OVERLAP_FRAMES = defaultdict(int)  # Tracks persistent 2D overlaps

HARD_IOU_THRESHOLD = 0.20
SOFT_IOU_THRESHOLD = 0.08
MIN_DISTANCE = 80
MAX_DISTANCE = 150
MIN_CONFIRM_FRAMES = 3  # Increased slightly to prevent single-frame perspective spikes
MIN_DECEL = 3.0         # Raised slightly to filter out standard decelerations


def reset_accident_state():
    PAIR_COLLISION_HISTORY.clear()
    PAIR_DISTANCE_HISTORY.clear()
    PAIR_DECEL_HISTORY.clear()
    PAIR_OVERLAP_FRAMES.clear()


def _center(box):
    return ((box[0] + box[2]) // 2, (box[1] + box[3]) // 2)


def _iou(a, b):
    xA, yA = max(a[0], b[0]), max(a[1], b[1])
    xB, yB = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, xB - xA) * max(0, yB - yA)
    areaA = (a[2] - a[0]) * (a[3] - a[1])
    areaB = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (areaA + areaB - inter + 1e-6)


def _speed(p1, p2):
    return math.hypot(p2[0] - p1[0], p2[1] - p1[1])


def detect_accident(tracks, trajectory_memory):
    """
    High-accuracy accident detector incorporating a 3D-Aware Occlusion Filter:
    - Depth Scale Disparity: If boxes are of wildly different sizes, they are at different depths.
    - Parallel Overlap Duration: Vehicles driving parallel to each other over multiple frames are not crashing.
    - Post-Overlap Separation: Bounding boxes moving apart indicate standard passing/changing lanes.
    - Velocity Vector/Speed Sustenance: True crash halts at least one vehicle. Sustained high speed indicates occlusion.
    """
    if len(tracks) < 2:
        return False, {}

    candidates = []
    ids = list(tracks.keys())

    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            id1, id2 = ids[i], ids[j]
            pair_id = tuple(sorted((id1, id2)))

            box1, box2 = tracks[id1], tracks[id2]
            c1, c2 = _center(box1), _center(box2)

            dist = math.hypot(c1[0] - c2[0], c1[1] - c2[1])
            iou = _iou(box1, box2)

            # ---------------------------------------------
            # FEATURE 1: 3D-AWARE OCCLUSION FILTER
            # ---------------------------------------------
            area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
            area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
            area_ratio = max(area1, area2) / (min(area1, area2) + 1e-6)

            is_occluded = False

            # Rule A: Depth scale disparity (e.g. one car is near camera, one is far away)
            if area_ratio > 3.5:
                is_occluded = True

            # Track overlap duration
            if iou > 0.02:
                PAIR_OVERLAP_FRAMES[pair_id] += 1
            else:
                PAIR_OVERLAP_FRAMES[pair_id] = 0

            # Get kinematics
            t1, t2 = trajectory_memory.get(id1), trajectory_memory.get(id2)
            speed1, speed2 = 0.0, 0.0
            if t1 and len(t1) >= 2:
                speed1 = _speed(t1[-2], t1[-1])
            if t2 and len(t2) >= 2:
                speed2 = _speed(t2[-2], t2[-1])

            # Rule B: Parallel overlap / standard overtaking
            # Overlapping for multiple frames while sustaining speed implies overtaking, not collision
            if PAIR_OVERLAP_FRAMES[pair_id] > 4 and speed1 > 5.0 and speed2 > 5.0:
                is_occluded = True

            # Rule C: Post-overlap separation
            # If distance between vehicle centers is increasing, they are moving away from each other
            PAIR_DISTANCE_HISTORY[pair_id].append(dist)
            dist_trend = 0
            if len(PAIR_DISTANCE_HISTORY[pair_id]) >= 2:
                dist_trend = PAIR_DISTANCE_HISTORY[pair_id][-2] - PAIR_DISTANCE_HISTORY[pair_id][-1]

            if len(PAIR_DISTANCE_HISTORY[pair_id]) >= 3:
                if PAIR_DISTANCE_HISTORY[pair_id][-1] > PAIR_DISTANCE_HISTORY[pair_id][-2] > PAIR_DISTANCE_HISTORY[pair_id][-3]:
                    is_occluded = True

            # Deceleration
            decel = 0.0
            if t1 and t2 and len(t1) >= 3 and len(t2) >= 3:
                decel = max(
                    0,
                    (_speed(t1[-3], t1[-2]) - _speed(t1[-2], t1[-1])) +
                    (_speed(t2[-3], t2[-2]) - _speed(t2[-2], t2[-1]))
                )

            PAIR_DECEL_HISTORY[pair_id].append(decel)

            # If perspective occlusion is detected, suppress accident scoring
            if is_occluded:
                PAIR_COLLISION_HISTORY[pair_id].append(0)
                continue

            # Rule D: True crashes decelerate vehicles dramatically. Sustained high speed is a false trigger.
            both_moving_fast = (speed1 > 6.0 and speed2 > 6.0)

            # Hard collision criteria
            if iou > HARD_IOU_THRESHOLD and decel > MIN_DECEL and not both_moving_fast:
                candidates.append({
                    "pair": pair_id,
                    "iou": round(iou, 3),
                    "distance": round(dist, 2),
                    "deceleration": round(decel, 2),
                    "impact_energy": round((decel + 1) * (1 + iou), 2),
                    "impact_strength": 1.0
                })
                continue

            # Soft collision criteria (requires at least some bounding box overlap to be a collision)
            soft_collision = (
                (SOFT_IOU_THRESHOLD < iou < HARD_IOU_THRESHOLD) or
                (MIN_DISTANCE < dist < MAX_DISTANCE and iou > 0.01)
            )

            physics_support = decel > MIN_DECEL or dist_trend > 3

            if both_moving_fast:
                soft_collision = False

            PAIR_COLLISION_HISTORY[pair_id].append(
                1 if soft_collision and physics_support else 0
            )

            if sum(PAIR_COLLISION_HISTORY[pair_id]) >= MIN_CONFIRM_FRAMES:
                candidates.append({
                    "pair": pair_id,
                    "iou": round(iou, 3),
                    "distance": round(dist, 2),
                    "deceleration": round(decel, 2),
                    "impact_energy": round((decel + 1) * (1 + iou), 2),
                    "impact_strength": min(
                        1.0,
                        sum(PAIR_COLLISION_HISTORY[pair_id]) / MIN_CONFIRM_FRAMES
                    )
                })

    if not candidates:
        return False, {}

    dominant = max(
        candidates,
        key=lambda x: (x["impact_energy"], x["impact_strength"])
    )

    return True, dominant
