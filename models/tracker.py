# =====================================
# tracker.py
# ADVANCED GLOBAL VEHICLE TRACKER
# (Kalman-inspired + Global Assignment)
# =====================================

import math
from collections import defaultdict, deque

from config import MAX_TRACK_LOST, MIN_TRACK_CONFIRM

# -------------------------------------
# TRACK STATES
# -------------------------------------
TENTATIVE = 0
CONFIRMED = 1
LOST = 2

# -------------------------------------
# GLOBAL MEMORY
# -------------------------------------
_next_id = 0

tracks = {}            # id -> bbox
track_state = {}       # id -> state
centers = {}           # id -> (cx, cy)
velocities = {}        # id -> (vx, vy)
lost_counter = {}
confirm_counter = {}
track_confidence = {}

history = defaultdict(lambda: deque(maxlen=8))


def reset_tracker_state():
    global _next_id

    _next_id = 0
    tracks.clear()
    track_state.clear()
    centers.clear()
    velocities.clear()
    lost_counter.clear()
    confirm_counter.clear()
    track_confidence.clear()
    history.clear()


# -------------------------------------
# GEOMETRY
# -------------------------------------
def _center(box):
    return ((box[0] + box[2]) // 2, (box[1] + box[3]) // 2)


def _iou(a, b):
    xA = max(a[0], b[0])
    yA = max(a[1], b[1])
    xB = min(a[2], b[2])
    yB = min(a[3], b[3])
    inter = max(0, xB - xA) * max(0, yB - yA)
    areaA = (a[2] - a[0]) * (a[3] - a[1])
    areaB = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (areaA + areaB - inter + 1e-6)


def _dist(p1, p2):
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def _cosine_dir(v1, v2):
    n1 = math.hypot(v1[0], v1[1]) + 1e-6
    n2 = math.hypot(v2[0], v2[1]) + 1e-6
    return (v1[0]*v2[0] + v1[1]*v2[1]) / (n1 * n2)


# -------------------------------------
# MOTION PREDICTION
# -------------------------------------
def _predict_center(tid):
    cx, cy = centers[tid]
    vx, vy = velocities.get(tid, (0, 0))
    return (cx + vx, cy + vy)


# -------------------------------------
# COST MATRIX (GLOBAL MATCHING)
# -------------------------------------
def _compute_cost(tid, det_box):
    prev_box = tracks[tid]
    pred_c = _predict_center(tid)
    det_c = _center(det_box)

    iou = _iou(prev_box, det_box)
    dist = _dist(pred_c, det_c)

    if dist > 300:  # hard gating
        return float("inf")

    new_v = (det_c[0] - centers[tid][0], det_c[1] - centers[tid][1])
    old_v = velocities.get(tid, (0, 0))
    dir_consistency = _cosine_dir(old_v, new_v)

    cost = (
        (1 - iou) * 0.45 +
        (dist / 300) * 0.35 +
        (1 - dir_consistency) * 0.20
    )

    return cost


# -------------------------------------
# GREEDY GLOBAL ASSIGNMENT
# (Hungarian-like without dependency)
# -------------------------------------
def _global_assign(costs):
    matches = []
    used_tracks = set()
    used_dets = set()

    flat = sorted(
        [(c, t, d) for t, row in costs.items() for d, c in row.items()],
        key=lambda x: x[0]
    )

    for cost, tid, did in flat:
        if cost == float("inf"):
            continue
        if tid in used_tracks or did in used_dets:
            continue
        used_tracks.add(tid)
        used_dets.add(did)
        matches.append((tid, did))

    return matches, used_tracks, used_dets


# -------------------------------------
# MAIN TRACKER
# -------------------------------------
def track_vehicles(detections):
    """
    Advanced vehicle tracker using:
    - Motion prediction
    - Global cost assignment
    - Velocity direction consistency
    - Track confidence estimation
    """

    global _next_id

    updated_tracks = {}
    det_boxes = [d[:4] for d in detections]

    # ---------------------------------
    # BUILD COST MATRIX
    # ---------------------------------
    cost_matrix = defaultdict(dict)
    for tid in tracks:
        for i, box in enumerate(det_boxes):
            cost_matrix[tid][i] = _compute_cost(tid, box)

    matches, used_tracks, used_dets = _global_assign(cost_matrix)

    # ---------------------------------
    # UPDATE MATCHED TRACKS
    # ---------------------------------
    for tid, did in matches:
        box = det_boxes[did]
        
        # Exponential Moving Average (EMA) Coordinate Smoothing to stabilize bounding box jitter
        prev_box = tracks[tid]
        alpha = 0.65  # Smoothing factor (higher=more responsive, lower=smoother)
        smoothed_box = [
            int(alpha * box[0] + (1 - alpha) * prev_box[0]),
            int(alpha * box[1] + (1 - alpha) * prev_box[1]),
            int(alpha * box[2] + (1 - alpha) * prev_box[2]),
            int(alpha * box[3] + (1 - alpha) * prev_box[3]),
        ]
        
        c = _center(smoothed_box)

        vx = c[0] - centers[tid][0]
        vy = c[1] - centers[tid][1]

        updated_tracks[tid] = smoothed_box
        centers[tid] = c
        velocities[tid] = (vx, vy)
        history[tid].append(c)

        confirm_counter[tid] += 1
        lost_counter[tid] = 0

        track_confidence[tid] = min(1.0, confirm_counter[tid] / MIN_TRACK_CONFIRM)

        if confirm_counter[tid] >= MIN_TRACK_CONFIRM:
            track_state[tid] = CONFIRMED

    # ---------------------------------
    # CREATE NEW TRACKS
    # ---------------------------------
    for i, box in enumerate(det_boxes):
        if i in used_dets:
            continue

        tid = _next_id
        _next_id += 1

        c = _center(box)

        tracks[tid] = box
        updated_tracks[tid] = box
        centers[tid] = c
        velocities[tid] = (0, 0)
        history[tid].append(c)

        track_state[tid] = TENTATIVE
        confirm_counter[tid] = 1
        lost_counter[tid] = 0
        track_confidence[tid] = 0.2

    # ---------------------------------
    # HANDLE LOST TRACKS
    # ---------------------------------
    for tid in list(tracks.keys()):
        if tid not in updated_tracks:
            lost_counter[tid] += 1
            track_state[tid] = LOST

            if lost_counter[tid] > MAX_TRACK_LOST:
                tracks.pop(tid, None)
                centers.pop(tid, None)
                velocities.pop(tid, None)
                history.pop(tid, None)
                confirm_counter.pop(tid, None)
                lost_counter.pop(tid, None)
                track_state.pop(tid, None)
                track_confidence.pop(tid, None)

    tracks.clear()
    tracks.update(updated_tracks)

    # ---------------------------------
    # RETURN CONFIRMED TRACKS ONLY
    # ---------------------------------
    return {
        tid: tracks[tid]
        for tid in tracks
        if track_state.get(tid) == CONFIRMED
    }
