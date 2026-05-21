# ================================
# config.py
# Global Configuration for ML-STAD
# ================================

# ---------- VIDEO ----------
VIDEO_PATH = "data/videos/test_video.mp4"

# ---------- YOLO ----------
YOLO_MODEL_PATH = "yolov8s.pt"
VEHICLE_CLASSES = [2, 3, 5, 7]   # car, motorcycle, bus, truck

# ---------- TRACKING ----------
MAX_TRACK_LOST = 30             # frames before ID is dropped
MIN_TRACK_CONFIRM = 3           # frames before ID is trusted

# ---------- TRAJECTORY ----------
TRAJECTORY_HISTORY = 8          # past points stored per vehicle
FUTURE_PRED_STEPS = 5

# ---------- RISK LEVELS ----------
RISK_LOW_MAX = 20
RISK_MEDIUM_MAX = 60
RISK_HIGH_MAX = 85

# ---------- NEAR MISS ----------
NEAR_MISS_LOW = 20
NEAR_MISS_MEDIUM = 50
NEAR_MISS_HIGH = 75

# ---------- ACCIDENT ----------
IMPACT_MOTION_THRESHOLD = 60    # sudden motion change
OVERLAP_IOU_THRESHOLD = 0.15

# ---------- DAMAGE ----------
DAMAGE_SCALE = 3                # impact → damage factor
MAX_DAMAGE = 100

# ---------- STATE ENGINE ----------
POST_ACCIDENT_FRAMES = 30       # frames before POST state

# ---------- DISPLAY ----------
FONT = 0                        # cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE = 0.4
FONT_THICKNESS = 1

# ---------- COLORS (BGR) ----------
COLOR_SAFE = (0, 255, 0)
COLOR_IMMINENT = (0, 255, 255)
COLOR_ACCIDENT = (0, 0, 255)
COLOR_TEXT = (255, 255, 255)
