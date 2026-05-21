# =====================================
# vehicle_detector.py
# Upgraded YOLOv8 Vehicle Detector (GPU/CUDA Aware)
# =====================================

import os
import torch
import numpy as np
from collections import defaultdict, deque
from ultralytics import YOLO
from config import YOLO_MODEL_PATH

# ------------------------------------------------
# VEHICLE CLASSES (COCO)
# ------------------------------------------------
# car=2, motorcycle=3, bus=5, truck=7
VEHICLE_CLASSES = [2, 3, 5, 7]

# ------------------------------------------------
# SAFE YOLO MODEL LOADING WITH CUDA GPU AUTO-SELECT
# ------------------------------------------------
def load_yolo_model():
    """
    Loads YOLO safely. Auto-detects and binds to PyTorch CUDA GPU if available.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"ℹ️ YOLOv8 Device Select: {device.upper()}", flush=True)
    try:
        yolo_model = YOLO(YOLO_MODEL_PATH)
        yolo_model.to(device)
        return yolo_model
    except Exception as e:
        print(f"❌ YOLO load failed with {YOLO_MODEL_PATH}: {e}", flush=True)
        print("🔁 Falling back to auto-downloading yolov8s.pt...", flush=True)
        try:
            yolo_model = YOLO("yolov8s.pt")
            yolo_model.to(device)
            return yolo_model
        except Exception as e2:
            print(f"❌ Fallback failed: {e2}", flush=True)
            yolo_model = YOLO("yolov8n.pt")
            yolo_model.to(device)
            return yolo_model

# Load model ONCE
model = load_yolo_model()

# ------------------------------------------------
# ADVANCED PARAMETERS
# ------------------------------------------------
BASE_CONF = 0.35
MAX_ASPECT_RATIO = 4.5
FRAME_MEMORY = 5
MIN_PERSISTENCE = 2

# class_id : (min_area, confidence_boost)
CLASS_RULES = {
    2: (900, 1.0),     # car
    3: (600, 1.05),    # motorcycle
    5: (1500, 0.95),   # bus
    7: (1300, 0.95)    # truck
}

# ------------------------------------------------
# TEMPORAL MEMORY
# ------------------------------------------------
confidence_memory = defaultdict(lambda: deque(maxlen=FRAME_MEMORY))
persistence_counter = defaultdict(int)


def reset_detector_state():
    confidence_memory.clear()
    persistence_counter.clear()


def detect_vehicles(frame):
    """
    YOLOv8 vehicle detection with:
    ✔ GPU CUDA execution
    ✔ temporal smoothing
    ✔ dynamic distance-aware scale boost
    ✔ shape validation
    ✔ persistence filtering
    """

    detections = []

    # Get the inference device
    device = "cuda" if torch.cuda.is_available() else "cpu"

    results = model(
        frame,
        conf=0.30,  # Lower raw confidence to detect distant/obscured objects
        iou=0.45,
        imgsz=416,  # Frame sizing for faster processing
        device=device,
        verbose=False
    )[0]

    if results.boxes is None:
        return detections

    for box in results.boxes:
        cls_id = int(box.cls[0])
        raw_conf = float(box.conf[0])

        if cls_id not in VEHICLE_CLASSES:
            continue

        x1, y1, x2, y2 = map(int, box.xyxy[0])
        w, h = x2 - x1, y2 - y1
        area = w * h

        # ---------------------------
        # CLASS-AWARE FILTERING
        # ---------------------------
        min_area, conf_boost = CLASS_RULES.get(cls_id, (800, 1.0))
        conf = raw_conf * conf_boost

        if area < min_area:
            continue

        # ---------------------------
        # DYNAMIC SCALE CALIBRATION (DISTANCE BOOST)
        # ---------------------------
        # Small area (area < 2500 px) implies distance. We apply a progressive confidence boost.
        if area < 2500:
            scale_boost = 1.0 + (1.0 - (area / 2500.0)) * 0.15
            conf = conf * scale_boost

        # ---------------------------
        # SHAPE VALIDATION
        # ---------------------------
        aspect_ratio = max(w / (h + 1e-6), h / (w + 1e-6))
        if aspect_ratio > MAX_ASPECT_RATIO:
            continue

        # ---------------------------
        # TEMPORAL CONFIDENCE SMOOTHING
        # ---------------------------
        key = (cls_id, x1 // 50, y1 // 50)
        confidence_memory[key].append(conf)
        avg_conf = sum(confidence_memory[key]) / len(confidence_memory[key])

        # ---------------------------
        # PERSISTENCE CHECK
        # ---------------------------
        if avg_conf > BASE_CONF:
            persistence_counter[key] += 1
        else:
            persistence_counter[key] = 0

        if persistence_counter[key] < MIN_PERSISTENCE:
            continue

        detections.append(
            (x1, y1, x2, y2, round(avg_conf, 3), cls_id)
        )

    return detections
