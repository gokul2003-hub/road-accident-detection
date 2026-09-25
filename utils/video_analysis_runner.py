from __future__ import annotations

import math
import os
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Optional

import cv2

import visualization
from models.accident_detector import detect_accident, reset_accident_state
from models.risk_estimator import (
    extract_risk_features,
    predict_risk_ml,
    reset_risk_state,
)
from models.severity_estimator import load_severity_model, predict_severity_from_damage
from models.speed_estimator import estimate_speed, reset_speed_state
from models.state_engine import AccidentStateEngine
from models.tare_ml import load_trained_model
from models.tracker import reset_tracker_state, track_vehicles
from models.trajectory import POSITION_HISTORY, TrajectoryPredictor, reset_trajectory_state
from models.vehicle_detector import detect_vehicles, reset_detector_state
from alerts.alert_manager import dispatch_emergency_alert


@dataclass
class AnalysisSettings:
    width: int = 800
    height: int = 600
    resize_interpolation: str = "linear"
    process_every_n_frames: int = 1

    impact_accident_threshold: float = 0.45
    near_miss_distance: int = 150

    risk_event_threshold: int = 70
    risk_event_cooldown_frames: int = 60
    prediction_hit_threshold: int = 50
    pre_accident_window: int = 30

    output_video_path: Optional[str] = None


OnFrame = Callable[[int, "cv2.Mat"], None]
OnMetrics = Callable[[dict], None]
OnEvent = Callable[[dict], None]


def _interp(name: str):
    name = (name or "").strip().lower()
    if name == "area":
        return cv2.INTER_AREA
    if name == "nearest":
        return cv2.INTER_NEAREST
    return cv2.INTER_LINEAR


def _smooth(buf: deque, value: float) -> int:
    buf.append(float(value))
    return int(sum(buf) / len(buf))


def _euclidean(p1, p2) -> float:
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def _reset_runtime_state():
    reset_detector_state()
    reset_tracker_state()
    reset_trajectory_state()
    reset_accident_state()
    reset_risk_state()
    reset_speed_state()


def _build_video_writer(path: Optional[str], fps: float, width: int, height: int):
    if not path:
        return None, None

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        output_path.unlink()

    # Use browser-compatible H.264 codec (which utilizes Cisco OpenH264 on Windows)
    fourcc = cv2.VideoWriter_fourcc(*"H264")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to create processed video: {output_path}")
    return writer, str(output_path)


def draw_vehicle_label(frame, vid, bbox, speed, damage):
    x1, y1, x2, y2 = bbox
    label = f"ID:{vid} | {int(speed)} km/h | Damage:{damage}%"

    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.3
    thickness = 1
    (tw, th), _ = cv2.getTextSize(label, font, scale, thickness)

    y1_label = max(0, y1 - th - 8)
    y2_label = y1_label + th + 6

    cv2.rectangle(frame, (x1, y1_label), (x1 + tw + 6, y2_label), (0, 0, 0), -1)

    if damage < 20:
        color = (0, 255, 0)
    elif damage < 60:
        color = (0, 255, 255)
    else:
        color = (0, 0, 255)

    cv2.putText(frame, label, (x1 + 3, y2_label - 3), font, scale, color, thickness)


def run_video_analysis(
    video_path: str,
    settings: AnalysisSettings,
    on_frame: Optional[OnFrame] = None,
    on_metrics: Optional[OnMetrics] = None,
    on_event: Optional[OnEvent] = None,
    task_id: int = 0,
):
    _reset_runtime_state()

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    source_frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    interp = _interp(settings.resize_interpolation)
    process_stride = max(1, int(settings.process_every_n_frames or 1))
    output_fps = max(1.0, fps / process_stride)

    writer = None
    output_video_path = None
    try:
        writer, output_video_path = _build_video_writer(
            settings.output_video_path,
            output_fps,
            settings.width,
            settings.height,
        )

        trajectory_predictor = TrajectoryPredictor()
        state_engine = AccidentStateEngine()
        risk_model = load_trained_model()
        load_severity_model()

        risk_buffer = deque(maxlen=6)
        near_miss_buffer = deque(maxlen=6)
        pre_accident_risk = deque(maxlen=max(1, settings.pre_accident_window))

        speed_memory: Dict[int, float] = {}
        damage_percentage: Dict[int, int] = {}
        latched_impact_info: Dict = {}
        seen_vehicle_ids = set()

        predictive_hits = 0
        predictive_misses = 0
        risk_events = 0
        accident_events = 0
        last_risk_event_frame = -10**9
        peak_risk = 0

        source_frame_index = 0
        processed_frames = 0

        while True:
            ok, frame = cap.read()
            if not ok:
                break

            if process_stride > 1 and (source_frame_index % process_stride) != 0:
                source_frame_index += 1
                continue

            frame = cv2.resize(frame, (settings.width, settings.height), interpolation=interp)
            processed_frames += 1

            detections = detect_vehicles(frame)
            tracks = track_vehicles(detections)
            seen_vehicle_ids.update(tracks.keys())

            centers = {
                vid: ((b[0] + b[2]) // 2, (b[1] + b[3]) // 2)
                for vid, b in tracks.items()
            }

            accels_memory = {}
            for vid, center in centers.items():
                speed, accel, _ = estimate_speed(vid, center, fps=fps)
                speed_memory[vid] = speed
                accels_memory[vid] = accel

            trajectory_predictor.update(centers)
            future_paths = trajectory_predictor.predict()

            scene_features = extract_risk_features(centers, future_paths, speed_memory, accels_memory)
            raw_risk = predict_risk_ml(scene_features, risk_model)
            risk = _smooth(risk_buffer, raw_risk)
            peak_risk = max(peak_risk, int(risk))
            pre_accident_risk.append(int(risk))

            # Compute Dynamic XAI Local Perturbation Attributions (SHAP Approximation)
            attributions = {}
            if len(centers) >= 2:
                attr_map = {
                    "Proximity": [0, 8],
                    "Path Collision": [1, 9],
                    "Closing Speed": [3, 11],
                    "Deceleration": [5, 13],
                    "Approach Angle": [6, 14]
                }
                base_prob = raw_risk / 100.0
                deltas = {}
                total_delta = 0.0
                
                for name, idxs in attr_map.items():
                    perturbed_features = scene_features.copy()
                    for idx in idxs:
                        perturbed_features[idx] = 0.0
                        perturbed_features[idx + 16] = 0.0
                        
                    perturbed_risk = predict_risk_ml(perturbed_features, risk_model)
                    perturbed_prob = perturbed_risk / 100.0
                    delta = max(0.0, base_prob - perturbed_prob)
                    deltas[name] = delta
                    total_delta += delta
                    
                for name in attr_map.keys():
                    if total_delta > 1e-4:
                        attributions[name] = max(0.05, min(1.0, (deltas[name] / total_delta) * (risk / 100.0) * 1.5))
                    else:
                        attributions[name] = float(scene_features[attr_map[name][0]])

            near_scores = []
            ids = list(centers.keys())
            for i in range(len(ids)):
                for j in range(i + 1, len(ids)):
                    distance = _euclidean(centers[ids[i]], centers[ids[j]])
                    if distance < settings.near_miss_distance:
                        score = int(
                            (settings.near_miss_distance - distance)
                            / settings.near_miss_distance
                            * 100
                        )
                        near_scores.append(score)
            near_miss = _smooth(near_miss_buffer, max(near_scores) if near_scores else 0)

            vision_accident, impact_info = detect_accident(tracks, POSITION_HISTORY)
            accident_detected = bool(vision_accident) and bool(impact_info) and float(
                impact_info.get("impact_strength", 0.0)
            ) >= float(settings.impact_accident_threshold)

            new_accident = False
            if accident_detected and not latched_impact_info:
                new_accident = True
                latched_impact_info = dict(impact_info or {})
                peak_pre_risk = max(pre_accident_risk) if pre_accident_risk else 0
                if peak_pre_risk >= int(settings.prediction_hit_threshold):
                    predictive_hits += 1
                else:
                    predictive_misses += 1

            if accident_detected:
                near_miss = 100
                risk = max(int(risk), 85)

            state = state_engine.update(risk, near_miss, accident_detected)
            if state == "SAFE":
                latched_impact_info = {}

            impact_strength = latched_impact_info.get("impact_strength", 0)
            impact_pair = latched_impact_info.get("pair", [])
            for vid in tracks.keys():
                role = "direct" if vid in impact_pair else "secondary"
                if accident_detected:
                    if impact_strength < 0.35:
                        damage = 15
                    elif impact_strength < 0.55:
                        damage = 40
                    else:
                        damage = 75
                    if role == "secondary":
                        damage = int(damage * 0.6)
                else:
                    damage = 0
                damage_percentage[vid] = damage

            max_damage = max(damage_percentage.values()) if damage_percentage else 0
            severity = predict_severity_from_damage(max_damage, latched_impact_info)

            if risk >= settings.risk_event_threshold and (
                source_frame_index - last_risk_event_frame
            ) >= settings.risk_event_cooldown_frames:
                last_risk_event_frame = source_frame_index
                risk_events += 1
                # Dispatch real-time emergency telemetry warning to smart city MQTT grid
                dispatch_emergency_alert("HIGH RISK INTERACTION", task_id, int(risk), "LOW", {"near_miss": int(near_miss)})
                if on_event is not None:
                    on_event(
                        {
                            "type": "RISK",
                            "frame": int(source_frame_index),
                            "message": f"High risk detected: {int(risk)}%",
                            "risk": int(risk),
                            "near_miss": int(near_miss),
                        }
                    )

            if new_accident:
                accident_events += 1
                # Dispatch critical crash event alert to emergency SMS and MQTT V2X channels
                severity_map = {"NORMAL ACCIDENT": "LOW", "MEDIUM ACCIDENT": "MEDIUM", "HIGH ACCIDENT": "SEVERE"}
                emergency_severity = severity_map.get(severity, "LOW")
                dispatch_emergency_alert("COLLISION EVENT", task_id, int(risk), emergency_severity, latched_impact_info)
                if on_event is not None:
                    on_event(
                        {
                            "type": "ACCIDENT",
                            "frame": int(source_frame_index),
                            "message": "Accident detected",
                            "risk": int(risk),
                            "impact_info": dict(impact_info or {}),
                        }
                    )

            visualization.draw_dashboard(frame, state, risk, near_miss, severity)
            visualization.draw_xai_panel(frame, scene_features, attributions=attributions)
            visualization.draw_vehicles(frame, tracks, damage_percentage, state)
            for vid, bbox in tracks.items():
                draw_vehicle_label(
                    frame,
                    vid,
                    bbox,
                    speed_memory.get(vid, 0),
                    damage_percentage.get(vid, 0),
                )

            if state in ("IMMINENT", "ACCIDENT"):
                try:
                    visualization.draw_trajectories(frame, future_paths)
                except Exception:
                    pass

            if writer is not None:
                writer.write(frame)

            if on_metrics is not None:
                total_predictions = predictive_hits + predictive_misses
                predictive_accuracy = (
                    round((predictive_hits / total_predictions) * 100.0, 2)
                    if total_predictions
                    else 0.0
                )
                on_metrics(
                    {
                        "frame": int(source_frame_index),
                        "processed_frames": int(processed_frames),
                        "fps": float(fps),
                        "risk": int(risk),
                        "near_miss": int(near_miss),
                        "state": str(state),
                        "severity": str(severity),
                        "accident": bool(accident_detected),
                        "impact_info": dict(impact_info or {}),
                        "current_vehicles": int(len(tracks)),
                        "unique_vehicles": int(len(seen_vehicle_ids)),
                        "risk_events": int(risk_events),
                        "accident_events": int(accident_events),
                        "predictive_hits": int(predictive_hits),
                        "predictive_misses": int(predictive_misses),
                        "predictive_accuracy": float(predictive_accuracy),
                        "peak_risk": int(peak_risk),
                    }
                )

            if on_frame is not None:
                on_frame(source_frame_index, frame)

            source_frame_index += 1

        total_predictions = predictive_hits + predictive_misses
        predictive_accuracy = (
            round((predictive_hits / total_predictions) * 100.0, 2)
            if total_predictions
            else 0.0
        )

        return {
            "fps": float(fps),
            "source_frames": int(source_frame_count or source_frame_index),
            "processed_frames": int(processed_frames),
            "unique_vehicles": int(len(seen_vehicle_ids)),
            "risk_events": int(risk_events),
            "accident_events": int(accident_events),
            "predictive_hits": int(predictive_hits),
            "predictive_misses": int(predictive_misses),
            "predictive_accuracy": float(predictive_accuracy),
            "peak_risk": int(peak_risk),
            "output_video": output_video_path,
        }
    finally:
        cap.release()
        if writer is not None:
            writer.release()
