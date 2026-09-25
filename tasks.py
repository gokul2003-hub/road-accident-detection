import datetime
import os

import cv2
import numpy as np
from celery import Celery

from database import Event, SessionLocal, VideoTask, init_db
from utils.video_analysis_runner import AnalysisSettings, run_video_analysis

# NOTE: This file delegates core analysis to utils/video_analysis_runner.py

celery_app = Celery("tasks", broker="filesystem://", backend="rpc://")

celery_app.conf.update(
    broker_transport_options={
        "data_folder_in": "broker/in",
        "data_folder_out": "broker/out",
        "data_folder_processed": "broker/processed",
    },
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,
)

FRAME_CACHE = {}
TASK_METRICS_CACHE = {}

PROCESSED_FOLDER = "processed_frames"
SNAPSHOT_FOLDER = "snapshots"
OUTPUT_FOLDER = "outputs"

os.makedirs(PROCESSED_FOLDER, exist_ok=True)
os.makedirs(SNAPSHOT_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)


def send_notification(event_type, message):
    print(f"NOTIFICATION [{event_type}]: {message}")


@celery_app.task(name="process_video_task")
def process_video_task(task_id, video_path):
    db = SessionLocal()
    task = db.query(VideoTask).filter(VideoTask.id == task_id).first()
    if not task:
        db.close()
        return {"error": "Task not found"}

    task.status = "PROCESSING"
    db.commit()

    settings = AnalysisSettings(
        width=int(os.getenv("INFERENCE_WIDTH", "800")),
        height=int(os.getenv("INFERENCE_HEIGHT", "600")),
        resize_interpolation=os.getenv("RESIZE_INTERPOLATION", "linear"),
        process_every_n_frames=int(os.getenv("PROCESS_EVERY_N_FRAMES", "1")),
        impact_accident_threshold=float(os.getenv("IMPACT_ACCIDENT_THRESHOLD", "0.45")),
        near_miss_distance=int(os.getenv("NEAR_MISS_DISTANCE", "150")),
        risk_event_threshold=int(os.getenv("RISK_EVENT_THRESHOLD", "70")),
        risk_event_cooldown_frames=int(os.getenv("RISK_EVENT_COOLDOWN_FRAMES", "60")),
        prediction_hit_threshold=int(os.getenv("PREDICTION_HIT_THRESHOLD", "50")),
        pre_accident_window=int(os.getenv("PRE_ACCIDENT_WINDOW", "30")),
        output_video_path=os.path.join(OUTPUT_FOLDER, f"task_{task_id}.mp4"),
    )

    def on_metrics(metrics: dict):
        task.total_vehicles = int(metrics.get("unique_vehicles", 0))
        task.high_risk_count = int(metrics.get("risk_events", 0))
        task.accidents_detected = int(metrics.get("accident_events", 0))
        task.predictive_hits = int(metrics.get("predictive_hits", 0))
        task.predictive_misses = int(metrics.get("predictive_misses", 0))
        task.predictive_accuracy = float(metrics.get("predictive_accuracy", 0.0))
        task.processed_frames = int(metrics.get("processed_frames", 0))
        task.fps = float(metrics.get("fps", task.fps or 30.0))

        TASK_METRICS_CACHE[task_id] = {
            "frame": int(metrics.get("frame", 0)),
            "latest_risk": int(metrics.get("risk", 0)),
            "latest_state": str(metrics.get("state", "")),
            "latest_severity": str(metrics.get("severity", "")),
            "current_vehicles": int(metrics.get("current_vehicles", 0)),
            "unique_vehicles": int(metrics.get("unique_vehicles", 0)),
            "predictive_accuracy": float(metrics.get("predictive_accuracy", 0.0)),
        }

        if int(metrics.get("processed_frames", 0)) % 30 == 0:
            db.commit()

    def on_event(event: dict):
        snapshot_name = None
        if event.get("type") == "ACCIDENT" and task_id in FRAME_CACHE:
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            snapshot_name = f"accident_{task_id}_{timestamp}.jpg"
            arr = np.frombuffer(FRAME_CACHE[task_id], dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img is not None:
                cv2.imwrite(os.path.join(SNAPSHOT_FOLDER, snapshot_name), img)

        ev = Event(
            task_id=task_id,
            time=datetime.datetime.now().strftime("%H:%M:%S"),
            type=str(event.get("type", "INFO")),
            message=str(event.get("message", "")),
            snapshot=snapshot_name,
        )
        db.add(ev)
        send_notification(ev.type, ev.message)

    def on_frame(_idx: int, frame_proc):
        ret_enc, buffer = cv2.imencode(
            ".jpg",
            frame_proc,
            [cv2.IMWRITE_JPEG_QUALITY, 70],
        )
        if ret_enc:
            FRAME_CACHE[task_id] = buffer.tobytes()

    try:
        summary = run_video_analysis(
            video_path,
            settings=settings,
            on_frame=on_frame,
            on_metrics=on_metrics,
            on_event=on_event,
            task_id=task_id,
        )

        task.fps = float(summary.get("fps", 30.0))
        task.total_vehicles = int(summary.get("unique_vehicles", 0))
        task.high_risk_count = int(summary.get("risk_events", 0))
        task.accidents_detected = int(summary.get("accident_events", 0))
        task.predictive_hits = int(summary.get("predictive_hits", 0))
        task.predictive_misses = int(summary.get("predictive_misses", 0))
        task.predictive_accuracy = float(summary.get("predictive_accuracy", 0.0))
        task.processed_frames = int(summary.get("processed_frames", 0))
        task.output_video = summary.get("output_video")
        task.status = "COMPLETED"
        db.commit()
        db.close()
        return summary
    except Exception as exc:
        task.status = "FAILED"
        db.commit()
        db.close()
        return {"error": str(exc)}


if __name__ == "__main__":
    init_db()
