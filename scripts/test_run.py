import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from database import Event, SessionLocal, VideoTask, init_db
from tasks import process_video_task


def main():
    init_db()

    video_path = "data/videos/test_video.mp4"
    if not os.path.exists(video_path):
        print(f"Error: Video file not found at {video_path}")
        return

    db = SessionLocal()
    new_task = VideoTask(filename=os.path.basename(video_path))
    db.add(new_task)
    db.commit()
    task_id = new_task.id
    db.close()

    print("Creating a new video task...")
    print(f"Task created with ID: {task_id}")

    print("Starting video processing (this may take a minute)...")
    result = process_video_task(task_id, video_path)
    print(f"Task result: {result}")

    db = SessionLocal()
    task = db.query(VideoTask).filter(VideoTask.id == task_id).first()
    print(f"Status: {task.status}")
    print(f"Total Vehicles: {task.total_vehicles}")
    print(f"High Risk Count: {task.high_risk_count}")
    print(f"Accidents Detected: {task.accidents_detected}")
    print(f"Predictive Accuracy: {task.predictive_accuracy:.2f}%")
    print(f"Processed Frames: {task.processed_frames}")
    print(f"Output Video: {task.output_video}")

    events = db.query(Event).filter(Event.task_id == task_id).all()
    print(f"\nEvents logged: {len(events)}")
    for event in events:
        print(f"[{event.time}] {event.type}: {event.message}")

    db.close()


if __name__ == "__main__":
    main()
