import os
import subprocess
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from database import SessionLocal, VideoTask, init_db
from tasks import process_video_task


def run_cli(video_path):
    proc = subprocess.run(
        [sys.executable, "main.py", "--video", video_path, "--output", "outputs/cli_eval.mp4"],
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.returncode, proc.stdout, proc.stderr


def run_web_task(video_path):
    db = SessionLocal()
    task = VideoTask(filename=os.path.basename(video_path))
    db.add(task)
    db.commit()
    task_id = task.id
    db.close()

    summary = process_video_task(task_id, video_path)

    db = SessionLocal()
    task = db.query(VideoTask).filter(VideoTask.id == task_id).first()
    task_data = {
        "status": task.status,
        "total_vehicles": task.total_vehicles,
        "high_risk_count": task.high_risk_count,
        "accidents_detected": task.accidents_detected,
        "predictive_hits": task.predictive_hits,
        "predictive_misses": task.predictive_misses,
        "predictive_accuracy": task.predictive_accuracy,
        "processed_frames": task.processed_frames,
        "output_video": task.output_video,
    }
    db.close()
    return summary, task_data


def main():
    init_db()
    video_path = "data/videos/test_video.mp4"

    print("\n" + "=" * 50)
    print("PROJECT EVALUATION START")
    print("=" * 50)

    print("\nRunning CLI pipeline...")
    cli_rc, cli_stdout, cli_stderr = run_cli(video_path)
    print(cli_stdout.strip())
    if cli_stderr.strip():
        print("\nCLI stderr:")
        print(cli_stderr.strip())

    print("\nRunning web pipeline...")
    web_summary, web_task = run_web_task(video_path)
    print(f"Task summary: {web_summary}")
    print(f"Task DB row: {web_task}")

    print("\nComparison")
    print(f"CLI exit code: {cli_rc}")
    print(f"Website status: {web_task['status']}")
    print(f"Website predictive accuracy: {web_task['predictive_accuracy']:.2f}%")
    print(f"Website accidents detected: {web_task['accidents_detected']}")
    print(f"Website high risk events: {web_task['high_risk_count']}")


if __name__ == "__main__":
    main()
