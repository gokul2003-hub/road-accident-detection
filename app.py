import os
import cv2
import time
import threading
from flask import Flask, render_template, request, Response, url_for, redirect, jsonify, send_from_directory
from werkzeug.utils import secure_filename
from database import SessionLocal, VideoTask, Event, ProcessedFrame, init_db
from tasks import process_video_task, FRAME_CACHE

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['SNAPSHOT_FOLDER'] = 'snapshots'
app.config['PROCESSED_FOLDER'] = 'processed_frames'
app.config['OUTPUT_FOLDER'] = 'outputs'
app.config['MAX_CONTENT_LENGTH'] = 100 * 1024 * 1024  # 100MB limit
app.config['USE_CELERY'] = False # Default to Threading for easier local run

# Ensure directories exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['SNAPSHOT_FOLDER'], exist_ok=True)
os.makedirs(app.config['PROCESSED_FOLDER'], exist_ok=True)
os.makedirs(app.config['OUTPUT_FOLDER'], exist_ok=True)

# Initialize Database
init_db()

@app.route('/')
def index():
    db = SessionLocal()
    tasks = db.query(VideoTask).order_by(VideoTask.created_at.desc()).all()
    completed_tasks = [task for task in tasks if task.status == 'COMPLETED']
    accuracy_values = [float(task.predictive_accuracy or 0.0) for task in completed_tasks if task.predictive_accuracy is not None]
    summary = {
        "total_tasks": len(tasks),
        "processing_tasks": sum(1 for task in tasks if task.status == 'PROCESSING'),
        "completed_tasks": len(completed_tasks),
        "incident_total": sum(int(task.accidents_detected or 0) for task in tasks),
        "avg_accuracy": round(sum(accuracy_values) / len(accuracy_values), 1) if accuracy_values else 0.0,
    }
    db.close()
    return render_template('index.html', tasks=tasks, summary=summary)

@app.route('/upload', methods=['POST'])
def upload_video():
    if 'video' not in request.files:
        return redirect(url_for('index'))
    file = request.files['video']
    if file.filename == '':
        return redirect(url_for('index'))
    if file:
        filename = secure_filename(file.filename)
        video_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(video_path)
        
        # Create a database task
        db = SessionLocal()
        # Store FPS early so MJPEG stream can throttle correctly
        fps = 30.0
        try:
            cap = cv2.VideoCapture(video_path)
            if cap.isOpened():
                fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
            cap.release()
        except Exception:
            fps = 30.0

        new_task = VideoTask(filename=filename, fps=fps)
        db.add(new_task)
        db.commit()
        task_id = new_task.id
        db.close()

        # Background processing
        if app.config['USE_CELERY']:
            process_video_task.delay(task_id, video_path)
        else:
            # Use threading for local run without Celery
            thread = threading.Thread(target=process_video_task, args=(task_id, video_path))
            thread.daemon = True
            thread.start()

        return redirect(url_for('task_status_page', task_id=task_id))

@app.route('/task/<int:task_id>')
def task_status_page(task_id):
    db = SessionLocal()
    task = db.query(VideoTask).filter(VideoTask.id == task_id).first()
    db.close()
    if not task:
        return "Task not found", 404
    return render_template('task_status.html', task=task)

@app.route('/api/task/<int:task_id>/status')
def get_task_status(task_id):
    db = SessionLocal()
    task = db.query(VideoTask).filter(VideoTask.id == task_id).first()
    if not task:
        db.close()
        return jsonify({"error": "Task not found"}), 404
    
    events = db.query(Event).filter(Event.task_id == task_id).order_by(Event.id.desc()).all()
    event_list = [{"time": e.time, "type": e.type, "message": e.message, "snapshot": e.snapshot} for e in events]
    
    status_data = {
        "status": task.status,
        "total_vehicles": task.total_vehicles,
        "high_risk_count": task.high_risk_count,
        "accidents_detected": task.accidents_detected,
        "predictive_hits": task.predictive_hits,
        "predictive_misses": task.predictive_misses,
        "predictive_accuracy": task.predictive_accuracy,
        "processed_frames": task.processed_frames,
        "output_video": task.output_video,
        "output_video_url": url_for('get_processed_video', filename=os.path.basename(task.output_video)) if task.output_video else None,
        "events": event_list
    }
    db.close()
    return jsonify(status_data)

def stream_processed_frames(task_id):
    db = SessionLocal()
    frame_index = 0
    
    # Throttle streaming to normal video speed (FPS).
    # Processing may run faster than real-time; without throttling the browser playback looks sped up.
    fps_multiplier = float(os.getenv("STREAM_FPS_MULT", "1.0") or 1.0)
    target_fps = 30.0
    frame_interval = 1.0 / target_fps

    def refresh_fps():
        nonlocal target_fps, frame_interval
        try:
            task = db.query(VideoTask).filter(VideoTask.id == task_id).first()
            fps = float(task.fps) if task and task.fps else 30.0
            target_fps = max(1.0, min(60.0, fps * fps_multiplier))
            frame_interval = 1.0 / target_fps
        except Exception:
            target_fps = 30.0
            frame_interval = 1.0 / target_fps

    refresh_fps()
    last_fps_refresh = time.time()

    last_frame_bytes = None
    
    while True:
        # 1. Check RAM Cache First (Zero Latency Path)
        if task_id in FRAME_CACHE:
            frame_bytes = FRAME_CACHE[task_id]
            if frame_bytes != last_frame_bytes:
                # Refresh FPS periodically (task.fps may be set/updated during processing)
                now = time.time()
                if now - last_fps_refresh > 2.0:
                    refresh_fps()
                    last_fps_refresh = now

                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
                last_frame_bytes = frame_bytes
                # Throttle to normal speed
                time.sleep(frame_interval)
                continue
            else:
                # Cache hasn't updated yet, wait a bit
                time.sleep(min(0.05, frame_interval))
                continue

        # 2. Check Task Status
        task_status = db.query(VideoTask.status).filter(VideoTask.id == task_id).first()
        if task_status and task_status[0] in ('COMPLETED', 'FAILED'):
            break
        
        # Idle wait for first frame to appear in cache
        time.sleep(0.1)
        
    db.close()

@app.route('/video_feed/<int:task_id>')
def video_feed(task_id):
    return Response(stream_processed_frames(task_id),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/snapshots/<path:filename>')
def get_snapshot(filename):
    return send_from_directory(app.config['SNAPSHOT_FOLDER'], filename)

@app.route('/processed_videos/<path:filename>')
def get_processed_video(filename):
    return send_from_directory(app.config['OUTPUT_FOLDER'], filename)

if __name__ == '__main__':
    # Disable reloader: it spawns a second process that breaks background threads and in-memory caches.
    app.run(debug=True, host='0.0.0.0', port=5000, use_reloader=False)
