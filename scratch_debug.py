import os
import sys
import cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.video_analysis_runner import run_video_analysis, AnalysisSettings
from models.accident_detector import detect_accident, reset_accident_state
from models.tracker import track_vehicles, reset_tracker_state
from models.vehicle_detector import detect_vehicles, reset_detector_state

# Let's inspect frames 300-356 directly to see what detections and tracking tracks are active!
video_path = os.path.join("data", "videos", "test_video.mp4")
cap = cv2.VideoCapture(video_path)
fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)

# Fast forward to frame 290
cap.set(cv2.CAP_PROP_POS_FRAMES, 290)

from models.trajectory import POSITION_HISTORY, TrajectoryPredictor, reset_trajectory_state

reset_detector_state()
reset_tracker_state()
reset_trajectory_state()
reset_accident_state()

print("Analyzing from frame 290 to end of video...", flush=True)
frame_idx = 290
while True:
    ok, frame = cap.read()
    if not ok:
        break
    
    frame = cv2.resize(frame, (800, 600))
    detections = detect_vehicles(frame)
    tracks = track_vehicles(detections)
    
    centers = {
        vid: ((b[0] + b[2]) // 2, (b[1] + b[3]) // 2)
        for vid, b in tracks.items()
    }
    
    from models.trajectory import POSITION_HISTORY
    # Update POSITION_HISTORY manually
    for vid, c in centers.items():
        POSITION_HISTORY[vid].append(c)
        
    vision_accident, impact_info = detect_accident(tracks, POSITION_HISTORY)
    
    if len(tracks) >= 2:
        print(f"Frame {frame_idx}: Active IDs {list(tracks.keys())}", flush=True)
        for vid, box in tracks.items():
            area = (box[2]-box[0]) * (box[3]-box[1])
            print(f"  ID {vid}: box={box}, area={area}", flush=True)
            
    if vision_accident:
        print(f"Frame {frame_idx}: ACCIDENT DETECTED! Impact Info: {impact_info}", flush=True)
        
    frame_idx += 1

cap.release()
