import sys
import os
import cv2
import numpy as np

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from models.vehicle_detector import detect_vehicles
from models.tracker import track_vehicles
from models.trajectory import TrajectoryPredictor, POSITION_HISTORY
from models.risk_estimator import extract_risk_features, predict_risk_ml
from models.tare_ml import load_trained_model

def main():
    video_path = "data/videos/test_video.mp4"
    cap = cv2.VideoCapture(video_path)
    risk_model = load_trained_model()
    trajectory_predictor = TrajectoryPredictor()
    
    print("Processing first 50 frames to check risk values...")
    
    frame_count = 0
    risks = []
    
    while frame_count < 50:
        ret, frame = cap.read()
        if not ret:
            break
            
        detections = detect_vehicles(frame)
        tracks = track_vehicles(detections)
        centers = {vid: ((b[0] + b[2]) // 2, (b[1] + b[3]) // 2) for vid, b in tracks.items()}
        
        trajectory_predictor.update(centers)
        future_paths = trajectory_predictor.predict()
        
        scene_features = extract_risk_features(centers, future_paths)
        risk = predict_risk_ml(scene_features, risk_model)
        
        risks.append(risk)
        frame_count += 1
        
        if frame_count % 10 == 0:
            print(f"Frame {frame_count}: Risk = {risk}%")
            
    print(f"\nAverage Risk: {np.mean(risks):.2f}%")
    print(f"Max Risk: {np.max(risks)}%")
    print(f"Min Risk: {np.min(risks)}%")
    
    cap.release()

if __name__ == "__main__":
    main()
