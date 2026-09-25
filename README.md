# ML-STAD: Machine Learning-driven Spatio-Temporal Accident Detection & Analytics

ML-STAD is an enterprise-grade, hybrid **Machine Learning & Physics-based Video Analysis Engine** designed to detect, analyze, and predict road accidents from live or uploaded video feeds in real time. 

By combining cutting-edge deep learning computer vision (YOLOv8) with kinematic equations, trajectory forecasting, state-space estimation, and calibrated machine learning ensembles, ML-STAD provides a robust platform for traffic safety monitoring, crash logging, and detailed collision analytics.

---

## 🌟 Key Capabilities & Features

### 1. High-Performance Object Detection & Tracking
*   **Object Detection (YOLOv8s)**: Powered by the highly accurate `yolov8s.pt` model, calibrated for class vectors including cars, motorcycles, buses, and trucks.
*   **Image-Space Constraints**: Runs inference scaled to an optimized `imgsz=416` tensor plane to guarantee maximum frame-rate processing without compromising bounding box accuracy.
*   **Kalman-Style Object Tracking**: Active ID persistence that tracks vehicles across occlusion points, maintaining historical telemetry buffers (velocity, deceleration, heading) for dynamic analysis.

### 2. Spatio-Temporal Trajectory Forecasting
*   **Physics-Aware Path Prediction**: Predicts future vehicle paths (`FUTURE_PRED_STEPS = 5`) by analyzing historical headings, angular velocity (curvature), acceleration, and jerk cues.
*   **Braking & Acceleration Risk**: Evaluates negative acceleration patterns to gauge sudden braking events and compute predictive confidence vectors.
*   **Probabilistic Trajectory Visualization**: Renders approaching paths directly onto the live feed, fading color intensity relative to prediction confidence.

### 3. Calibrated ML Risk Estimation (TARE-ML)
*   **Temporal Accident Risk Estimation (TARE-ML)**: A secondary ML engine running a stacked classification ensemble:
    1.  **Gradient Boosting Classifier**
    2.  **Random Forest Classifier**
    3.  **Extra Trees Classifier**
    4.  **Multi-Layer Perceptron (MLP) Neural Network**
    Combined using a **Logistic Regression** meta-estimator and calibrated via a **Sigmoid probability scale** to map raw risk between 0% and 100%.
*   **Anomaly & Novelty Detection**: Incorporates an **Isolation Forest** scoring metric to weight unexpected vehicle kinematics.
*   **Physics-Heuristic Fusion**: Blends ML probabilities with real-time physical indicators (Time-to-Collision proxies, closing speeds, deceleration trends) to produce a stable, unified risk index.

### 4. Hybrid Accident Detection Engine
*   **Visual-Physics Constraints**: Validates collisions through overlapping Intersection-over-Union (IoU) bounding box thresholds, sudden deceleration spikes, and proximity constraints.
*   **3D-Aware Occlusion Filtering**: Implements rigorous heuristic layers to eliminate false positives caused by 2D camera perspectives:
    *   *Depth Scale Disparity Filter*: Suppresses overlaps when bounding box area ratios exceed `3.5`, indicating objects are in different depth planes (foreground vs. background).
    *   *Parallel Overlap Tracker*: Identifies normal overtaking maneuvers where vehicles travel parallel over multiple frames.
    *   *Post-Overlap Separation Filter*: Detects vehicles actively moving apart to ignore regular lane changes.
    *   *Velocity Sustenance Check*: True crashes decelerate vehicles dramatically; sustained high-velocity overlaps are marked as simple perspective occlusions.

### 5. Dynamic Vehicle Damage & Crash Severity Estimation
*   **2-Layer Neural Damage Model**: A custom mini MLP neural network that uses normalized impact energy, deceleration vectors, and overlapping bounding box scales to calculate damage.
*   **Delta-V Physics Solver**: Translates sudden velocity changes ($\Delta V$), impact strength, and crash role (direct impact vs. secondary impact) into structural vehicle damage percentages (0%–100%).
*   **Ensemble Severity Estimator**: Classifies accidents into three key classes: **NORMAL ACCIDENT**, **MEDIUM ACCIDENT**, or **HIGH ACCIDENT** by combining physical thresholds with a Gradient Boosting Classifier.

### 6. Interactive Real-Time Web Interface & HUD
*   **Explainable AI (XAI) Diagnostics Panel**: Overlays a visual diagnostics HUD containing mini real-time bar charts representing proximity, closing speed, deceleration, approach angle, and path collision probabilities.
*   **Web Dashboard**: Powered by Flask and SQLAlchemy (using SQLite WAL journaling for high concurrent speeds). Supports video uploads, task queue lists, historical incident summaries, live interactive feeds, crash snapshots, and browser-compatible H.264 processed MP4 downloads.

---

## 🛠️ Modular System Architecture

ML-STAD is highly structured and split into distinct logical components:

```mermaid
graph TD
    A[Flask Web Interface app.py] -->|1. Upload & Create Task| B[(SQLite Database road_accident.db)]
    A -->|2. Dispatch Background Task| C[Celery Tasks / Daemon Thread tasks.py]
    C -->|3. Run Pipeline| D[Video Analysis Runner video_analysis_runner.py]
    
    subgraph Video Analysis & Computer Vision
        D -->|Frame Decodes| E[Vehicle Detector vehicle_detector.py - YOLOv8s]
        E -->|Telemetry| F[Object Tracker tracker.py]
        F -->|Spatial Coordinates| G[Trajectory Engine trajectory.py]
    end

    subgraph Physics & Hybrid Decision Core
        G -->|Dynamic Features| H[Accident Detector accident_detector.py]
        H -->|3D Occlusion Suppression| I{Accident Valid?}
        I -->|Yes| J[Damage Estimator damage_percentage_model.py]
        I -->|Yes| K[Severity Estimator severity_estimator.py]
    end

    subgraph TARE-ML Risk Pipeline
        G -->|32 Interactive Features| L[Risk Estimator risk_estimator.py]
        L -->|TARE-ML Ensemble| M[Risk Classifier tare_ml.py]
        M -->|Anomaly Scoring| N[Isolation Forest]
        N -->|Risk Blend| O[Visual HUD / Dashboard Overlay visualization.py]
    end

    O -->|Frame Encoder| C
    C -->|MJPEG Live Feed| A
    C -->|Output MP4 & Snippets| B
```

---

## 📂 Project Directory Structure

```directory
road_accident/
├── app.py                     # Flask Web Application & MJPEG streaming endpoints
├── main.py                    # Command Line Interface (CLI) processor for offline video runs
├── config.py                  # Global settings, risk boundaries, colors, and camera parameters
├── database.py                # Database models (VideoTask, Event, ProcessedFrame) & WAL engine
├── requirements.txt           # Python dependency specifications
├── train_models.py            # Synthetic dataset generator & TARE-ML + Severity model training
├── visualization.py           # Core HUD visual overlays, XAI dashboards, and glow-bounding boxes
├── alerts/
│   └── alert_manager.py       # (Extensible) Messaging and emergency dispatch integrations
├── data/
│   └── videos/                # Workspace directory for testing raw input video assets
├── models/
│   ├── vehicle_detector.py    # YOLOv8 vehicle detection interface
│   ├── tracker.py             # Kalman-style object tracker maintaining vehicle IDs
│   ├── trajectory.py          # Spatial vehicle trajectory predictor
│   ├── accident_detector.py   # Hybrid physics-based collision solver with 3D occlusion filters
│   ├── tare_ml.py             # Temporal Accident Risk Estimation (TARE-ML) model definitions
│   ├── risk_estimator.py      # Scene-level 32-feature extraction & TARE-ML prediction blending
│   ├── severity_estimator.py  # Gradient Boosting Classifier for crash severity levels
│   ├── damage_model.py        # Neural MLP regression model for structural damage estimation
│   └── damage_percentage_model.py # Delta-V vehicle physical impact damage model
├── static/
│   └── site.css               # Modern styling sheet for Flask dashboard
├── templates/
│   ├── index.html             # Main dashboard portal listing video tasks and global stats
│   └── task_status.html       # Dynamic status page with live feed, event logs, and final report
└── uploads/                   # Temporary folder storage for uploaded video assets
```

---

## 📈 ML Training Strategy: Synthetic Data Generation

Since raw, high-resolution crash datasets are extremely rare and difficult to annotate dynamically, ML-STAD uses an advanced **Synthetic Simulation Engine** (`train_models.py`) to generate thousands of representative vehicle interaction sequences:
1.  **Accident Scenarios (25%)**: Simulates Head-on, T-bone, and Rear-end collisions, generating sequences of decreasing physical distance, increasing closing speed, high deceleration vectors, and diverse approach angles.
2.  **Safe/Non-Collision Scenarios (75%)**: Generates high-fidelity telemetry for complex edge cases to train the model to ignore false alarms:
    *   *Overtaking*: Bounding boxes overlap and approach closely before accelerating past without deceleration.
    *   *Traffic Stops*: Smooth deceleration vectors representing a vehicle coming to a safe stop at a signal.
    *   *Perspective Occlusions*: Vehicles overlapping on the camera sensor plane while maintaining safely separated 3D depths and constant velocities.
    *   *Free-Flow Traffic*: Unrestricted movement with nominal spatial buffers.

---

## 🚀 Quick Start Guide

### 1. Installation
Install the necessary package requirements using `pip`:
```bash
pip install -r requirements.txt
```

### 2. Model Training
Train the secondary risk estimation (TARE-ML) and crash severity classifiers based on the simulation engine:
```bash
python train_models.py
```
This script automatically trains the Gradient Boosting, Random Forest, Extra Trees, MLP models, and the anomaly detector, saving the `.pkl` files and validation scores inside `models/saved/`.

### 3. Launching the Web Dashboard
Run the Flask server:
```bash
python app.py
```
Open your browser and navigate to `http://localhost:5000` to upload videos and watch live analysis.

### 4. Running the CLI Interface
Run a video analysis offline via command-line:
```bash
python main.py --video data/videos/test_video.mp4 --progress
```
Adding the `--play-output` flag opens the generated output video in your native system media player once analysis is complete.
