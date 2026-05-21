#!/usr/bin/env python
"""
validate_video.py - Rigorous Scientific Ground Truth Video Evaluation Engine
Provides exact calculations for Precision, Recall, F1-Score on both event and frame levels.
"""

import os
import sys
import json
import argparse
import time
from typing import Dict, List, Tuple, Set

# Ensure the root project directory is in the path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.video_analysis_runner import run_video_analysis, AnalysisSettings


def parse_args():
    parser = argparse.ArgumentParser(
        description="Scientific Evaluation Engine for Road Accident Detection"
    )
    parser.add_argument(
        "--video",
        type=str,
        default=os.path.join("data", "videos", "test_video.mp4"),
        help="Path to the video file to evaluate",
    )
    parser.add_argument(
        "--labels",
        type=str,
        default="",
        help="Path to the ground truth labels JSON. Defaults to <video_name_without_ext>_labels.json",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=1,
        help="Frame processing stride (1 = every frame, 4 = every 4th frame, etc.)",
    )
    return parser.parse_args()


def load_labels(labels_path: str, video_path: str) -> Tuple[List[Dict], str]:
    if not labels_path:
        base_dir = os.path.dirname(video_path)
        video_name = os.path.basename(video_path)
        name_no_ext = os.path.splitext(video_name)[0]
        labels_path = os.path.join(base_dir, f"{name_no_ext}_labels.json")

    if not os.path.exists(labels_path):
        print(f"\033[93mWarning: Labels file not found at {labels_path}.\033[0m")
        print("\033[93mGenerating a default labels template...\033[0m")
        default_labels = {
            "video_filename": os.path.basename(video_path),
            "accidents": [
                {
                    "start_frame": 120,
                    "end_frame": 220,
                    "description": "Standard ground truth window template",
                }
            ],
        }
        os.makedirs(os.path.dirname(labels_path) or ".", exist_ok=True)
        with open(labels_path, "w", encoding="utf-8") as fh:
            json.dump(default_labels, fh, indent=2)
        print(f"\033[92mSaved template labels to {labels_path}\033[0m")

    with open(labels_path, "r", encoding="utf-8") as fh:
        data = json.load(fh)

    return data.get("accidents", []), labels_path


def evaluate_metrics(
    total_frames: int,
    ground_truth_ranges: List[Tuple[int, int]],
    detected_frames: Set[int],
) -> Dict:
    """
    Computes frame-level and event-level TP, FP, FN, Precision, Recall, and F1-Score.
    """
    # ---------------------------------------------
    # 1. FRAME-LEVEL METRICS
    # ---------------------------------------------
    frame_tp = 0
    frame_fp = 0
    frame_fn = 0
    frame_tn = 0

    gt_frames = set()
    for start, end in ground_truth_ranges:
        for f in range(start, end + 1):
            gt_frames.add(f)

    for f in range(total_frames):
        is_gt = f in gt_frames
        is_det = f in detected_frames

        if is_gt and is_det:
            frame_tp += 1
        elif not is_gt and is_det:
            frame_fp += 1
        elif is_gt and not is_det:
            frame_fn += 1
        else:
            frame_tn += 1

    frame_precision = frame_tp / (frame_tp + frame_fp) if (frame_tp + frame_fp) > 0 else 0.0
    frame_recall = frame_tp / (frame_tp + frame_fn) if (frame_tp + frame_fn) > 0 else 0.0
    frame_f1 = (
        2 * (frame_precision * frame_recall) / (frame_precision + frame_recall)
        if (frame_precision + frame_recall) > 0
        else 0.0
    )

    # ---------------------------------------------
    # 2. EVENT-LEVEL METRICS
    # ---------------------------------------------
    # Group consecutive detected frames into event intervals
    detected_intervals = []
    if detected_frames:
        sorted_frames = sorted(list(detected_frames))
        start = sorted_frames[0]
        prev = start
        for f in sorted_frames[1:]:
            if f - prev > 15:  # Tolerance gap of 15 frames between events
                detected_intervals.append((start, prev))
                start = f
            prev = f
        detected_intervals.append((start, prev))

    event_tp = 0
    event_fp = 0
    event_fn = 0

    # Match each ground truth accident with detected intervals
    detected_matched = set()
    for gt_start, gt_end in ground_truth_ranges:
        matched = False
        for idx, (det_start, det_end) in enumerate(detected_intervals):
            # Check overlap between [gt_start, gt_end] and [det_start, det_end]
            overlap = max(0, min(gt_end, det_end) - max(gt_start, det_start) + 1)
            if overlap > 0:
                matched = True
                detected_matched.add(idx)

        if matched:
            event_tp += 1
        else:
            event_fn += 1

    # Any detected interval that was not matched to a ground truth is a False Positive
    for idx in range(len(detected_intervals)):
        if idx not in detected_matched:
            event_fp += 1

    event_precision = event_tp / (event_tp + event_fp) if (event_tp + event_fp) > 0 else 0.0
    event_recall = event_tp / (event_tp + event_fn) if (event_tp + event_fn) > 0 else 0.0
    event_f1 = (
        2 * (event_precision * event_recall) / (event_precision + event_recall)
        if (event_precision + event_recall) > 0
        else 0.0
    )

    return {
        "frame": {
            "tp": frame_tp,
            "fp": frame_fp,
            "fn": frame_fn,
            "tn": frame_tn,
            "precision": frame_precision,
            "recall": frame_recall,
            "f1": frame_f1,
        },
        "event": {
            "detected_events": detected_intervals,
            "tp": event_tp,
            "fp": event_fp,
            "fn": event_fn,
            "precision": event_precision,
            "recall": event_recall,
            "f1": event_f1,
        },
    }


def main():
    args = parse_args()

    video_path = args.video
    if not os.path.exists(video_path):
        print(f"\033[91mError: Video file not found at {video_path}\033[0m")
        sys.exit(1)

    print("\033[95m============================================================\033[0m")
    print("\033[96m   HIGH-ACCURACY ROAD ACCIDENT GROUND TRUTH EVALUATION ENGINE   \033[0m")
    print("\033[95m============================================================\033[0m")

    # 1. Load labels
    accidents, labels_path = load_labels(args.labels, video_path)
    print(f"\033[94mLoaded Ground Truth Labels from:\033[0m {labels_path}")
    print(f"\033[94mGround Truth Events found:\033[0m {len(accidents)}")
    
    gt_ranges = []
    for idx, acc in enumerate(accidents):
        start, end = acc["start_frame"], acc["end_frame"]
        desc = acc.get("description", "Accident")
        print(f"  [{idx+1}] Frame {start} to {end} : {desc}")
        gt_ranges.append((start, end))

    # 2. Run video analysis to collect frame detections
    detected_frames = set()
    total_frames_processed = 0

    def metrics_callback(metrics):
        nonlocal total_frames_processed
        frame_idx = metrics["frame"]
        total_frames_processed = max(total_frames_processed, frame_idx + 1)
        if metrics["accident"]:
            detected_frames.add(frame_idx)

    print("\n\033[94mRunning video processing loop (this may take a few moments)...\033[0m")
    
    settings = AnalysisSettings(
        process_every_n_frames=args.stride,
        output_video_path=None  # Disable writing output file for speed
    )
    
    start_time = time.time()
    try:
        results = run_video_analysis(
            video_path=video_path,
            settings=settings,
            on_metrics=metrics_callback
        )
    except Exception as exc:
        print(f"\033[91mPipeline failed: {exc}\033[0m")
        sys.exit(1)

    elapsed_time = time.time() - start_time
    total_frames = results.get("source_frames", total_frames_processed)
    fps = total_frames / elapsed_time if elapsed_time > 0 else 0

    print(f"\033[92mPipeline completed in {elapsed_time:.2f}s ({fps:.1f} FPS)\033[0m")
    print(f"Total Video Frames: {total_frames} | Total Processed: {results['processed_frames']}")
    print(f"Total Detected Accident Frames: {len(detected_frames)}")

    # 3. Evaluate Metrics
    eval_results = evaluate_metrics(total_frames, gt_ranges, detected_frames)

    # 4. Render Scientific Report
    frame_metrics = eval_results["frame"]
    event_metrics = eval_results["event"]

    print("\n\033[95m============================================================\033[0m")
    print("\033[93m                 SCIENTIFIC METRICS SUMMARY                 \033[0m")
    print("\033[95m============================================================\033[0m")
    
    print("\n\033[96m1. EVENT-LEVEL METRICS (Collision Event Matching):\033[0m")
    print(f"  - True Positives (TP)  : {event_metrics['tp']}")
    print(f"  - False Positives (FP) : {event_metrics['fp']}")
    print(f"  - False Negatives (FN) : {event_metrics['fn']}")
    print(f"  - \033[92mPrecision\033[0m            : {event_metrics['precision']:.4%}")
    print(f"  - \033[92mRecall\033[0m               : {event_metrics['recall']:.4%}")
    print(f"  - \033[92mF1-Score\033[0m             : {event_metrics['f1']:.4%}")
    
    print(f"  - Detected Event Intervals: {event_metrics['detected_events']}")

    print("\n\033[96m2. FRAME-LEVEL METRICS (Temporal Alignment Accuracy):\033[0m")
    print(f"  - True Positives (TP)  : {frame_metrics['tp']} frames")
    print(f"  - False Positives (FP) : {frame_metrics['fp']} frames")
    print(f"  - False Negatives (FN) : {frame_metrics['fn']} frames")
    print(f"  - True Negatives (TN)  : {frame_metrics['tn']} frames")
    print(f"  - \033[92mPrecision\033[0m            : {frame_metrics['precision']:.4%}")
    print(f"  - \033[92mRecall\033[0m               : {frame_metrics['recall']:.4%}")
    print(f"  - \033[92mF1-Score\033[0m             : {frame_metrics['f1']:.4%}")
    print("\033[95m============================================================\033[0m")

    # Store validation metrics to JSON for system reference
    output_report_path = os.path.splitext(labels_path)[0] + "_results.json"
    report_data = {
        "video": video_path,
        "labels_used": labels_path,
        "frames_processed": total_frames,
        "elapsed_seconds": elapsed_time,
        "event_level": {
            "tp": event_metrics["tp"],
            "fp": event_metrics["fp"],
            "fn": event_metrics["fn"],
            "precision": event_metrics["precision"],
            "recall": event_metrics["recall"],
            "f1_score": event_metrics["f1"]
        },
        "frame_level": {
            "tp": frame_metrics["tp"],
            "fp": frame_metrics["fp"],
            "fn": frame_metrics["fn"],
            "tn": frame_metrics["tn"],
            "precision": frame_metrics["precision"],
            "recall": frame_metrics["recall"],
            "f1_score": frame_metrics["f1"]
        }
    }
    with open(output_report_path, "w", encoding="utf-8") as fh:
        json.dump(report_data, fh, indent=2)
    print(f"\033[92mSaved scientific metrics report to: {output_report_path}\033[0m\n")


if __name__ == "__main__":
    main()
