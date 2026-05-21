import argparse
import os
import subprocess
import sys
import time

import cv2

from config import VIDEO_PATH
from utils.video_analysis_runner import AnalysisSettings, run_video_analysis


def parse_args():
    parser = argparse.ArgumentParser(description="Road accident analysis CLI")
    parser.add_argument("--video", default=VIDEO_PATH, help="Input video path")
    parser.add_argument("--width", type=int, default=800, help="Inference width")
    parser.add_argument("--height", type=int, default=600, help="Inference height")
    parser.add_argument(
        "--process-every-n-frames",
        type=int,
        default=1,
        help="Only process every Nth frame",
    )
    parser.add_argument(
        "--output",
        default=os.path.join("outputs", "main_output.mp4"),
        help="Processed video output path",
    )
    parser.set_defaults(display=True)
    parser.add_argument(
        "--no-display",
        dest="display",
        action="store_false",
        help="Run without the live preview window",
    )
    parser.add_argument(
        "--progress",
        action="store_true",
        help="Show frame-by-frame progress in the terminal",
    )
    parser.add_argument(
        "--play-output",
        action="store_true",
        help="Open the generated output video after processing",
    )
    return parser.parse_args()


def print_summary(summary):
    print("\n" + "=" * 40, flush=True)
    print("FINAL ML PREDICTION ACCURACY REPORT", flush=True)
    print("=" * 40, flush=True)
    print(f"Total Accidents Processed: {summary['accident_events']}", flush=True)
    print(f"ML Predictive Hits: {summary['predictive_hits']}", flush=True)
    print(f"ML Predictive Misses: {summary['predictive_misses']}", flush=True)
    print(f"Real-time Accuracy: {summary['predictive_accuracy']:.2f}%", flush=True)
    if summary.get("output_video"):
        print(f"Processed Video: {summary['output_video']}", flush=True)
    print("=" * 40, flush=True)


def play_output_video(path):
    if not path or not os.path.exists(path):
        return

    try:
        if os.name == "nt":
            os.startfile(path)
        elif sys.platform == "darwin":
            subprocess.Popen(["open", path])
        else:
            subprocess.Popen(["xdg-open", path])
    except Exception:
        pass


def main():
    args = parse_args()

    if not os.path.exists(args.video):
        raise FileNotFoundError(f"Video not found: {args.video}")

    cap = cv2.VideoCapture(args.video)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    source_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    cap.release()

    if args.progress:
        print(f"Opening video: {args.video}", flush=True)
        if total_frames:
            duration_sec = total_frames / max(source_fps, 1.0)
            print(
                f"Video info: {total_frames} frames at {source_fps:.2f} FPS "
                f"({duration_sec:.1f}s)",
                flush=True,
            )
        print("Loading models and starting analysis...", flush=True)

    preview_state = {"stop": False}
    progress_state = {"last_print": -1, "start": time.time()}

    def on_frame(_frame_index, frame):
        if not args.display or preview_state["stop"]:
            return
        cv2.imshow("ML-STAD | Tuned Accident Intelligence", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            preview_state["stop"] = True

    def on_metrics(metrics):
        if not args.progress:
            return

        processed_frames = int(metrics.get("processed_frames", 0))
        if processed_frames <= 0:
            return

        if processed_frames - progress_state["last_print"] < 15:
            return

        progress_state["last_print"] = processed_frames
        elapsed = time.time() - progress_state["start"]
        fps_now = processed_frames / elapsed if elapsed > 0 else 0.0

        if total_frames:
            pct = min(100.0, (processed_frames / total_frames) * 100.0)
            message = (
                f"Processed {processed_frames}/{total_frames} frames "
                f"({pct:.1f}%) | speed {fps_now:.2f} fps | "
                f"vehicles {int(metrics.get('unique_vehicles', 0))} | "
                f"risk {int(metrics.get('risk_events', 0))} | "
                f"accidents {int(metrics.get('accident_events', 0))}"
            )
        else:
            message = (
                f"Processed {processed_frames} frames | speed {fps_now:.2f} fps | "
                f"vehicles {int(metrics.get('unique_vehicles', 0))} | "
                f"risk {int(metrics.get('risk_events', 0))} | "
                f"accidents {int(metrics.get('accident_events', 0))}"
            )

        print(message, flush=True)

    settings = AnalysisSettings(
        width=args.width,
        height=args.height,
        process_every_n_frames=max(1, args.process_every_n_frames),
        output_video_path=args.output,
    )

    summary = run_video_analysis(
        args.video,
        settings=settings,
        on_frame=on_frame if args.display else None,
        on_metrics=on_metrics,
    )

    if args.display:
        cv2.destroyAllWindows()

    print_summary(summary)
    if args.play_output:
        play_output_video(summary.get("output_video"))


if __name__ == "__main__":
    main()
