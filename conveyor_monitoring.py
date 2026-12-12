import argparse
import shutil
import subprocess
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO


# ---------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parent
MODEL_PATH = ROOT_DIR / "models" / "package.pt"
VIDEO_DIR = ROOT_DIR / "videos"
OUTPUT_DIR = ROOT_DIR / "outputs"


# ---------------------------------------------------------------------
# Processing
# ---------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description="Detect, track, count packages and estimate conveyor speed."
    )
    parser.add_argument(
        "--video",
        type=Path,
        default=None,
        help="Input video path. Defaults to the first MP4 found in videos/."
    )
    parser.add_argument("--conf", type=float, default=0.20)
    parser.add_argument("--img-size", type=int, default=960)
    parser.add_argument(
        "--meter-per-pixel",
        type=float,
        default=0.005,
        help="Approximate pixel-to-metre calibration factor."
    )
    parser.add_argument(
        "--belt-roi-half-height",
        type=int,
        default=50,
        help="Only packages within this many pixels of the counting line "
             "contribute to the belt-speed proxy."
    )
    return parser.parse_args()


def resolve_video(video_arg):
    if video_arg is not None:
        video_path = video_arg
        if not video_path.is_absolute():
            video_path = ROOT_DIR / video_path
        if not video_path.is_file():
            raise FileNotFoundError(f"Input video not found: {video_path}")
        return video_path

    video_files = sorted(VIDEO_DIR.glob("*.mp4"))
    if not video_files:
        raise FileNotFoundError(
            f"No .mp4 video found in {VIDEO_DIR}. "
            "Add a video there or pass --video."
        )

    if len(video_files) > 1:
        print("Multiple MP4 files found. Using the first one:")
        for path in video_files:
            print(f"  - {path.name}")
        print(f"Selected: {video_files[0].name}")

    return video_files[0]


def convert_to_h264(input_path, output_path):
    """Create an H.264 copy when ffmpeg is installed."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        print("FFmpeg not found; keeping the OpenCV MP4 output.")
        return None

    command = [
        ffmpeg,
        "-y",
        "-i", str(input_path),
        "-vcodec", "libx264",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(output_path),
    ]

    try:
        subprocess.run(
            command,
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        return output_path
    except subprocess.CalledProcessError as exc:
        print("H.264 conversion failed. OpenCV output is still available.")
        if exc.stderr:
            print(exc.stderr[-1500:])
        return None


def main():
    args = parse_args()

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Model weights not found: {MODEL_PATH}\n"
            "Expected the custom model at models/package.pt."
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    video_path = resolve_video(args.video)

    if args.meter_per_pixel <= 0:
        raise ValueError("--meter-per-pixel must be greater than zero.")

    print(f"Project: {ROOT_DIR}")
    print(f"Model:   {MODEL_PATH}")
    print(f"Video:   {video_path}")

    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"Device:  {'CUDA GPU' if device == 0 else 'CPU'}")

    model = YOLO(str(MODEL_PATH))
    print(f"Classes: {model.names}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open input video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if fps <= 0 or width <= 0 or height <= 0:
        cap.release()
        raise RuntimeError("Could not read valid video properties.")

    line_y = height // 2
    output_path = OUTPUT_DIR / f"{video_path.stem}_monitoring.mp4"
    h264_path = OUTPUT_DIR / f"{video_path.stem}_monitoring_h264.mp4"

    # Use mp4v for broad OpenCV compatibility; optionally convert to H.264.
    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )

    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Could not create output video: {output_path}")

    # Tracking and counting state
    track_history = {}
    counted_ids = set()
    package_count = 0

    # Conveyor speed proxy: rolling median of package speeds near line
    belt_roi_half_height = args.belt_roi_half_height
    belt_speed_history = deque(maxlen=30)
    conveyor_speed = 0.0

    frame_count = 0
    active_track_ids = set()

    print(f"Video: {width}x{height} @ {fps:.2f} FPS")
    if total_frames:
        print(f"Frames: {total_frames}")
    print("Processing started...")

    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame_count += 1
            timestamp = frame_count / fps
            active_track_ids.clear()

            results = model.track(
                frame,
                persist=True,
                tracker="bytetrack.yaml",
                conf=args.conf,
                imgsz=args.img_size,
                device=device,
                verbose=False,
            )

            result = results[0]

            # Counting line
            cv2.line(
                frame,
                (0, line_y),
                (width, line_y),
                (0, 0, 255),
                2,
            )

            if result.boxes is not None and result.boxes.id is not None:
                boxes = result.boxes.xyxy.cpu().numpy().astype(int)
                ids = result.boxes.id.cpu().numpy().astype(int)

                for track_id, box in zip(ids, boxes):
                    track_id = int(track_id)
                    active_track_ids.add(track_id)

                    x1, box_y1, x2, box_y2 = box
                    cx = (x1 + x2) // 2
                    cy = (box_y1 + box_y2) // 2

                    if track_id not in track_history:
                        track_history[track_id] = deque(maxlen=10)

                    history = track_history[track_id]

                    # Count once when the package centre crosses top-to-bottom.
                    if history:
                        _, previous_cy, _ = history[-1]
                        if (
                            previous_cy < line_y <= cy
                            and track_id not in counted_ids
                        ):
                            package_count += 1
                            counted_ids.add(track_id)
                            print(
                                f"COUNTED | ID={track_id} "
                                f"| Time={timestamp:.2f}s "
                                f"| Total={package_count}"
                            )

                    history.append((cx, cy, timestamp))

                    # Package speed based on centre displacement over time.
                    package_speed = 0.0
                    if len(history) >= 3:
                        start_time, end_time = history[0][2], history[-1][2]
                        start_y, end_y = history[0][1], history[-1][1]
                        elapsed = end_time - start_time

                        if elapsed > 0:
                            package_speed = (
                                abs(end_y - start_y)
                                * args.meter_per_pixel
                                / elapsed
                            )

                    # Draw detection and tracking ID.
                    box_color = (
                        (0, 255, 0)
                        if track_id in counted_ids
                        else (255, 0, 0)
                    )
                    label = f"ID:{track_id} | {package_speed:.2f} m/s"

                    cv2.rectangle(
                        frame,
                        (x1, box_y1),
                        (x2, box_y2),
                        box_color,
                        2,
                    )
                    cv2.putText(
                        frame,
                        label,
                        (x1, max(box_y1 - 10, 25)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        box_color,
                        2,
                    )

            # Calculate belt-speed proxy using ONLY currently active tracks
            # whose centres are close to the counting line.
            belt_speeds = []

            for track_id in active_track_ids:
                history = track_history[track_id]

                if len(history) < 3:
                    continue

                _, cy, _ = history[-1]

                if abs(cy - line_y) <= belt_roi_half_height:
                    start_y = history[0][1]
                    end_y = history[-1][1]
                    start_time = history[0][2]
                    end_time = history[-1][2]
                    elapsed = end_time - start_time

                    if elapsed > 0:
                        speed = (
                            abs(end_y - start_y)
                            * args.meter_per_pixel
                            / elapsed
                        )
                        if speed > 0:
                            belt_speeds.append(speed)

            if belt_speeds:
                belt_speed_history.append(float(np.median(belt_speeds)))

            if belt_speed_history:
                conveyor_speed = float(np.median(belt_speed_history))

            # Dashboard
            cv2.rectangle(
                frame,
                (15, 15),
                (520, 125),
                (0, 0, 0),
                -1,
            )
            cv2.putText(
                frame,
                f"Total Packages: {package_count}",
                (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2,
            )
            cv2.putText(
                frame,
                f"Estimated Belt Speed: {conveyor_speed:.2f} m/s",
                (30, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
            )

            writer.write(frame)

            if frame_count % 50 == 0:
                if total_frames:
                    print(
                        f"Processed {frame_count}/{total_frames} frames "
                        f"({frame_count / total_frames:.0%})"
                    )
                else:
                    print(f"Processed {frame_count} frames")

    finally:
        cap.release()
        writer.release()

    print("\nProcessing completed.")
    print(f"Total packages counted: {package_count}")
    print(f"Final estimated belt speed: {conveyor_speed:.2f} m/s")
    print(f"OpenCV output: {output_path}")

    converted_path = convert_to_h264(output_path, h264_path)
    if converted_path:
        print(f"H.264 output:   {converted_path}")


if __name__ == "__main__":
    main()
