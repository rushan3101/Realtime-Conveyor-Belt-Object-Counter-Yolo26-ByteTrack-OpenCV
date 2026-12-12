# Real-Time Conveyor Belt Package Counter

A computer vision project that detects, tracks, and counts packages moving on a conveyor belt, estimates individual package speeds, and derives an estimated conveyor belt speed from package movement.

Built with a custom-trained **YOLO26n** model, **ByteTrack**, and **OpenCV**.

## Overview

The system processes conveyor-belt CCTV footage and performs package detection and multi-object tracking across consecutive frames. A virtual counting line is used to count each tracked package once as it moves across the conveyor.

Package speed is estimated from the displacement of each tracked package's centre over time. The conveyor belt speed is then estimated indirectly from the median speed of currently tracked packages near the counting line.

> **Important:** Conveyor belt speed is a package-motion-based estimate, not an independent measurement of the belt surface. It assumes packages move with the belt without significant slipping.

## Features

- **Custom package detection:** Fine-tuned YOLO26n model for detecting packages in the provided conveyor footage.
- **Multi-object tracking:** ByteTrack maintains track IDs across video frames.
- **Line-crossing counter:** Counts each tracked package once when its centre crosses the virtual counting line.
- **Package speed estimation:** Calculates package movement speed from tracked centre displacement and elapsed time.
- **Conveyor speed proxy:** Uses the median speed of currently detected packages near the counting line, followed by a rolling median over recent estimates.
- **Annotated video output:** Draws bounding boxes, tracking IDs, package speeds, the counting line, total package count, and estimated belt speed.

## Tech Stack

- Python
- Ultralytics YOLO26n
- ByteTrack
- OpenCV
- NumPy
- PyTorch
- Google Colab (used for model training/experimentation)

## Project Structure

```text
realtime-conveyor-belt-counter/
│
├── conveyor_monitoring.py
│
├── models/
│   └── package.pt
│
├── notebooks/
│   ├── conveyor_monitoring.ipynb
│   └── custom_dataset_training.ipynb
│
├── videos/
│   └── package.mp4
│
├── outputs/
│   ├── package_monitoring.mp4
│   └── package_monitoring_h264.mp4
│
└── README.md
```

### Directory and File Description

| Path | Description |
|---|---|
| `conveyor_monitoring.py` | Standalone script for running package detection, tracking, counting, and speed estimation. |
| `models/package.pt` | Custom-trained YOLO26n model weights. |
| `notebooks/conveyor_monitoring.ipynb` | Notebook version of the conveyor monitoring pipeline. |
| `notebooks/custom_dataset_training.ipynb` | Notebook used for custom dataset preparation and model fine-tuning. |
| `videos/` | Input conveyor video directory. |
| `outputs/` | Directory where processed videos are saved. |

## Methodology

### 1. Custom Object Detection

A custom YOLO26n model was fine-tuned on annotated conveyor-package images. A custom detector was used because the package category in the footage was not adequately represented by the standard pretrained COCO classes.

### 2. Multi-Object Tracking

YOLO detections are passed to ByteTrack to associate objects across consecutive frames. Each tracked package receives a track ID, allowing its position to be followed over time.

### 3. Package Counting

A horizontal virtual line is placed across the conveyor. The system compares a package's previous and current vertical centre coordinates. When a tracked package crosses the line in the conveyor's top-to-bottom direction, the counter increments.

A set of counted track IDs prevents the same tracked package from being counted again.

### 4. Package Speed Estimation

For each tracked package, the system stores recent centre positions and timestamps. Its speed is estimated from the displacement over the elapsed time.

Pixel displacement is converted to metres using the configurable `meter_per_pixel` calibration factor. The current implementation uses vertical displacement because the packages move predominantly from top to bottom in the image.

### 5. Conveyor Belt Speed Estimation

The script selects currently detected packages whose centres are within a configurable region around the counting line. It calculates the median of their package-speed estimates and maintains a rolling history of recent frame-level estimates.

This rolling median is displayed as the **estimated conveyor belt speed**. It is a proxy based on package motion and assumes that packages travel with the belt without significant slipping.

## Running the Project

### 1. Clone the repository

```bash
git clone https://github.com/rushan3101/Realtime-Conveyor-Belt-Object-Counter-Yolo26-ByteTrack-OpenCV.git

cd Realtime-Conveyor-Belt-Object-Counter-Yolo26-ByteTrack-OpenCV
```

### 2. Install dependencies

```bash
pip install ultralytics opencv-python numpy torch
```

Install a PyTorch build appropriate for your operating system and CUDA version if you want GPU acceleration. CPU inference is also supported.

FFmpeg is optional. If it is installed and available on your system PATH, the script also creates an H.264 version of the output video.

### 3. Arrange the input files

Make sure the custom model and input video are in these locations:

```text
models/package.pt
videos/package.mp4
```

The script expects the model at `models/package.pt`. If no video argument is supplied, it automatically selects the first `.mp4` file found in `videos/`.

### 4. Run the standalone script

From the repository root:

```bash
python conveyor_monitoring.py
```

The script processes the input video and saves the annotated result in `outputs/`.

By default, the output filenames are based on the input video's filename. For example:

```text
outputs/package_monitoring.mp4
outputs/package_monitoring_h264.mp4
```

The H.264 file is generated only when FFmpeg is available and conversion succeeds.

### Optional command-line arguments

You can provide a specific video or override the detection and calibration settings:

```bash
python conveyor_monitoring.py --video videos/package.mp4
```

Available arguments:

| Argument | Default | Description |
|---|---:|---|
| `--video` | First MP4 in `videos/` | Input video path. |
| `--conf` | `0.20` | YOLO detection confidence threshold. |
| `--img-size` | `960` | YOLO inference image size. |
| `--meter-per-pixel` | `0.005` | Approximate pixel-to-metre calibration factor. |
| `--belt-roi-half-height` | `50` | Half-height, in pixels, of the region around the counting line used for the belt-speed proxy. |

Example:

```bash
python conveyor_monitoring.py \
    --video videos/package.mp4 \
    --conf 0.20 \
    --img-size 960 \
    --meter-per-pixel 0.005 \
    --belt-roi-half-height 50
```

### 5. Run the notebook version (optional)

Alternatively, open and execute:

```text
notebooks/conveyor_monitoring.ipynb
```

The notebook contains the development and experimentation workflow.

## Sample Results

### Original Conveyor Footage

![Open the original conveyor video](videos/package.gif)

### Annotated Conveyor Monitoring Output

![Open the annotated output video](outputs/conveyor_monitoring_h264.gif)

The annotated output shows package bounding boxes and track IDs, package speed estimates, the counting line, total package count, and estimated conveyor belt speed.

> The sample video links above assume the corresponding files are committed at those paths. If your repository uses different filenames, update the links to match the files you upload.

## Configuration and Calibration Notes

- `meter_per_pixel` converts image displacement into an approximate physical distance. It should be calibrated using a known physical distance in the relevant measurement region.
- A single pixel-to-metre factor may introduce error when perspective causes the scale to vary across the image.
- The counting line is positioned at half the video frame height by default.
- The belt-speed proxy only uses currently detected tracks close to the counting line and smooths estimates using a rolling median.

## Limitations

- Conveyor speed is inferred from package movement; it is not measured directly from the belt surface.
- The estimate assumes packages do not significantly slip relative to the conveyor.
- Speed accuracy depends on the pixel-to-metre calibration and camera perspective.
- Detection and tracking can be affected by motion blur, occlusion, overlapping packages, and missed detections.
- A track ID may be lost or reassigned if an object is occluded or leaves the tracking region.

## Possible Future Improvements

- Perspective-aware calibration for more accurate physical speed measurements.
- Direct belt-surface motion measurement using reliably tracked belt features.
- More robust tracking through occlusion and crowded scenes.
- A live monitoring interface with production statistics and alerts.

---

Developed as a computer vision project for automated conveyor belt package monitoring.
