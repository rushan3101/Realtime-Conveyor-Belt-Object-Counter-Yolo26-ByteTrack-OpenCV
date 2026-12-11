# Real-Time Conveyor Belt Package Counter

A computer vision system for detecting, tracking, and counting packages moving on a conveyor belt, with package-speed estimation and an estimated conveyor belt speed.

Built using a custom-trained **YOLO26n model**, **ByteTrack**, and **OpenCV**.

## Overview

This project implements a real-time conveyor belt monitoring system that automatically detects packages, tracks their movement, counts packages crossing a predefined line, and estimates their speed.

The system uses a custom-trained YOLO26n model for package detection and ByteTrack for maintaining object identities across consecutive video frames.

Package movement is used to estimate conveyor belt speed under the assumption that packages move along with the belt without slipping.

## Features

- **Custom Object Detection:** Fine-tuned YOLO26n model trained to detect conveyor belt packages.
- **Multi-Object Tracking:** ByteTrack maintains consistent object IDs across video frames.
- **Automatic Package Counting:** Counts unique tracked packages when they cross a predefined horizontal counting line.
- **Package Speed Estimation:** Calculates package speed using tracked object displacement and elapsed time.
- **Conveyor Belt Speed Estimation:** Estimates belt speed using the median speed of tracked packages near the counting line.
- **Video Annotation:** Displays bounding boxes, tracking IDs, speed measurements, and a monitoring dashboard on the processed video.

## Tech Stack

- Python
- YOLO26n (Ultralytics)
- ByteTrack
- OpenCV
- NumPy
- Google Colab

## Project Structure

```text
realtime-conveyor-belt-counter/
│
├── models/
│   └── package.pt
│
├── notebooks/
│   ├── conveyor_monitoring.ipynb
│   └── custom_dataset_training.ipynb
│
├── outputs/
│   ├── conveyor_monitoring.mp4
│   └── conveyor_monitoring_h264.mp4
│
├── videos/
│   └── package.mp4
│
└── README.md
```

### Directory Description

| Directory / File | Description |
|---|---|
| `models/` | Contains the custom-trained YOLO26n model. |
| `notebooks/` | Contains model training and conveyor monitoring implementations. |
| `outputs/` | Stores the annotated video outputs. |
| `videos/` | Contains the original conveyor belt video. |
| `package.pt` | Fine-tuned package detection model. |
| `custom_dataset_training.ipynb` | Notebook used for custom dataset preparation and model training. |
| `conveyor_monitoring.ipynb` | Main implementation for detection, tracking, counting, and speed estimation. |

## Methodology

### 1. Custom Object Detection

A custom YOLO26n model was fine-tuned on an annotated conveyor package dataset to identify packages that are not part of the standard COCO classes.

### 2. Object Tracking

ByteTrack is used to associate detections across consecutive frames and maintain object identities.

Each tracked package is assigned a unique tracking ID.

### 3. Package Counting

A horizontal virtual counting line is placed across the conveyor belt.

The system tracks the vertical centre position of each package and increments the counter when a tracked object crosses the line in the conveyor's direction of movement.

A set of previously counted tracking IDs prevents duplicate counting.

### 4. Package Speed Estimation

The speed of each tracked package is calculated using its displacement over time.

Pixel displacement is converted into physical distance using a configurable `METER_PER_PIXEL` calibration factor.

### 5. Conveyor Belt Speed Estimation

Conveyor belt speed is indirectly estimated using the median speed of tracked packages within a region around the counting line.

This approach assumes that packages move with the conveyor belt without significant slipping.

The estimated speed is displayed in metres per second (m/s).

## Configuration

The main parameters can be adjusted in the monitoring notebook:

| Parameter | Description |
|---|---|
| `CONF` | YOLO detection confidence threshold. |
| `IMG_SIZE` | Input image size used during inference. |
| `LINE_Y` | Vertical position of the package counting line. |
| `METER_PER_PIXEL` | Pixel-to-metre calibration factor. |
| `BELT_ROI_HALF_HEIGHT` | Region around the counting line used for belt-speed estimation. |

**Note:** `METER_PER_PIXEL` must be calibrated using a known physical distance in the camera's measurement region. The current value is approximate.

## Running the Project

### 1. Clone the repository

```bash
git clone https://github.com/rushan3101/Realtime-Conveyor-Belt-Object-Counter-Yolo26-ByteTrack-OpenCV.git

cd Realtime-Conveyor-Belt-Object-Counter-Yolo26-ByteTrack-OpenCV
```

### 2. Install dependencies

```bash
pip install ultralytics opencv-python numpy matplotlib jupyter
```

Install a PyTorch version compatible with your hardware and CUDA environment if GPU acceleration is required.

### 3. Run the notebook

Open:

```text
notebooks/conveyor_monitoring.ipynb
```

Configure the paths to the model and input video, then execute the notebook cells.

The processed video will be generated in the `outputs/` directory.

## Sample Results

### Original Conveyor Video

![View Original Conveyor Video](videos/package.gif)

### Annotated Output

![View Annotated Conveyor Monitoring Video](outputs/conveyor_monitoring_h264.gif)

The annotated output includes:

- Package bounding boxes and tracking IDs.
- Package speed estimates.
- Total package count.
- Estimated conveyor belt speed.

## Limitations

- Speed estimation depends on accurate pixel-to-metre calibration.
- A single pixel-to-metre scale may introduce errors when camera perspective varies across the conveyor.
- Conveyor belt speed is estimated indirectly from package movement, rather than measured independently from the belt surface.
- The conveyor speed estimate assumes packages do not significantly slip relative to the belt.
- Detection and tracking performance can be affected by motion blur, occlusion, and missed detections.

## Future Improvements

- Perspective-aware physical calibration for more accurate speed estimation.
- Direct conveyor belt motion measurement using visual features or optical flow.
- Improved tracking robustness under occlusion.
- Real-time monitoring dashboard with additional production statistics.

---

**Developed as a computer vision project focused on automated conveyor belt monitoring.**