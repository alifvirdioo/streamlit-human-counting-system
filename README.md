# CCTV Human Counter

CCTV People Counter is a Python application that uses YOLO (You Only Look Once) object detection and ByteTrack object tracking to count the number of people in a video or a live RTSP stream, displaying the results in a user-friendly way.

## Table of Contents

- [Features](#features)
- [Requirements](#requirements)
- [Installation](#installation)
- [Usage](#usage)
- [Demo](#demo)

## Features

- **Dual Input Modes:** Upload a video file for processing, or connect directly to a live IP camera using an RTSP Stream URL.
- **Advanced Tracking:** Utilizes YOLOv8 for object detection and ByteTrack to maintain unique IDs across frames, allowing for accurate **Unique Person Counting**.
- **Interactive Configuration:** 
  - Choose between different YOLO models (YOLOv8n for speed, YOLOv8m for balance, YOLOv8l for accuracy).
  - Adjust the confidence threshold dynamically.
  - Draw a **Custom Polygon Zone** directly on a video frame to restrict detection to a specific area (Region of Interest).
- **Rich Analytics:** Displays total unique individuals, average people per frame, and a line chart showing crowd density over time.
- **Export Options:** Download the annotated video output (automatically converted to H.264 for HTML5 compatibility) and export the frame-by-frame count data as a CSV.
- **Real-time Feedback:** Includes a detailed progress bar indicating frame processing status and estimated completion.

## Requirements

Ensure you have the following prerequisites installed:

- Python 3.9+
- Streamlit
- OpenCV
- Ultralytics (YOLOv8)
- Supervision
- FFmpeg for video conversion (installation may vary by platform)
