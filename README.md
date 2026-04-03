# BX12 Traffic Monitor

Pulls a live NYC DOT webcam feed of the 207th Street Bridge every 10 seconds, runs vehicle detection with YOLOv8, and displays counts and a relative traffic rank on a local dashboard.

![latest frame](latest_frame.jpg)

## How it works

`camera.py` fetches a still image from the NYC Traffic Management Center's public camera API, runs it through a YOLOv8m model, and counts cars, trucks, buses, and motorcycles detected in the active zone (the center of the frame — side streets on the edges are masked out). Results are written to `latest_stats.json` and `latest_frame.jpg`. `index.html` polls those files every 10 seconds and updates the dashboard in place.

Vehicle counts are ranked 1–10 relative to the last 20 readings, so the rank reflects how busy the bridge is compared to recent history rather than an absolute threshold.

All readings are also logged to a local SQLite database (`traffic.db`).

## Run it

Install dependencies:

```
pip install requests opencv-python pillow ultralytics
```

In one terminal, start the detection script:

```
python camera.py
```

In another, serve the dashboard:

```
python -m http.server 8000
```

Then open `http://localhost:8000`.

## Files

| File | Description |
|---|---|
| `camera.py` | Fetches frames, runs YOLO, writes stats and annotated image |
| `index.html` | Dashboard — polls for updates every 10 seconds |
| `yolov8m.pt` | YOLOv8 medium model weights |
| `traffic.db` | SQLite log of all readings |
