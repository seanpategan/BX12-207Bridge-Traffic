import requests
import time
import sqlite3
import json
import os
import cv2
import numpy as np
from ultralytics import YOLO
from PIL import Image
from io import BytesIO
from collections import deque

model = YOLO("yolov8m.pt")

url = "https://webcams.nyctmc.org/api/cameras/9cdf1f47-307d-48e8-8627-e77e189b5fed/image"
respone = requests.get(url)
img = Image.open(BytesIO(respone.content))

# rolling window of last 20 frames
history = deque(maxlen=20)

LEFT_MARGIN = 0.25   #ignore left 25%
RIGHT_TOP = 0.10     #right boundary at top of frame (fraction of width)
RIGHT_BOTTOM = 1.5  #right boundary at bottom of frame — creates diagonal

def right_boundary(y, h):
    return RIGHT_TOP + (RIGHT_BOTTOM - RIGHT_TOP) * (y / h)

def in_zone(box, img_w, img_h):
    cx = float((box.xyxy[0][0] + box.xyxy[0][2]) / 2)
    cy = float((box.xyxy[0][1] + box.xyxy[0][3]) / 2)
    return img_w * LEFT_MARGIN <= cx <= img_w * right_boundary(cy, img_h)

def annotate(img_array, results):
    from ultralytics.utils.plotting import colors
    h, w = img_array.shape[:2]

    # Draw transparent filled boxes for active detections
    overlay = img_array.copy()
    for box in results[0].boxes:
        if not in_zone(box, w, h):
            continue
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        cv2.rectangle(overlay, (x1, y1), (x2, y2), colors(int(box.cls[0]), True), -1)
    out = cv2.addWeighted(overlay, 0.3, img_array, 0.7, 0)

    # Build exclusion mask: left rectangle + right diagonal polygon
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.rectangle(mask, (0, 0), (int(w * LEFT_MARGIN), h), 255, -1)
    right_pts = np.array([
        [int(w * RIGHT_TOP),    0],
        [w,                     0],
        [w,                     h],
        [int(w * RIGHT_BOTTOM), h],
    ], dtype=np.int32)
    cv2.fillPoly(mask, [right_pts], 255)

    # Darken excluded zones
    darkened = (out * 0.35).astype(np.uint8)
    out = np.where(mask[:, :, None] > 0, darkened, out)

    # Draw outlines and labels
    for box in results[0].boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        cls = int(box.cls[0])
        conf = float(box.conf[0])
        active = in_zone(box, w, h)
        color = colors(cls, True) if active else (60, 60, 60)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2 if active else 1)
        if active:
            cv2.putText(out, f"{results[0].names[cls]} {conf:.2f}",
                        (x1, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1)
    return out

def count_cars(img):
    results = model(img)
    car_classes = [2, 3, 5, 7]  #classes for car, motorcycle, bus, truck
    counts = {v: 0 for v in car_classes}
    img_array = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    h, w = img_array.shape[:2]
    for box in results[0].boxes:
        cls = int(box.cls)
        if cls in car_classes and in_zone(box, w, h):
            counts[cls] += 1
    annotated = annotate(img_array, results)
    cv2.imwrite("latest_frame.jpg", annotated)
    return counts

def rank_traffic(total):
    history.append(total)

    if len(history) < 5:
        #not enough data (frames) to rank traffic
        return min(10, max(1, ((total / 20) * 10) or 1))
                   #20 is an arbitrary number (assuming that there will generally be less than 20 cars in the frame)

    min_seen = min(history)
    max_seen = max(history)

    if max_seen == min_seen:
        return 5 # if all readings are identical, just return a neutral rank

    rank = 1 + ((total - min_seen) / (max_seen - min_seen)) * 9
    return round(min(10, max(1, rank)))

def setup_db():
    conn = sqlite3.connect('traffic.db')
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("""
        CREATE TABLE IF NOT EXISTS counts (
            timestamp TEXT,
            cars INTEGER,
            trucks INTEGER,
            buses INTEGER,
            motorcycles INTEGER,
            total INTEGER,
            rank INTEGER
        )
    """)
    conn.commit()
    return conn

conn = setup_db()

while True:
    img_bytes = requests.get(url).content
    img = Image.open(BytesIO(img_bytes))
    counts = count_cars(img)
    total = sum(counts.values())
    rank = rank_traffic(total)
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")

    try:
        conn.execute(
            "INSERT INTO counts VALUES (datetime('now'), ?, ?, ?, ?, ?, ?)",
            (counts[2], counts[3], counts[5], counts[7], total, rank)
        )
        conn.commit()
    except Exception as e:
        conn.rollback()
        print(f"DB write failed: {e}")

    print(f"{timestamp} - Cars: {counts[2]}, Motorcycles: {counts[3]}, Buses: {counts[5]}, Trucks: {counts[7]}, Total: {total}, Rank: {rank}")

    payload = json.dumps({
        "timestamp": timestamp,
        "cars": counts[2],
        "motorcycles": counts[3],
        "buses": counts[5],
        "trucks": counts[7],
        "total": total,
        "rank": rank
    })
    tmp_path = "latest_stats.json.tmp"
    with open(tmp_path, "w") as f:
        f.write(payload)
    os.replace(tmp_path, "latest_stats.json")

    time.sleep(10)  #10 seconds before next check