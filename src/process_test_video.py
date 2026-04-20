import cv2
import time
from ultralytics import YOLO
import os

# Load the model
# LOAD ACCURATE MODEL (YOLOv8 Small)
model = YOLO("yolov8s.pt")

# Paths
video_path = "data/videos/test_video.mp4"
output_path = "data/videos/processed_video.mp4"

if not os.path.exists(video_path):
    print(f"❌ Video file not found at {video_path}")
    exit()

cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("❌ Could not open video.")
    exit()

# Get video properties
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)
if fps == 0: fps = 30

# Initialize VideoWriter
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

# System Parameters
persistence_frames = 5
alert_history = []
living_classes = ["person", "dog", "cat", "horse", "cow"]
vehicle_classes = ["car", "truck", "bus", "motorcycle"]

KNOWN_HEIGHTS = {
    "person": 1.7, "car": 1.5, "truck": 3.0, "bus": 3.2,
    "motorcycle": 1.0, "bicycle": 1.1, "dog": 0.5, "cat": 0.3
}

def estimate_distance(pixel_height, class_name, focal_length=700):
    real_height = KNOWN_HEIGHTS.get(class_name, 1.5)
    if pixel_height == 0: return 0
    return (real_height * focal_length) / pixel_height

CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

def get_brightness(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.mean(gray)[0]

def apply_night_vision(img):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    cl = CLAHE.apply(l)
    limg = cv2.merge((cl, a, b))
    return cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)

print(f"🚀 Processing video: {video_path} (YOLOv8s Mode)")

frame_count = 0
start_time = time.time()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Auto-Night Vision Logic
    brightness = get_brightness(frame)
    is_night_mode = brightness < 90
    if is_night_mode:
        frame = apply_night_vision(frame)

    frame_count += 1
    if frame_count % 10 == 0:
        elapsed = time.time() - start_time
        print(f"Processing frame {frame_count}... (Avg FPS: {frame_count/elapsed:.2f})")

    # Blind Spot Region
    roi_x1, roi_y1 = int(width * 0.65), int(height * 0.3)
    roi_x2, roi_y2 = width, int(height * 0.9)

    cv2.rectangle(frame, (roi_x1, roi_y1), (roi_x2, roi_y2), (255, 255, 255), 2)
    cv2.putText(frame, "Blind Spot Zone", (roi_x1, roi_y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    # INFERENCE
    results = model.track(frame, persist=True, imgsz=640, conf=0.4, verbose=False)

    current_frame_alert = "SAFE"
    object_type = "NONE"
    min_dist = 99.0

    for result in results:
        if result.boxes is None: continue
        boxes = result.boxes.xyxy.cpu().numpy()
        classes = result.boxes.cls.cpu().numpy()

        for box, cls in zip(boxes, classes):
            x1, y1, x2, y2 = map(int, box)
            class_name = model.names[int(cls)]
            dist = estimate_distance(y2 - y1, class_name)

            if class_name in living_classes + vehicle_classes:
                in_roi = (x1 < roi_x2 and x2 > roi_x1) and (y1 < roi_y2 and y2 > roi_y1)

                if in_roi:
                    if dist < 3.0:
                        current_frame_alert = "DANGER"
                        min_dist = min(min_dist, dist)
                        object_type = "LIVING" if class_name in living_classes else "VEHICLE"
                    elif dist < 8.0:
                        if current_frame_alert != "DANGER":
                            current_frame_alert = "WARNING"
                        min_dist = min(min_dist, dist)

                color = (0, 0, 255) if current_frame_alert == "DANGER" and in_roi else \
                        ((0, 255, 255) if current_frame_alert == "WARNING" and in_roi else (0, 255, 0))

                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, f"{class_name} ({dist:.1f}m)", (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    # Persistence Filter
    alert_history.append(current_frame_alert)
    if len(alert_history) > persistence_frames:
        alert_history.pop(0)

    if "DANGER" in alert_history:
        alert_state = "DANGER"
    elif "WARNING" in alert_history:
        alert_state = "WARNING"
    else:
        alert_state = "SAFE"

    # 🚥 HUD Overlay
    banner_color = (0, 0, 255) if alert_state == "DANGER" else ((0, 255, 255) if alert_state == "WARNING" else (76, 175, 80))
    banner_text = f"!!! ACCIDENT RISK !!!" if alert_state == "DANGER" else \
                  (f"PRECAUTION: {object_type}" if alert_state == "WARNING" else "SYSTEM: SAFE")

    cv2.rectangle(frame, (0, 0), (width, 90), banner_color, -1)
    cv2.putText(frame, banner_text, (40, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)

    out.write(frame)

cap.release()
out.release()
print(f"✅ Processing complete. Video saved to {output_path}")
