import cv2
import time
import winsound
from ultralytics import YOLO

# LOAD ACCURATE MODEL (YOLOv8 Small)
model = YOLO("yolov8s.pt")

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("❌ Camera not accessible.")
    exit()

# System Parameters
prev_time = 0
danger_logged = False
persistence_frames = 5 # Alert stays active for 5 frames to prevent flicker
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

print("🚀 NEUROSPOT Accurate System (v8s) Running...")

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Auto-Night Vision Logic
        brightness = get_brightness(frame)
        is_night_mode = brightness < 90
        if is_night_mode:
            frame = apply_night_vision(frame)

        height, width, _ = frame.shape
        current_time = time.time()
        fps = 1 / (current_time - prev_time) if prev_time != 0 else 0
        prev_time = current_time

        # Blind Spot Region
        roi_x1, roi_y1 = int(width * 0.65), int(height * 0.3)
        roi_x2, roi_y2 = width, int(height * 0.9)

        cv2.rectangle(frame, (roi_x1, roi_y1), (roi_x2, roi_y2), (255, 255, 255), 2)
        cv2.putText(frame, "Blind Spot Zone", (roi_x1, roi_y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # INFERENCE (High-Precision 640 Resolution)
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
                    color = (0, 255, 0)
                    in_roi = (x1 < roi_x2 and x2 > roi_x1) and (y1 < roi_y2 and y2 > roi_y1)

                    if in_roi:
                        if dist < 3.0: # Enhanced buffer for accident prevention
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

        # Persistence Filter (Prevent Flickering)
        alert_history.append(current_frame_alert)
        if len(alert_history) > persistence_frames:
            alert_history.pop(0)

        # Decide final state based on history (Safety First)
        if "DANGER" in alert_history:
            alert_state = "DANGER"
        elif "WARNING" in alert_history:
            alert_state = "WARNING"
        else:
            alert_state = "SAFE"

        # 🔊 Alerts & Logging
        if alert_state == "DANGER" and not danger_logged:
            timestamp = int(time.time())
            filename = f"DANGER_{object_type}_{timestamp}.jpg"
            cv2.imwrite(filename, frame)
            winsound.Beep(1500, 800)
            danger_logged = True
            print(f"🚨 BRAKE WARNING: {object_type} at {min_dist:.1f}m!")
        elif alert_state != "DANGER":
            danger_logged = False

        # 🚥 Modern HUD
        banner_color = (0, 0, 255) if alert_state == "DANGER" else ((0, 255, 255) if alert_state == "WARNING" else (76, 175, 80))
        banner_text = f"!!! ACCIDENT RISK: {object_type} !!!" if alert_state == "DANGER" else \
                      (f"PRECAUTION: {object_type} NEARBY" if alert_state == "WARNING" else "SYSTEM: AREA CLEAR")

        cv2.rectangle(frame, (0, 0), (width, 90), banner_color, -1)
        cv2.putText(frame, banner_text, (40, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)

        mode_str = "NIGHT VISION" if is_night_mode else "DAYLIGHT"
        status_bar = f"FPS: {int(fps)} | {mode_str} | YOLOv8 SMALL | CONF: 0.45"
        cv2.putText(frame, status_bar, (20, height - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        cv2.imshow("NEUROSPOT - Advanced Prevention System", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    cap.release()
    cv2.destroyAllWindows()
    print("✅ System shut down safely.")