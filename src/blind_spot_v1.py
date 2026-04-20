import cv2
from ultralytics import YOLO
import os

print("Current working directory:", os.getcwd())

video_path = "data/videos/test_video.mp4"

print("Checking if video exists...")
print("Exists:", os.path.exists(video_path))

if not os.path.exists(video_path):
    print("❌ Video file not found. Check filename and location.")
    exit()

print("Loading model...")
model = YOLO("yolov8n.pt")

cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("❌ Could not open video.")
    exit()

print("Video opened successfully.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("End of video or cannot read frame.")
        break

    cv2.imshow("Video Test", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()