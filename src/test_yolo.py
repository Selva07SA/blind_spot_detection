from ultralytics import YOLO
import cv2

print("Loading model...")
model = YOLO("yolov8n.pt")

print("Reading image...")
image_path = "data/images/test.jpg"
img = cv2.imread(image_path)

if img is None:
    print("❌ Image not found.")
    exit()

print("Running detection...")
results = model(img)

print("Showing result...")
results[0].show()

print("Done.")