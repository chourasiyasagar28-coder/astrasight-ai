from ultralytics import YOLO
import cv2

# Load YOLO11 model (choose one)
model = YOLO("yolo11s.pt")   # Balanced accuracy + speed
# model = YOLO("yolo11n.pt") # Fastest on CPU

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Camera not detected")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # CPU inference (device NOT set)
    results = model(frame)

    # Draw annotations
    annotated = results[0].plot()

    cv2.imshow("YOLO11 Real-Time (CPU)", annotated)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
