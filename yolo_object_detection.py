from ultralytics import YOLO
import cv2

# Load YOLOv8 model
model = YOLO("yolov8n.pt")   # you can use yolov8s.pt, yolov8m.pt for better results

# Open webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Camera not detected.")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Run YOLO prediction
    results = model(frame, stream=True)

    # Draw results
    for r in results:
        boxes = r.boxes
        for box in boxes:
            # bounding boxes
            x1, y1, x2, y2 = box.xyxy[0].int().tolist()

            # confidence
            conf = float(box.conf[0])

            # class name
            cls_id = int(box.cls[0])
            label = model.names[cls_id]

            # Draw on frame
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f"{label} {conf:.2f}",
                        (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0, 255, 0), 2)

    cv2.imshow("YOLOv8 Detection", frame)

    # Press q to quit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
