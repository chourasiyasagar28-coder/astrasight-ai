"""Web interface and API for the local YOLO object-detection models."""

from __future__ import annotations

import uuid
import base64
import os
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request, send_from_directory
from ultralytics import YOLO
from werkzeug.utils import secure_filename


BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)

MODEL_FILES = {
    "yolov8n": BASE_DIR / "yolov8n.pt",
    "yolo11s": BASE_DIR / "yolo11s.pt",
}
ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "webp"}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 12 * 1024 * 1024  # 12 MB
models: dict[str, YOLO] = {}


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def get_model(model_name: str) -> YOLO:
    """Load each model only when it is first selected."""
    if model_name not in MODEL_FILES:
        raise ValueError("Unsupported model selected.")
    if model_name not in models:
        model_path = MODEL_FILES[model_name]
        if not model_path.exists():
            raise FileNotFoundError(f"Model file not found: {model_path.name}")
        models[model_name] = YOLO(str(model_path))
    return models[model_name]


def run_detection(image: np.ndarray, model_name: str, confidence_value: float):
    """Run inference and return the annotated frame plus structured detections."""
    model = get_model(model_name)
    prediction = model.predict(image, conf=confidence_value, verbose=False)[0]
    detections = []
    for box in prediction.boxes:
        class_id = int(box.cls[0])
        detections.append({
            "label": prediction.names[class_id],
            "confidence": round(float(box.conf[0]) * 100, 1),
            "box": [round(float(value), 1) for value in box.xyxy[0].tolist()],
        })
    detections.sort(key=lambda item: item["confidence"], reverse=True)
    return prediction.plot(), detections


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/health")
def health():
    return jsonify({"status": "ok", "available_models": list(MODEL_FILES)})


@app.post("/api/detect")
def detect():
    image_file = request.files.get("image")
    model_name = request.form.get("model", "yolov8n")
    confidence = request.form.get("confidence", "0.25")

    if not image_file or not image_file.filename:
        return jsonify({"error": "Choose an image before running detection."}), 400
    if not allowed_file(image_file.filename):
        return jsonify({"error": "Use a JPG, PNG, or WebP image."}), 400

    try:
        confidence_value = float(confidence)
        if not 0 <= confidence_value <= 1:
            raise ValueError
    except ValueError:
        return jsonify({"error": "Confidence must be between 0 and 1."}), 400

    image_bytes = image_file.read()
    image = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        return jsonify({"error": "That file could not be read as an image."}), 400

    try:
        annotated_image, detections = run_detection(image, model_name, confidence_value)
    except (ValueError, FileNotFoundError) as error:
        return jsonify({"error": str(error)}), 400
    except Exception:
        app.logger.exception("Object detection failed")
        return jsonify({"error": "Detection failed. Check the server console for details."}), 500

    output_name = f"{uuid.uuid4().hex}_{secure_filename(image_file.filename).rsplit('.', 1)[0]}.jpg"
    output_path = RESULTS_DIR / output_name
    if not cv2.imwrite(str(output_path), annotated_image):
        return jsonify({"error": "Could not save the annotated image."}), 500

    return jsonify({
        "image_url": f"/results/{output_name}",
        "detection_count": len(detections),
        "detections": detections,
    })


@app.post("/api/detect-frame")
def detect_frame():
    """Accept one webcam frame and return an annotated JPEG for live browser preview."""
    frame_file = request.files.get("frame")
    model_name = request.form.get("model", "yolov8n")
    confidence = request.form.get("confidence", "0.25")
    if not frame_file:
        return jsonify({"error": "A camera frame is required."}), 400
    try:
        confidence_value = float(confidence)
        if not 0 <= confidence_value <= 1:
            raise ValueError
        image = cv2.imdecode(np.frombuffer(frame_file.read(), np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("Camera frame could not be decoded.")
        annotated_image, detections = run_detection(image, model_name, confidence_value)
        success, encoded = cv2.imencode(".jpg", annotated_image, [cv2.IMWRITE_JPEG_QUALITY, 82])
        if not success:
            raise RuntimeError("Could not encode annotated frame.")
    except (ValueError, FileNotFoundError) as error:
        return jsonify({"error": str(error)}), 400
    except Exception:
        app.logger.exception("Live frame detection failed")
        return jsonify({"error": "Live detection failed. Check the server console for details."}), 500

    return jsonify({
        "frame": "data:image/jpeg;base64," + base64.b64encode(encoded).decode("ascii"),
        "detection_count": len(detections),
        "detections": detections,
    })


@app.get("/results/<path:filename>")
def result_file(filename: str):
    return send_from_directory(RESULTS_DIR, filename)


@app.errorhandler(413)
def file_too_large(_error):
    return jsonify({"error": "Image is too large. The maximum file size is 12 MB."}), 413


if __name__ == "__main__":
    app.run(
        debug=os.getenv("FLASK_DEBUG", "false").lower() == "true",
        host=os.getenv("HOST", "127.0.0.1"),
        port=int(os.getenv("PORT", "5000")),
    )
