## 🚀 Live Demo

🔗 **Live Project:** [AstraSight AI](https://astrasight-ai.onrender.com/)# Vision Lab Object Detection

This project now includes a Flask backend and browser frontend for running the existing local YOLO models on uploaded images.

## Run

```powershell
.\venv\Scripts\activate
python -m pip install -r requirements.txt
python app.py
```

Open `http://127.0.0.1:5000` in a browser. Choose **Image** to analyze an upload or **Live camera** to perform real-time webcam detection. Allow browser camera permission when prompted. Annotated uploaded images are stored temporarily in the ignored `results/` directory.

## API

- `GET /api/health` checks backend status.
- `POST /api/detect` accepts form fields: `image`, `model` (`yolov8n` or `yolo11s`), and `confidence` (0–1).
- `POST /api/detect-frame` accepts a webcam `frame` and returns an annotated JPEG frame.

## Deploy publicly on Render

The repository includes `render.yaml` for a Render web service. Before deploying, commit and push this project to a GitHub repository (the YOLO model files must be included).

1. Sign in to [Render](https://render.com/) with GitHub.
2. Select **New +** → **Blueprint** and select your repository.
3. Render detects `render.yaml`; approve the **astrasight-ai** service and deploy it.
4. When the build completes, open the generated `onrender.com` URL.

The first detection request loads the selected YOLO model, so it can take longer than later requests. The free service may sleep after inactivity and needs time to wake up. Do not expose sensitive images through a public deployment without adding authentication.
