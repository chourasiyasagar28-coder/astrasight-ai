const form = document.querySelector('#detect-form');
const input = document.querySelector('#image-input');
const dropZone = document.querySelector('#drop-zone');
const fileName = document.querySelector('#file-name');
const confidence = document.querySelector('#confidence');
const confidenceValue = document.querySelector('#confidence-value');
const button = document.querySelector('#detect-button');
const errorMessage = document.querySelector('#error-message');
const resultImage = document.querySelector('#result-image');
const imageStage = document.querySelector('#image-stage');
const resultCount = document.querySelector('#result-count');
const statusDot = document.querySelector('#status-dot');
const section = document.querySelector('#detections-section');
const list = document.querySelector('#detection-list');
const modeButtons = document.querySelectorAll('.mode-button');
const imageControls = document.querySelector('#image-controls');
const cameraControls = document.querySelector('#camera-controls');
const cameraPreview = document.querySelector('#camera-preview');
const stopCamera = document.querySelector('#stop-camera');
const downloadResult = document.querySelector('#download-result');
const clearResult = document.querySelector('#clear-result');
const metricCount = document.querySelector('#metric-count');
const metricClasses = document.querySelector('#metric-classes');
const metricConfidence = document.querySelector('#metric-confidence');
const metricModel = document.querySelector('#metric-model');
const metricMode = document.querySelector('#metric-mode');
let mode = 'image';
let stream;
let isDetecting = false;
let liveLoop;

confidence.addEventListener('input', () => confidenceValue.value = `${Math.round(confidence.value * 100)}%`);
input.addEventListener('change', () => updateFileName(input.files[0]));

['dragenter', 'dragover'].forEach(event => dropZone.addEventListener(event, event => {
  event.preventDefault();
  dropZone.classList.add('dragging');
}));
['dragleave', 'drop'].forEach(event => dropZone.addEventListener(event, event => {
  event.preventDefault();
  dropZone.classList.remove('dragging');
}));
dropZone.addEventListener('drop', event => {
  const file = event.dataTransfer.files[0];
  if (!file) return;
  const transfer = new DataTransfer();
  transfer.items.add(file);
  input.files = transfer.files;
  updateFileName(file);
});

function updateFileName(file) {
  fileName.textContent = file ? `${file.name} · ${(file.size / 1024 / 1024).toFixed(2)} MB` : 'No image selected';
}

form.addEventListener('submit', async event => {
  event.preventDefault();
  if (mode === 'camera') {
    if (!stream) await startCamera();
    if (stream && !liveLoop) runLiveDetection();
    return;
  }
  if (!input.files[0]) return;
  errorMessage.textContent = '';
  button.disabled = true;
  button.innerHTML = 'Detecting <span class="spinner"></span>';
  resultCount.textContent = 'Running model…';
  statusDot.classList.add('working');

  try {
    const response = await fetch('/api/detect', { method: 'POST', body: new FormData(form) });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || 'Something went wrong.');
    resultImage.src = `${data.image_url}?t=${Date.now()}`;
    downloadResult.href = data.image_url;
    downloadResult.hidden = false;
    resultImage.hidden = false;
    imageStage.classList.add('has-result');
    resultCount.textContent = `${data.detection_count} object${data.detection_count === 1 ? '' : 's'} detected`;
    statusDot.classList.remove('working');
    statusDot.classList.add('complete');
    renderDetections(data.detections);
    updateMetrics(data.detections);
  } catch (error) {
    errorMessage.textContent = error.message;
    resultCount.textContent = 'Ready when you are';
    statusDot.classList.remove('working', 'complete');
  } finally {
    button.disabled = false;
    button.innerHTML = 'Run detection <span>→</span>';
  }
});

modeButtons.forEach(modeButton => modeButton.addEventListener('click', async () => {
  const nextMode = modeButton.dataset.mode;
  if (nextMode === mode) return;
  mode = nextMode;
  modeButtons.forEach(button => button.classList.toggle('active', button === modeButton));
  imageControls.hidden = mode === 'camera';
  cameraControls.hidden = mode !== 'camera';
  stopCamera.hidden = mode !== 'camera';
  input.required = mode === 'image';
  metricMode.textContent = mode === 'camera' ? 'live camera' : 'image analysis';
  button.innerHTML = mode === 'camera' ? 'Start live detection <span>→</span>' : 'Run detection <span>→</span>';
  if (mode === 'camera') await startCamera(); else stopLiveCamera();
}));

async function startCamera() {
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'environment', width: { ideal: 960 }, height: { ideal: 540 } }, audio: false });
    cameraPreview.srcObject = stream;
    await cameraPreview.play();
    errorMessage.textContent = '';
  } catch (error) {
    errorMessage.textContent = 'Camera access was not granted. Allow camera permission and try again.';
  }
}

function stopLiveCamera() {
  clearTimeout(liveLoop);
  liveLoop = null;
  if (stream) stream.getTracks().forEach(track => track.stop());
  stream = null;
  cameraPreview.srcObject = null;
  isDetecting = false;
  button.disabled = false;
  if (mode === 'camera') button.innerHTML = 'Start live detection <span>→</span>';
}

stopCamera.addEventListener('click', stopLiveCamera);

async function runLiveDetection() {
  if (!stream || isDetecting) return;
  isDetecting = true;
  button.disabled = true;
  button.innerHTML = 'Live detection running <span class="spinner"></span>';
  statusDot.classList.add('working');
  const canvas = document.createElement('canvas');
  canvas.width = cameraPreview.videoWidth || 640;
  canvas.height = cameraPreview.videoHeight || 480;
  const context = canvas.getContext('2d');

  const processFrame = async () => {
    if (!stream || mode !== 'camera') return;
    context.drawImage(cameraPreview, 0, 0, canvas.width, canvas.height);
    const blob = await new Promise(resolve => canvas.toBlob(resolve, 'image/jpeg', .72));
    if (!blob) return scheduleNext();
    const payload = new FormData();
    payload.append('frame', blob, 'camera.jpg');
    payload.append('model', document.querySelector('#model').value);
    payload.append('confidence', confidence.value);
    try {
      const response = await fetch('/api/detect-frame', { method: 'POST', body: payload });
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || 'Live detection failed.');
      resultImage.src = data.frame;
      downloadResult.href = data.frame;
      downloadResult.hidden = false;
      resultImage.hidden = false;
      imageStage.classList.add('has-result');
      resultCount.textContent = `${data.detection_count} object${data.detection_count === 1 ? '' : 's'} detected · live`;
      statusDot.classList.remove('working');
      statusDot.classList.add('complete');
      renderDetections(data.detections);
      updateMetrics(data.detections);
    } catch (error) {
      errorMessage.textContent = error.message;
      stopLiveCamera();
      return;
    }
    scheduleNext();
  };
  const scheduleNext = () => { if (stream && mode === 'camera') liveLoop = setTimeout(processFrame, 30); };
  processFrame();
}

window.addEventListener('beforeunload', stopLiveCamera);

clearResult.addEventListener('click', () => {
  stopLiveCamera();
  form.reset();
  confidenceValue.value = '25%';
  fileName.textContent = 'No image selected';
  resultImage.removeAttribute('src');
  resultImage.hidden = true;
  imageStage.classList.remove('has-result');
  resultCount.textContent = 'Waiting for an image';
  statusDot.classList.remove('working', 'complete');
  section.hidden = true;
  downloadResult.hidden = true;
  [metricCount, metricClasses, metricConfidence].forEach(metric => metric.textContent = '—');
  errorMessage.textContent = '';
});

function updateMetrics(detections) {
  metricCount.textContent = detections.length;
  metricClasses.textContent = new Set(detections.map(item => item.label)).size;
  metricConfidence.textContent = detections.length
    ? `${Math.round(detections.reduce((sum, item) => sum + item.confidence, 0) / detections.length)}%`
    : '—';
  metricModel.textContent = document.querySelector('#model').value === 'yolo11s' ? 'YOLO11' : 'YOLOv8';
}

function renderDetections(detections) {
  section.hidden = false;
  list.replaceChildren();
  if (!detections.length) {
    list.innerHTML = '<p class="no-results">No objects passed the selected confidence threshold.</p>';
    return;
  }
  detections.forEach((detection, index) => {
    const item = document.createElement('article');
    item.className = 'detection';
    item.innerHTML = `<span class="detection-index">${String(index + 1).padStart(2, '0')}</span><strong>${detection.label}</strong><div class="meter"><i style="width:${detection.confidence}%"></i></div><span>${detection.confidence}%</span>`;
    list.append(item);
  });
}
