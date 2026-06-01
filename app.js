import { FaceLandmarker, FilesetResolver } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@latest";

const video = document.querySelector("#camera");
const canvas = document.querySelector("#outputCanvas");
const ctx = canvas.getContext("2d");

const startButton = document.querySelector("#startButton");
const stopButton = document.querySelector("#stopButton");
const captureButton = document.querySelector("#captureButton");
const flipButton = document.querySelector("#flipButton");
const statusText = document.querySelector("#statusText");
const loadingOverlay = document.querySelector("#loadingOverlay");

const scaleRange = document.querySelector("#scaleRange");
const offsetYRange = document.querySelector("#offsetYRange");
const offsetXRange = document.querySelector("#offsetXRange");
const showGuides = document.querySelector("#showGuides");
const faceShapeSelect = document.querySelector("#faceShapeSelect");
const recommendation = document.querySelector("#recommendation");
const glassesButtons = [...document.querySelectorAll(".glasses-option")];
const qrCodeContainer = document.querySelector("#qrCode");
const qrUrl = document.querySelector("#qrUrl");

const GLASSES = {
  round: {
    label: "라운드",
    src: "assets/glasses-round.svg",
    widthMultiplier: 2.18,
    verticalBias: 0.02,
  },
  square: {
    label: "사각테",
    src: "assets/glasses-square.svg",
    widthMultiplier: 2.25,
    verticalBias: 0.02,
  },
  sunglasses: {
    label: "선글라스",
    src: "assets/glasses-sunglasses.svg",
    widthMultiplier: 2.32,
    verticalBias: 0.04,
  },
};

const FACE_RECOMMENDATIONS = {
  round: "둥근 얼굴형은 얼굴 곡선을 보완하는 사각테, 웰링턴형 프레임이 잘 어울립니다. 각이 있는 프레임은 인상을 또렷하게 만들어줍니다.",
  square: "각진 얼굴형은 부드러운 인상을 주는 라운드형, 보스턴형 프레임이 좋습니다. 너무 각진 프레임은 턱선을 더 강하게 보이게 할 수 있습니다.",
  long: "긴 얼굴형은 세로폭이 있는 프레임이나 웰링턴형이 좋습니다. 너무 좁고 얇은 프레임보다 얼굴 길이감을 분산시키는 디자인이 어울립니다.",
  oval: "계란형 얼굴은 비율이 안정적이라 대부분의 프레임이 잘 어울립니다. 과제 데모에서는 라운드, 사각테, 선글라스를 자유롭게 비교해보면 좋습니다.",
};

const loadedGlasses = new Map();
let selectedGlasses = "round";
let faceLandmarker = null;
let stream = null;
let animationId = null;
let cameraFacingMode = "user";
let lastVideoTime = -1;
let smoothed = null;
let isRunning = false;

function setStatus(message, showOverlay = true) {
  statusText.textContent = message;
  loadingOverlay.classList.toggle("visible", showOverlay);
}

function loadImage(src) {
  return new Promise((resolve, reject) => {
    const image = new Image();
    image.onload = () => resolve(image);
    image.onerror = reject;
    image.src = src;
  });
}

async function preloadGlasses() {
  await Promise.all(
    Object.entries(GLASSES).map(async ([key, item]) => {
      const image = await loadImage(item.src);
      loadedGlasses.set(key, image);
    })
  );
}

async function createFaceLandmarker() {
  if (faceLandmarker) return faceLandmarker;

  const vision = await FilesetResolver.forVisionTasks(
    "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@latest/wasm"
  );

  faceLandmarker = await FaceLandmarker.createFromOptions(vision, {
    baseOptions: {
      modelAssetPath:
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task",
      delegate: "GPU",
    },
    runningMode: "VIDEO",
    numFaces: 1,
    minFaceDetectionConfidence: 0.5,
    minFacePresenceConfidence: 0.5,
    minTrackingConfidence: 0.5,
  });

  return faceLandmarker;
}

async function startCamera() {
  try {
    setStatus("얼굴 인식 모델을 불러오는 중입니다...", true);
    startButton.disabled = true;

    await preloadGlasses();
    await createFaceLandmarker();

    if (!navigator.mediaDevices?.getUserMedia) {
      throw new Error("이 브라우저는 카메라 접근을 지원하지 않습니다. Chrome, Edge, Safari 최신 버전으로 실행해주세요.");
    }

    if (stream) stopCamera(false);

    stream = await navigator.mediaDevices.getUserMedia({
      video: {
        facingMode: cameraFacingMode,
        width: { ideal: 1280 },
        height: { ideal: 720 },
      },
      audio: false,
    });

    video.srcObject = stream;
    await video.play();

    isRunning = true;
    lastVideoTime = -1;
    smoothed = null;

    stopButton.disabled = false;
    captureButton.disabled = false;
    flipButton.disabled = false;
    setStatus("얼굴을 화면 중앙에 맞춰주세요.", false);

    renderLoop();
  } catch (error) {
    console.error(error);
    startButton.disabled = false;
    stopButton.disabled = true;
    captureButton.disabled = true;
    flipButton.disabled = true;
    setStatus(`실행 실패: ${error.message}`, true);
  }
}

function stopCamera(showMessage = true) {
  isRunning = false;
  if (animationId) cancelAnimationFrame(animationId);
  animationId = null;

  if (stream) {
    stream.getTracks().forEach((track) => track.stop());
    stream = null;
  }

  video.srcObject = null;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  startButton.disabled = false;
  stopButton.disabled = true;
  captureButton.disabled = true;
  flipButton.disabled = true;

  if (showMessage) setStatus("카메라 시작 버튼을 눌러주세요.", true);
}

async function flipCamera() {
  cameraFacingMode = cameraFacingMode === "user" ? "environment" : "user";
  stopCamera(false);
  await startCamera();
}

function resizeCanvasToVideo() {
  const width = video.videoWidth || 1280;
  const height = video.videoHeight || 720;

  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
  }
}

function getPoint(landmarks, index) {
  const point = landmarks[index];
  return {
    x: (1 - point.x) * canvas.width,
    y: point.y * canvas.height,
    z: point.z,
  };
}

function lerp(a, b, t) {
  return a + (b - a) * t;
}

function smoothPose(next) {
  if (!smoothed) {
    smoothed = { ...next };
    return smoothed;
  }

  const t = 0.38;
  smoothed.x = lerp(smoothed.x, next.x, t);
  smoothed.y = lerp(smoothed.y, next.y, t);
  smoothed.width = lerp(smoothed.width, next.width, t);
  smoothed.height = lerp(smoothed.height, next.height, t);

  let angleDelta = next.angle - smoothed.angle;
  while (angleDelta > Math.PI) angleDelta -= Math.PI * 2;
  while (angleDelta < -Math.PI) angleDelta += Math.PI * 2;
  smoothed.angle += angleDelta * t;

  return smoothed;
}

function drawMirroredVideo() {
  ctx.save();
  ctx.translate(canvas.width, 0);
  ctx.scale(-1, 1);
  ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
  ctx.restore();
}

function drawGuides(a, b, center) {
  ctx.save();
  ctx.fillStyle = "rgba(37, 99, 235, 0.95)";
  [a, b, center].forEach((p) => {
    ctx.beginPath();
    ctx.arc(p.x, p.y, 6, 0, Math.PI * 2);
    ctx.fill();
  });
  ctx.strokeStyle = "rgba(255, 255, 255, 0.95)";
  ctx.lineWidth = 3;
  ctx.beginPath();
  ctx.moveTo(a.x, a.y);
  ctx.lineTo(b.x, b.y);
  ctx.stroke();
  ctx.restore();
}

function drawGlasses(landmarks) {
  // Face mesh indices 33 and 263 correspond to the outside corners around both eyes.
  const eyeA = getPoint(landmarks, 33);
  const eyeB = getPoint(landmarks, 263);

  const center = {
    x: (eyeA.x + eyeB.x) / 2,
    y: (eyeA.y + eyeB.y) / 2,
  };

  const dx = eyeB.x - eyeA.x;
  const dy = eyeB.y - eyeA.y;
  const eyeDistance = Math.hypot(dx, dy);
  const angle = Math.atan2(dy, dx);

  const config = GLASSES[selectedGlasses];
  const image = loadedGlasses.get(selectedGlasses);
  if (!image || eyeDistance < 10) return;

  const userScale = Number(scaleRange.value);
  const offsetX = Number(offsetXRange.value) * eyeDistance;
  const offsetY = (Number(offsetYRange.value) + config.verticalBias) * eyeDistance;
  const width = eyeDistance * config.widthMultiplier * userScale;
  const height = width * (image.naturalHeight / image.naturalWidth);

  const pose = smoothPose({
    x: center.x + offsetX,
    y: center.y + offsetY,
    angle,
    width,
    height,
  });

  ctx.save();
  ctx.translate(pose.x, pose.y);
  ctx.rotate(pose.angle);
  ctx.drawImage(image, -pose.width / 2, -pose.height / 2, pose.width, pose.height);
  ctx.restore();

  if (showGuides.checked) drawGuides(eyeA, eyeB, center);
}

function renderLoop() {
  if (!isRunning) return;
  resizeCanvasToVideo();
  drawMirroredVideo();

  if (video.currentTime !== lastVideoTime) {
    const results = faceLandmarker.detectForVideo(video, performance.now());
    if (results.faceLandmarks?.length) {
      drawGlasses(results.faceLandmarks[0]);
    } else {
      smoothed = null;
      ctx.save();
      ctx.fillStyle = "rgba(15, 23, 42, 0.68)";
      ctx.fillRect(24, 24, 310, 54);
      ctx.fillStyle = "#fff";
      ctx.font = "700 22px system-ui, sans-serif";
      ctx.fillText("얼굴을 화면 중앙에 맞춰주세요", 42, 59);
      ctx.restore();
    }
    lastVideoTime = video.currentTime;
  }

  animationId = requestAnimationFrame(renderLoop);
}

function captureImage() {
  if (!canvas.width || !canvas.height) return;
  const link = document.createElement("a");
  const time = new Date().toISOString().replace(/[:.]/g, "-");
  link.download = `ar-glasses-demo-${time}.png`;
  link.href = canvas.toDataURL("image/png");
  link.click();
}

function updateRecommendation() {
  recommendation.textContent = FACE_RECOMMENDATIONS[faceShapeSelect.value];
}

function generateQRCode() {
  if (!qrCodeContainer) return;

  // Use an HTTPS deployment URL (for example, GitHub Pages or Vercel) when scanning from another device.
  // A localhost URL points back to the device that scanned it, so it normally cannot open this demo remotely.
  const pageUrl = window.location.href;
  qrCodeContainer.replaceChildren();
  if (qrUrl) qrUrl.textContent = pageUrl;

  if (!window.QRCode) {
    qrCodeContainer.textContent = "QR 코드를 불러오지 못했습니다.";
    console.warn("qrcodejs failed to load.");
    return;
  }

  new window.QRCode(qrCodeContainer, {
    text: pageUrl,
    width: 180,
    height: 180,
    colorDark: "#0f172a",
    colorLight: "#ffffff",
    correctLevel: window.QRCode.CorrectLevel.M,
  });
}

glassesButtons.forEach((button) => {
  button.addEventListener("click", () => {
    selectedGlasses = button.dataset.glasses;
    glassesButtons.forEach((b) => b.classList.toggle("active", b === button));
    smoothed = null;
  });
});

startButton.addEventListener("click", startCamera);
stopButton.addEventListener("click", () => stopCamera(true));
flipButton.addEventListener("click", flipCamera);
captureButton.addEventListener("click", captureImage);
faceShapeSelect.addEventListener("change", updateRecommendation);
window.addEventListener("beforeunload", () => stopCamera(false));

updateRecommendation();
generateQRCode();
