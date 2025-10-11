// --- Global Variables ---
let tmModel, faceApiModelLoaded = false, isCameraActive = false, detectionLoopId;
let currentMode = "tensorflow", MODEL_URL = localStorage.getItem("teachableModelURL") || "";
const PROBABILITY_THRESHOLD = 0.7;
const HISTORY_PER_PAGE = 5;
let historyCurrentPage = 1;
let lastDetectedLabel = "";

const webcam = document.getElementById("webcam"),
      preview = document.getElementById("preview"),
      canvas = document.getElementById("overlay"),
      ctx = canvas.getContext("2d"),
      result = document.getElementById("result"),
      loginBtn = document.getElementById("login-btn"),
      container = document.getElementById("camera-container"),
      progressBar = document.getElementById("scan-progress"),
      modeSelect = document.getElementById("detection-mode");

// --- Mapping emosi ---
const emotionMap = {
    happy: "Senang 😊",
    sad: "Sedih 😢",
    angry: "Marah 😡",
    surprised: "Terkejut 😲",
    neutral: "Netral 😐",
    fear: "Takut 😱",
    disgust: "Jijik 🤢"
};

// --- Initialize after DOM loaded ---
document.addEventListener("DOMContentLoaded", async () => {
    setupEventListeners();
    tf.setBackend('webgl').then(() => console.log('WebGL backend set'));
    await initializeModels();
    renderHistory();
});

// --- Setup buttons & event listeners ---
function setupEventListeners() {
    modeSelect.addEventListener("change", switchMode);

    document.getElementById("btn-camera").addEventListener("click", showCameraOptions);
    document.getElementById("btn-camera-face").addEventListener("click", showCameraOptions);
    
    document.getElementById("btn-upload-tf").addEventListener("click", () => uploadImage("tensorflow"));
    document.getElementById("btn-upload-face").addEventListener("click", () => uploadImage("face-api"));
    document.getElementById("admin-btn").addEventListener("click", () => window.location.href="admin-model-trainer.html");

    document.getElementById("btn-start-camera").addEventListener("click", startCameraWithChoice);
    document.getElementById("btn-cancel-camera").addEventListener("click", hideCameraOptions);
    document.getElementById("stop-camera-btn").addEventListener("click", stopAll);
    document.getElementById("clear-history-btn").addEventListener("click", clearHistory);
}

// --- Switch detection mode ---
function switchMode() {
    currentMode = modeSelect.value;
    document.getElementById("tensorflow-menu").style.display = currentMode==="tensorflow"?"block":"none";
    document.getElementById("face-api-menu").style.display = currentMode==="face-api"?"block":"none";
    stopAll();
    result.textContent = "Belum ada deteksi...";
}

// --- Camera options ---
function showCameraOptions() { 
    // Menampilkan menu pilihan kamera (sesuai permintaan Anda)
    document.getElementById("camera-options").style.display = "block"; 
}
function hideCameraOptions() { 
    document.getElementById("camera-options").style.display = "none"; 
}
async function startCameraWithChoice() {
    const facing = document.getElementById("camera-select").value;
    hideCameraOptions();
    await startCamera(currentMode, facing);
}

// --- Initialize Models ---
async function initializeModels() {
    const loadingText = document.getElementById("loading-text");
    if (!MODEL_URL) {
        loadingText.textContent = "⚠️ Belum ada model! Buka Admin Trainer dulu.";
        return;
    }
    if (!MODEL_URL.endsWith("/")) MODEL_URL += "/";
    loadingText.textContent = "⏳ Memuat model Teachable Machine & Face API...";

    try {
        tmModel = await tmImage.load(MODEL_URL + "model.json", MODEL_URL + "metadata.json");
        await faceapi.nets.tinyFaceDetector.loadFromUri("./weights");
        await faceapi.nets.faceExpressionNet.loadFromUri("./weights");
        faceApiModelLoaded = true;
        loadingText.textContent = "✅ Model siap digunakan!";
    } catch (e) {
        console.error(e);
        loadingText.textContent = "❌ Gagal memuat model! Pastikan model.json & metadata.json ada.";
    }
}

// ------------------------------------
// --- PERBAIKAN UTAMA: Start camera ---
// ------------------------------------
async function startCamera(mode, facingMode="user") {
    stopAll();
    currentMode = mode;
    preview.style.display = "none";
    webcam.style.display = "block"; 
    document.getElementById("stop-camera-btn").style.display = "inline-block";

    try {
        const stream = await navigator.mediaDevices.getUserMedia({
            video:{
                width: { ideal: 320 }, 
                height: { ideal: 240 },
                facingMode
            }
        });
        webcam.srcObject = stream;

        // ✅ PERBAIKAN KRUSIAL: Tunggu hingga metadata video dimuat
        await new Promise(resolve => {
            webcam.onloadedmetadata = () => {
                resolve();
            };
            if (webcam.readyState >= 2) resolve();
        });
        
        await webcam.play();

        // Atur ukuran canvas agar sesuai dengan resolusi video yang sebenarnya
        canvas.width = webcam.videoWidth;
        canvas.height = webcam.videoHeight;

        // Atur ukuran container agar sesuai dengan resolusi video
        // PENTING: Untuk mobile responsif, kita atur lebar/tinggi container sesuai video
        // agar canvas bisa di-match. Namun, CSS aspect-ratio tetap akan mengontrol tampilan luarnya.
        // Kita hanya perlu memastikan webcam.videoWidth/Height tersedia untuk canvas.
        container.style.width = `${webcam.videoWidth}px`;
        container.style.height = `${webcam.videoHeight}px`;

        isCameraActive = true;
        progressBar.style.display = "block";
        progressBar.value = 0;
        detectionLoop();
    } catch(e) {
        console.error("Error mengakses kamera:", e);
        alert("❌ Tidak bisa mengakses kamera! Pastikan izin diberikan dan Anda menggunakan HTTPS atau localhost.");
        document.getElementById("stop-camera-btn").style.display = "none";
        webcam.style.display = "none";
    }
}

// --- Stop all camera/detection ---
function stopAll() {
    isCameraActive = false;
    if(webcam.srcObject) {
        webcam.srcObject.getTracks().forEach(t => t.stop());
        webcam.srcObject = null;
    }
    if(detectionLoopId) cancelAnimationFrame(detectionLoopId);
    ctx.clearRect(0,0,canvas.width,canvas.height);
    webcam.style.display = "none"; 
    container.classList.remove("active","success");
    document.getElementById("stop-camera-btn").style.display = "none";
    progressBar.style.display = "none";
    loginBtn.style.display = "none";
    
    // Reset ukuran container agar CSS aspect-ratio berfungsi kembali di mobile
    container.style.width = '';
    container.style.height = '';
}

// --- Upload image ---
function uploadImage(mode) {
    const input = document.createElement("input");
    input.type = "file"; input.accept="image/*";
    input.onchange = async e => {
        const file = e.target.files[0];
        if(!file) return;
        stopAll();
        currentMode = mode;
        webcam.style.display="none";
        preview.src = URL.createObjectURL(file);
        preview.style.display = "block";
        
        if (currentMode === "tensorflow" && tmModel) {
            const predictions = await tmModel.predict(preview);
            handlePrediction(predictions, preview);
        } else if (currentMode === "face-api" && faceApiModelLoaded) {
            result.textContent = "Deteksi emosi pada gambar belum diimplementasikan.";
        }
    }
    input.click();
}

// --- Detection Loop (TensorFlow & Face API) ---
async function detectionLoop() {
    if(!isCameraActive) return;

    if (currentMode === "tensorflow" && tmModel) {
        const predictions = await tmModel.predict(webcam);
        await handlePrediction(predictions, webcam);
    } else if (currentMode === "face-api" && faceApiModelLoaded) {
        await detectFaceEmotions(webcam);
    }

    detectionLoopId = requestAnimationFrame(detectionLoop);
}

// --- Face API Detection Logic ---
async function detectFaceEmotions(video) {
    if (video.readyState < 2) return; 

    const detections = await faceapi.detectSingleFace(video, new faceapi.TinyFaceDetectorOptions())
        .withFaceExpressions();

    ctx.clearRect(0, 0, canvas.width, canvas.height);
    
    if (detections) {
        const dims = faceapi.matchDimensions(canvas, video, true);
        const resizedDetection = faceapi.resizeResults(detections, dims);
        
        const expressions = resizedDetection.expressions;
        if (expressions) {
            const bestEmotion = Object.keys(expressions).reduce((a, b) => expressions[a] > expressions[b] ? a : b);
            const probability = expressions[bestEmotion];

            const emotionText = emotionMap[bestEmotion] || bestEmotion;

            result.textContent = `Emosi: ${emotionText} (${(probability*100).toFixed(1)}%)`;

            const box = resizedDetection.detection.box;
            ctx.fillStyle = '#ff4081';
            ctx.fillRect(box.x, box.y - 25, box.width, 25);
            ctx.font = '16px Poppins';
            ctx.fillStyle = 'white';
            ctx.fillText(emotionText, box.x + 5, box.y - 7);

            // Tambahkan ke riwayat deteksi
            if (emotionText !== lastDetectedLabel) {
                addHistory(result.textContent);
                lastDetectedLabel = emotionText;
            }
        }
    } else {
        result.textContent = "Wajah tidak terdeteksi...";
    }
}


// --- Handle predictions (TensorFlow) ---
async function handlePrediction(predictions, sourceElement) {
    if(!predictions || predictions.length===0) { result.textContent="🤔 Tidak ada prediksi"; return; }
    const best = predictions.reduce((a,b)=>a.probability>b.probability?a:b);
    if(best.probability < PROBABILITY_THRESHOLD) { result.textContent="🤔 Objek tidak dikenali"; return; }
    result.textContent = `📷 ${best.className} - ${(best.probability*100).toFixed(1)}%`;
    
    if (best.className !== lastDetectedLabel) {
        addHistory(result.textContent);
        lastDetectedLabel = best.className;
    }
}

// --- History Functions ---
function getHistory() {
    try {
        return JSON.parse(localStorage.getItem("detections")) || [];
    } catch {
        return [];
    }
}
function saveHistory(history) {
    localStorage.setItem("detections", JSON.stringify(history));
}

function addHistory(detectionResult) {
    const history = getHistory();
    const newItem = {
        timestamp: new Date().toLocaleTimeString(),
        result: detectionResult
    };
    history.unshift(newItem); 
    saveHistory(history);
    renderHistory();
}

function renderHistory(){ 
    const history = getHistory();
    const list = document.getElementById("history-list");
    const totalPages = Math.ceil(history.length / HISTORY_PER_PAGE);
    
    if (historyCurrentPage > totalPages && totalPages > 0) {
        historyCurrentPage = totalPages;
    }
    if (historyCurrentPage < 1 && history.length > 0) {
        historyCurrentPage = 1;
    }
    
    list.innerHTML = "";
    if (history.length === 0) {
        list.innerHTML = "<li>Belum ada data</li>";
        document.getElementById("prev-btn").classList.add("disabled");
        document.getElementById("next-btn").classList.add("disabled");
        return;
    }

    const start = (historyCurrentPage - 1) * HISTORY_PER_PAGE;
    const end = start + HISTORY_PER_PAGE;
    const paginatedHistory = history.slice(start, end);

    paginatedHistory.forEach((item, index) => {
        const li = document.createElement("li");
        li.textContent = `${item.timestamp}: ${item.result}`;
        list.appendChild(li);
    });

    document.getElementById("prev-btn").classList.toggle("disabled", historyCurrentPage === 1);
    document.getElementById("next-btn").classList.toggle("disabled", historyCurrentPage === totalPages);
}

// --- Navigation for history ---
document.getElementById("prev-btn").addEventListener("click", () => {
    if (historyCurrentPage > 1) {
        historyCurrentPage--;
        renderHistory();
    }
});

document.getElementById("next-btn").addEventListener("click", () => {
    const history = getHistory();
    const totalPages = Math.ceil(history.length / HISTORY_PER_PAGE);
    if (historyCurrentPage < totalPages) {
        historyCurrentPage++;
        renderHistory();
    }
});

function clearHistory(){ localStorage.removeItem("detections"); renderHistory(); }
