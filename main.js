const PROBABILITY_THRESHOLD = 0.7;
const HISTORY_PER_PAGE = 5;
const emotionMap = {
    happy: "Senang 😊",
    sad: "Sedih 😢",
    angry: "Marah 😡",
    surprised: "Terkejut 😲",
    neutral: "Netral 😐",
    fear: "Takut 😱",
    disgust: "Jijik 🤢"
};

const webcam = document.getElementById("webcam"), preview = document.getElementById("preview"),
    result = document.getElementById("result"), container = document.getElementById("camera-container"),
    loginBtn = document.getElementById("login-btn"), historyList = document.getElementById("history-list"),
    loadingText = document.getElementById("loading-text"), canvas = document.getElementById("overlay"),
    ctx = canvas.getContext("2d"), prevBtn = document.getElementById("prev-btn"),
    nextBtn = document.getElementById("next-btn"), progressBar = document.getElementById("scan-progress"),
    modeSelect = document.getElementById("detection-mode");

let tmModel, faceApiModelLoaded = false, isCameraActive = false, lastDetectedLabel = "",
    detectionLoopId, historyCurrentPage = 1, indonesianFemaleVoice, currentMode = "tensorflow";
let MODEL_URL = localStorage.getItem("teachableModelURL") || "";

// Paksa backend WebGL
tf.setBackend('webgl').then(() => console.log('WebGL backend set')).catch(err => console.error('WebGL setup error:', err));

document.addEventListener("DOMContentLoaded", async () => {
    await loadVoices();
    if (window.speechSynthesis.onvoiceschanged !== undefined) {
        window.speechSynthesis.onvoiceschanged = loadVoices;
    }
    await initializeModels();
    renderHistory();
});

async function initializeModels() {
    if (!MODEL_URL) {
        loadingText.textContent = "⚠️ Belum ada model! Buka Admin Trainer dulu.";
        return;
    }
    if (!MODEL_URL.endsWith("/")) MODEL_URL += "/";
    loadingText.textContent = "⏳ Memuat model Teachable Machine & Face API...";

    try {
        const [loadedTmModel] = await Promise.all([
            tmImage.load(MODEL_URL + "model.json", MODEL_URL + "metadata.json"),
            faceapi.nets.tinyFaceDetector.loadFromUri("./weights").then(() => {
                console.log("TinyFaceDetector loaded");
            }),
            faceapi.nets.faceExpressionNet.loadFromUri("./weights").then(() => {
                console.log("FaceExpressionNet loaded");
            })
        ]);
        tmModel = loadedTmModel;
        faceApiModelLoaded = true;
        loadingText.textContent = "✅ Model siap digunakan!";
    } catch (e) {
        loadingText.textContent = "❌ Gagal memuat model. Cek URL & folder 'weights'.";
        console.error("Error memuat model:", e);
        alert("Gagal memuat model. Pastikan URL Teachable Machine valid dan folder 'weights' ada.");
    }
}

function switchMode() {
    currentMode = modeSelect.value;
    document.getElementById("tensorflow-menu").style.display = currentMode === "tensorflow" ? "block" : "none";
    document.getElementById("face-api-menu").style.display = currentMode === "face-api" ? "block" : "none";
    stopAll();
    result.textContent = "Belum ada deteksi...";
}

async function startCamera(mode) {
    if (!tmModel || (mode === "face-api" && !faceApiModelLoaded)) return alert("Model belum siap, silakan tunggu.");
    stopAll();
    currentMode = mode;
    preview.style.display = "none";
    webcam.style.display = "block";
    document.getElementById("stop-camera-btn").style.display = "inline-block";

    try {
        const stream = await navigator.mediaDevices.getUserMedia({ video: { width: 320, height: 240 } });
        webcam.srcObject = stream;
        await new Promise((resolve, reject) => {
            webcam.onloadedmetadata = () => {
                webcam.play().then(resolve).catch(err => reject(new Error("Failed to play webcam: " + err.message)));
            };
            webcam.onerror = () => reject(new Error("Webcam stream error"));
        });
        if (webcam.readyState >= 2 && webcam.videoWidth > 0 && webcam.videoHeight > 0) {
            canvas.width = webcam.videoWidth;
            canvas.height = webcam.videoHeight;
            isCameraActive = true;
            progressBar.style.display = "block";
            progressBar.value = 0;
            // Tambah delay 500ms buat pastiin webcam stabil
            await new Promise(resolve => setTimeout(resolve, 500));
            detectionLoop();
        } else {
            throw new Error("Webcam not ready or invalid dimensions");
        }
    } catch (err) {
        alert("Tidak bisa mengakses kamera. Pastikan izin diberikan dan webcam berfungsi.");
        console.error("Camera error:", err);
        document.getElementById("stop-camera-btn").style.display = "none";
        result.textContent = "❌ Gagal memulai kamera. Cek izin atau perangkat.";
        progressBar.style.display = "none";
    }
}

function uploadImage(mode) {
    const input = document.createElement("input");
    input.type = "file"; input.accept = "image/*";
    input.onchange = async (e) => {
        const file = e.target.files[0];
        if (!file) return;
        if (file.size > 5 * 1024 * 1024) {
            alert("File terlalu besar! Maksimum 5MB.");
            return;
        }
        stopAll();
        currentMode = mode;
        webcam.style.display = "none";
        preview.src = URL.createObjectURL(file);
        preview.style.display = "block";
        if (!tmModel) return alert("Model belum siap.");
        progressBar.style.display = "block";
        progressBar.value = 0;
        preview.onload = async () => {
            canvas.width = preview.naturalWidth;
            canvas.height = preview.naturalHeight;
            try {
                const predictions = await tmModel.predict(preview);
                progressBar.value = 100;
                await handlePrediction(predictions, preview);
            } catch (err) {
                console.error("Upload prediction error:", err);
                result.textContent = "❌ Error saat deteksi gambar: " + err.message;
            } finally {
                URL.revokeObjectURL(preview.src);
                progressBar.style.display = "none";
            }
        };
    };
    input.click();
}

function stopAll() {
    isCameraActive = false;
    if (webcam.srcObject) {
        webcam.srcObject.getTracks().forEach(track => track.stop());
        webcam.srcObject = null;
    }
    if (detectionLoopId) cancelAnimationFrame(detectionLoopId);
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    container.classList.remove("active", "success");
    document.getElementById("stop-camera-btn").style.display = "none";
    progressBar.style.display = "none";
    loginBtn.style.display = "none";
}

async function detectionLoop() {
    if (!isCameraActive || !tmModel) return;
    try {
        if (webcam.readyState < 2 || webcam.videoWidth === 0 || webcam.videoHeight === 0) {
            throw new Error("Webcam not ready for prediction");
        }
        progressBar.value = Math.min(progressBar.value + 10, 100); // Simulasi progress
        const predictions = await tmModel.predict(webcam);
        progressBar.value = 100;
        await handlePrediction(predictions, webcam);
        detectionLoopId = requestAnimationFrame(detectionLoop);
    } catch (err) {
        console.error("Detection loop error:", err);
        result.textContent = "❌ Error saat deteksi: " + err.message;
        stopAll();
    }
}

async function handlePrediction(predictions, sourceElement) {
    if (!predictions || predictions.length === 0) {
        result.textContent = "🤔 Tidak ada prediksi tersedia.";
        progressBar.style.display = "none";
        return;
    }
    const bestPrediction = predictions.reduce((max, p) => p.probability > max.probability ? p : max);

    if (bestPrediction.probability < PROBABILITY_THRESHOLD) {
        result.textContent = "🤔 Tidak ada objek yang dikenali...";
        container.classList.remove("active", "success");
        loginBtn.style.display = "none";
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        lastDetectedLabel = "";
        progressBar.style.display = "none";
        return;
    }

    container.classList.add("active");
    container.classList.remove("success");
    const tmLabel = bestPrediction.className.toLowerCase();
    const isHumanClass = tmLabel.includes("manusia");
    const isAnimalClass = ["kucing", "anjing", "burung", "hewan"].some(e => tmLabel.includes(e));

    ctx.clearRect(0, 0, canvas.width, canvas.height);

    if (currentMode === "tensorflow") {
        // Mode TensorFlow: Deteksi manusia/hewan
        if (isHumanClass) {
            result.textContent = `👤 Manusia terdeteksi`;
            speak("Manusia terdeteksi");
            saveHistory("Manusia", bestPrediction.probability);
        } else if (isAnimalClass) {
            result.textContent = `🐾 Hewan: ${tmLabel}`;
            speak(`Saya melihat ${tmLabel}`);
            saveHistory(tmLabel, bestPrediction.probability);
        } else {
            result.textContent = `📷 Objek: ${tmLabel}`;
            speak(`Objek terdeteksi, ${tmLabel}`);
            saveHistory(tmLabel, bestPrediction.probability);
        }
        lastDetectedLabel = tmLabel;
        loginBtn.style.display = "none";
        progressBar.style.display = "none";
    } else if (currentMode === "face-api") {
        // Mode Face-API: Deteksi emosi (khusus manusia)
        if (isAnimalClass) {
            result.textContent = "😸 Masih susah cek emosi hewan mah!";
            speak("Masih susah cek emosi hewan mah");
            saveHistory("Hewan (Emosi Tidak Didukung)", bestPrediction.probability);
            lastDetectedLabel = "Hewan";
            loginBtn.style.display = "none";
            progressBar.style.display = "none";
            return;
        }
        if (!isHumanClass) {
            result.textContent = `📷 Objek: ${tmLabel} (Bukan manusia, emosi tidak didukung)`;
            speak(`Objek ${tmLabel}, bukan manusia`);
            saveHistory(tmLabel, bestPrediction.probability);
            lastDetectedLabel = tmLabel;
            loginBtn.style.display = "none";
            progressBar.style.display = "none";
            return;
        }
        if (!faceApiModelLoaded) {
            result.textContent = "⚠️ Model Face-API belum siap.";
            progressBar.style.display = "none";
            return;
        }

        const displaySize = { width: sourceElement.offsetWidth, height: sourceElement.offsetHeight };
        const faceDetectorOptions = new faceapi.TinyFaceDetectorOptions({
            inputSize: 160,
            scoreThreshold: 0.5
        });

        try {
            // Tambah delay 100ms buat pastiin frame stabil
            await new Promise(resolve => setTimeout(resolve, 100));
            await tf.nextFrame(); // Gunakan tf.nextFrame dari tfjs
            const detections = await faceapi.detectAllFaces(sourceElement, faceDetectorOptions).withFaceExpressions();
            const resizedDetections = faceapi.resizeResults(detections, displaySize);

            if (resizedDetections.length > 0) {
                container.classList.add("success");
                const expressions = resizedDetections[0].expressions;
                const dominantEmotion = Object.keys(expressions).reduce((a, b) => expressions[a] > expressions[b] ? a : b);
                const emotionText = emotionMap[dominantEmotion] || "Emosi tidak dikenal";

                if (emotionText !== lastDetectedLabel) {
                    result.textContent = `Anda terlihat: ${emotionText}`;
                    speak(`Anda terlihat ${emotionText.split(' ')[0]}`);
                    saveHistory(emotionText, resizedDetections[0].detection.score);
                    lastDetectedLabel = emotionText;
                }
                loginBtn.style.display = "inline-block";

                resizedDetections.forEach(detection => {
                    const box = detection.detection.box;
                    ctx.strokeStyle = '#00cc66';
                    ctx.lineWidth = 3;
                    ctx.strokeRect(box.x, box.y, box.width, box.height);
                    ctx.font = '16px Poppins';
                    ctx.fillStyle = '#00cc66';
                    ctx.fillText(emotionText, box.x, box.y > 20 ? box.y - 5 : 20);
                });
            } else {
                result.textContent = `👤 Manusia terdeteksi, wajah tidak jelas.`;
                container.classList.remove("success");
                loginBtn.style.display = "none";
            }
            progressBar.style.display = "none";
        } catch (err) {
            console.error("Face detection error:", err);
            result.textContent = `⚠️ Error saat mendeteksi wajah: ${err.message}`;
            loginBtn.style.display = "none";
            progressBar.style.display = "none";
        }
    }
}

function login() {
    alert("✅ Login berhasil dengan wajah!");
    localStorage.setItem("loginStatus", "true");
    window.location.href = "dashboard.html";
}

function openAdmin() { window.location.href = "admin-model-trainer.html"; }

async function loadVoices() {
    const voices = await window.speechSynthesis.getVoices();
    indonesianFemaleVoice = voices.find(v => v.lang.includes('id') && v.name.toLowerCase().includes('female'))
        || voices.find(v => v.lang.includes('id-ID'))
        || voices.find(v => v.lang.includes('id'));
}

function speak(text) {
    if (!('speechSynthesis' in window)) return;
    const utterance = new SpeechSynthesisUtterance(text);
    if (indonesianFemaleVoice) utterance.voice = indonesianFemaleVoice;
    utterance.lang = 'id-ID';
    utterance.rate = 0.95;
    window.speechSynthesis.cancel();
    window.speechSynthesis.speak(utterance);
}

function saveHistory(label, prob) {
    const history = JSON.parse(localStorage.getItem("detections") || "[]");
    history.unshift({ time: new Date().toLocaleTimeString('id-ID'), label: label, prob: (prob * 100).toFixed(1) });
    localStorage.setItem("detections", JSON.stringify(history));
    renderHistory();
}

function renderHistory() {
    const history = JSON.parse(localStorage.getItem("detections") || "[]");
    const start = (historyCurrentPage - 1) * HISTORY_PER_PAGE;
    const pageItems = history.slice(start, start + HISTORY_PER_PAGE);
    historyList.innerHTML = pageItems.length > 0 ? pageItems.map(i => `<li>${i.time} - ${i.label} (${i.prob}%)</li>`).join("") : "<li>Belum ada data</li>";
    prevBtn.classList.toggle("disabled", historyCurrentPage === 1);
    nextBtn.classList.toggle("disabled", start + HISTORY_PER_PAGE >= history.length);
}

function nextPage() {
    const history = JSON.parse(localStorage.getItem("detections") || "[]");
    if (historyCurrentPage * HISTORY_PER_PAGE < history.length) { historyCurrentPage++; renderHistory(); }
}

function prevPage() { if (historyCurrentPage > 1) { historyCurrentPage--; renderHistory(); } }

function clearHistory() {
    if (confirm("Yakin ingin menghapus semua riwayat?")) {
        localStorage.removeItem("detections");
        historyCurrentPage = 1;
        renderHistory();
    }
}