let useWebcam = false;
let sentence = "";
let lastLetter = "";
let stableCount = 0;
let lastAddedTime = 0;
let intervalId = null;

// 🔥 NEW (smooth box)
let smoothBox = null;

// Elements
const uploadTab = document.getElementById("uploadTab");
const liveTab = document.getElementById("liveTab");
const uploadSection = document.getElementById("uploadSection");
const liveSection = document.getElementById("liveSection");

const dropZone = document.getElementById("dropZone");
const mediaUpload = document.getElementById("mediaUpload");

const preview = document.getElementById("preview");
const webcam = document.getElementById("webcam");

const predictBtn = document.getElementById("predictBtn");
const loader = document.getElementById("loader");

const resultBox = document.getElementById("result");
const confidenceBox = document.getElementById("confidence");
const historyList = document.getElementById("historyList");

// ---------------- TAB SWITCH ---------------- //

uploadTab.onclick = () => {
    useWebcam = false;

    uploadSection.classList.remove("hidden");
    liveSection.classList.add("hidden");

    uploadTab.classList.add("active");
    liveTab.classList.remove("active");

    if (intervalId) {
        clearInterval(intervalId);
        intervalId = null;
    }
};

liveTab.onclick = () => {
    useWebcam = true;

    uploadSection.classList.add("hidden");
    liveSection.classList.remove("hidden");

    liveTab.classList.add("active");
    uploadTab.classList.remove("active");

    startWebcam();

    lastLetter = "";
    stableCount = 0;
    lastAddedTime = 0;

    document.getElementById("overlayCanvas").style.display = "block";
};

// ---------------- FILE UPLOAD ---------------- //

dropZone.onclick = () => mediaUpload.click();

mediaUpload.onchange = function () {
    handleMedia(this.files[0]);
};

function handleMedia(file) {
    if (!file) return;

    preview.innerHTML = "";

    let url = URL.createObjectURL(file);

    if (file.type.startsWith("image")) {
        let img = document.createElement("img");
        img.src = url;
        preview.appendChild(img);
    } 
    else if (file.type.startsWith("video")) {
        let video = document.createElement("video");
        video.src = url;
        video.controls = true;
        preview.appendChild(video);
    }
}

// ---------------- WEBCAM ---------------- //

async function startWebcam() {
    if (webcam.srcObject) return;

    let stream = await navigator.mediaDevices.getUserMedia({ video: true });
    webcam.srcObject = stream;
}

// ---------------- BUTTON ---------------- //

predictBtn.onclick = async () => {

    loader.classList.remove("hidden");

    if (useWebcam) {

        if (!webcam.srcObject) {
            await startWebcam();
            await new Promise(resolve => setTimeout(resolve, 500));
        }

        if (intervalId) {
            clearInterval(intervalId);
            intervalId = null;
        }

        startLivePrediction();

        loader.classList.add("hidden");
        return;
    }

    const file = mediaUpload.files[0];

    if (!file) {
        alert("Upload a file first");
        loader.classList.add("hidden");
        return;
    }

    const formData = new FormData();
    formData.append("file", file);

    let endpoint = file.type.startsWith("image") 
        ? "/predict_image" 
        : "/predict_video";

    const response = await fetch(endpoint, {
        method: "POST",
        body: formData
    });

    const data = await response.json();

    updatePrediction(data.prediction, data.confidence);

    loader.classList.add("hidden");
};

// ---------------- PREDICTION ---------------- //

function updatePrediction(text, confidence) {

    if (text === "No Hand") return;

    // ❌ skip unwanted labels completely
    if (text === "nothing") return;

    if (!useWebcam) {
        handleText(text);
        updateUI(text, confidence);
        return;
    }

    if (confidence < 0.4) return;

    let currentTime = Date.now();

    if (currentTime - lastAddedTime < 500) return;

    if (text === lastLetter) {
        stableCount++;
    } else {
        stableCount = 1;
        lastLetter = text;
    }

    if (stableCount < 2) return;

    lastAddedTime = currentTime;

    handleText(text);
    updateUI(text, confidence);

    stableCount = 0;
    lastLetter = "";
}

// ---------------- TEXT ---------------- //

function handleText(text) {

    if (text === "space") {
        if (!sentence.endsWith(" ")) sentence += " ";
    } 
    else if (text === "del") {
        sentence = sentence.slice(0, -1);
    } 
    else if (text === "nothing") {
        return;
    } 
    else {
        sentence += text;
    }
}

// ---------------- UI ---------------- //

function updateUI(text, confidence) {

    // ❌ do not show "nothing" or "space" in UI history
    if (text === "nothing" || text === "space") return;

    resultBox.innerText = sentence;

    confidenceBox.innerText =
        "Confidence: " + (confidence * 100).toFixed(2) + "%";

    addHistory(text);
}

// ---------------- HISTORY ---------------- //

function addHistory(letter) {

    // ❌ skip unwanted labels
    if (letter === "nothing" || letter === "space") return;

    let li = document.createElement("li");
    li.innerText = letter;
    historyList.appendChild(li);
}

// ---------------- LIVE ---------------- //

function startLivePrediction() {

    if (intervalId) clearInterval(intervalId);

    const canvas = document.getElementById("overlayCanvas");
    const ctx = canvas.getContext("2d");

    intervalId = setInterval(async () => {

        if (!useWebcam) return;
        if (!webcam.videoWidth) return;

        canvas.width = webcam.videoWidth;
        canvas.height = webcam.videoHeight;

        ctx.clearRect(0, 0, canvas.width, canvas.height);

        const tempCanvas = document.createElement("canvas");
        const tempCtx = tempCanvas.getContext("2d");

        tempCanvas.width = 224;
        tempCanvas.height = 224;

        tempCtx.drawImage(webcam, 0, 0, 224, 224);

        const blob = await new Promise(resolve =>
            tempCanvas.toBlob(resolve, "image/jpeg", 0.6)
        );

        const formData = new FormData();
        formData.append("file", blob, "frame.jpg");

        const response = await fetch("/predict_image", {
            method: "POST",
            body: formData
        });

        const result = await response.json();

        if (result.box) {

            const box = result.box;

            let scaleX = webcam.videoWidth / 320;
            let scaleY = webcam.videoHeight / 240;

            let targetBox = {
                x: box.x_min * scaleX,
                y: box.y_min * scaleY,
                w: (box.x_max - box.x_min) * scaleX,
                h: (box.y_max - box.y_min) * scaleY
            };

            if (!smoothBox) {
                smoothBox = targetBox;
            } else {
                let alpha = 0.2;

                smoothBox.x += (targetBox.x - smoothBox.x) * alpha;
                smoothBox.y += (targetBox.y - smoothBox.y) * alpha;
                smoothBox.w += (targetBox.w - smoothBox.w) * alpha;
                smoothBox.h += (targetBox.h - smoothBox.h) * alpha;
            }

            ctx.strokeStyle = "#00ff88";
            ctx.lineWidth = 2;
            ctx.shadowColor = "#00ff88";
            ctx.shadowBlur = 6;

            ctx.strokeRect(
                smoothBox.x,
                smoothBox.y,
                smoothBox.w,
                smoothBox.h
            );
        }

        updatePrediction(result.prediction, result.confidence);

    }, 300);
}

// ---------------- SPEAK ---------------- //

function speakText() {
    const speech = new SpeechSynthesisUtterance(sentence);
    speech.lang = "en-US";
    speechSynthesis.speak(speech);
}

// ---------------- RESET ---------------- //

function resetText() {

    sentence = "";
    resultBox.innerText = "---";
    historyList.innerHTML = "";
    confidenceBox.innerText = "Confidence: --";

    mediaUpload.value = "";
    preview.innerHTML = "";

    if (webcam.srcObject) {
        webcam.srcObject.getTracks().forEach(track => track.stop());
        webcam.srcObject = null;
    }

    if (intervalId) {
        clearInterval(intervalId);
        intervalId = null;
    }

    useWebcam = false;
    smoothBox = null;

    lastLetter = "";
    stableCount = 0;
    lastAddedTime = 0;

    const canvas = document.getElementById("overlayCanvas");
    const ctx = canvas.getContext("2d");

    ctx.clearRect(0, 0, canvas.width, canvas.height);

    document.getElementById("overlayCanvas").style.display = "none";
}