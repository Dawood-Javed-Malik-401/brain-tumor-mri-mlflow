/**
 * NeuroScan AI — Dual-Mode Inference Engine
 * 1. Offline Viva Mode: detects local_server.py (/api/health) and runs live PyTorch CPU inference.
 * 2. Vercel Online Mode: runs exported web/model.onnx directly in the browser via ONNX Runtime Web.
 */

const CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"];
const IMAGENET_MEAN = [0.485, 0.456, 0.406];
const IMAGENET_STD = [0.229, 0.224, 0.225];
const IMAGE_SIZE = 224;

const CLASS_META = {
  glioma: {
    title: "Glioma",
    badge: "Tumor Detected",
    severity: "high",
    summary:
      "Originates in glial cells within the brain or spinal cord. Typically appears as an infiltrative mass with irregular borders on T1-weighted contrast MRI.",
  },
  meningioma: {
    title: "Meningioma",
    badge: "Tumor Detected",
    severity: "medium",
    summary:
      "Arises from the meninges surrounding the brain and spinal cord. Often presents as a well-circumscribed, brightly enhancing dural-based mass.",
  },
  notumor: {
    title: "No Tumor",
    badge: "Clear Scan",
    severity: "low",
    summary:
      "No focal tumor mass pattern detected by the classifier. Always verify with a qualified radiologist for clinical interpretation.",
  },
  pituitary: {
    title: "Pituitary Tumor",
    badge: "Tumor Detected",
    severity: "medium",
    summary:
      "Growth located in the pituitary gland at the base of the brain (sellar region). Usually benign but can affect hormone regulation or optic nerves.",
  },
};

let engineMode = "none"; // "local_pytorch" | "onnx_web" | "none"
let ortSession = null;

// DOM references
const engineBadge = document.getElementById("engineBadge");
const setupAlert = document.getElementById("setupAlert");
const dropZone = document.getElementById("dropZone");
const fileInput = document.getElementById("fileInput");
const uploadPrompt = document.getElementById("uploadPrompt");
const previewContainer = document.getElementById("previewContainer");
const previewImage = document.getElementById("previewImage");
const imageMeta = document.getElementById("imageMeta");
const clearBtn = document.getElementById("clearBtn");

const resultEmpty = document.getElementById("resultEmpty");
const resultLoading = document.getElementById("resultLoading");
const resultContent = document.getElementById("resultContent");
const latencyBadge = document.getElementById("latencyBadge");
const predictionTag = document.getElementById("predictionTag");
const predictionTitle = document.getElementById("predictionTitle");
const predictionConfidence = document.getElementById("predictionConfidence");
const probabilityBars = document.getElementById("probabilityBars");
const clinicalSummary = document.getElementById("clinicalSummary");

function setEngineStatus(text, state) {
  engineBadge.textContent = text;
  engineBadge.className = `engine-badge ${state}`;
}

async function initEngine() {
  // 1. Check if local offline PyTorch CPU server is running (Jan 5 Viva mode)
  try {
    const res = await fetch("/api/health", { cache: "no-store" });
    if (res.ok) {
      const data = await res.json();
      if (data.model_loaded) {
        engineMode = "local_pytorch";
        setEngineStatus("PyTorch CPU · Offline Ready", "engine-ready");
        return;
      }
      engineMode = "none";
      setEngineStatus("Model Not Trained Yet", "engine-warn");
      setupAlert.classList.remove("hidden");
      return;
    }
  } catch {
    // Not running local_server.py; fall through to Vercel ONNX Web mode
  }

  // 2. Vercel / static hosting mode: load web/model.onnx in browser
  try {
    if (typeof ort === "undefined") {
      throw new Error("ONNX Runtime Web script unavailable.");
    }
    ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
    setEngineStatus("Loading ONNX model…", "engine-loading");
    ortSession = await ort.InferenceSession.create("./model.onnx", {
      executionProviders: ["wasm"],
    });
    engineMode = "onnx_web";
    setEngineStatus("ONNX Web · Live Browser", "engine-ready");
  } catch (err) {
    console.warn("ONNX model not loaded:", err);
    engineMode = "none";
    setEngineStatus("Model Not Trained Yet", "engine-warn");
    setupAlert.classList.remove("hidden");
  }
}

function softmax(logits) {
  const maxVal = Math.max(...logits);
  const exps = logits.map((v) => Math.exp(v - maxVal));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((e) => e / sum);
}

function imageToTensor(imgElement) {
  const canvas = document.createElement("canvas");
  canvas.width = IMAGE_SIZE;
  canvas.height = IMAGE_SIZE;
  const ctx = canvas.getContext("2d");
  ctx.drawImage(imgElement, 0, 0, IMAGE_SIZE, IMAGE_SIZE);
  const { data } = ctx.getImageData(0, 0, IMAGE_SIZE, IMAGE_SIZE);

  const area = IMAGE_SIZE * IMAGE_SIZE;
  const floatData = new Float32Array(3 * area);
  for (let i = 0; i < area; i++) {
    const r = data[i * 4] / 255.0;
    const g = data[i * 4 + 1] / 255.0;
    const b = data[i * 4 + 2] / 255.0;
    floatData[i] = (r - IMAGENET_MEAN[0]) / IMAGENET_STD[0];
    floatData[area + i] = (g - IMAGENET_MEAN[1]) / IMAGENET_STD[1];
    floatData[2 * area + i] = (b - IMAGENET_MEAN[2]) / IMAGENET_STD[2];
  }
  return new ort.Tensor("float32", floatData, [1, 3, IMAGE_SIZE, IMAGE_SIZE]);
}

async function runInference(blob, imgElement) {
  if (engineMode === "none") {
    setupAlert.classList.remove("hidden");
    return;
  }

  resultEmpty.classList.add("hidden");
  resultContent.classList.add("hidden");
  resultLoading.classList.remove("hidden");

  try {
    let result;
    if (engineMode === "local_pytorch") {
      const resp = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/octet-stream" },
        body: blob,
      });
      if (!resp.ok) {
        const err = await resp.json().catch(() => ({}));
        throw new Error(err.error || "Local PyTorch inference failed");
      }
      result = await resp.json();
    } else {
      const t0 = performance.now();
      const inputTensor = imageToTensor(imgElement);
      const inputName = ortSession.inputNames[0];
      const outputMap = await ortSession.run({ [inputName]: inputTensor });
      const logits = Array.from(outputMap[ortSession.outputNames[0]].data);
      const probs = softmax(logits);
      const elapsed = Math.round(performance.now() - t0);

      const scores = CLASS_NAMES.map((cls, idx) => ({
        class: cls,
        probability: probs[idx],
      })).sort((a, b) => b.probability - a.probability);

      result = {
        prediction: scores[0].class,
        confidence: scores[0].probability,
        scores,
        inference_ms: elapsed,
        engine: "ONNX Web",
      };
    }

    renderPrediction(result);
  } catch (err) {
    console.error(err);
    resultLoading.classList.add("hidden");
    resultEmpty.classList.remove("hidden");
    alert(`Inference error: ${err.message}`);
  }
}

function renderPrediction(result) {
  const meta = CLASS_META[result.prediction] || {
    title: result.prediction,
    badge: "Result",
    severity: "medium",
    summary: "",
  };

  predictionTag.textContent = meta.badge;
  predictionTag.className = `status-pill ${meta.severity}`;
  predictionTitle.textContent = meta.title;
  predictionConfidence.textContent = `${(result.confidence * 100).toFixed(1)}%`;
  clinicalSummary.textContent = meta.summary;

  latencyBadge.textContent = `${result.inference_ms} ms · ${result.engine}`;
  latencyBadge.classList.remove("hidden");

  probabilityBars.innerHTML = "";
  result.scores.forEach((item, idx) => {
    const pct = (item.probability * 100).toFixed(1);
    const label = (CLASS_META[item.class] && CLASS_META[item.class].title) || item.class;
    const isTop = idx === 0;
    const fillClass = isTop
      ? item.class === "notumor"
        ? "prob-fill top-clear"
        : "prob-fill top"
      : "prob-fill";

    const row = document.createElement("div");
    row.className = "prob-row";
    row.innerHTML = `
      <div class="prob-header">
        <span>${label}</span>
        <span>${pct}%</span>
      </div>
      <div class="prob-track">
        <div class="${fillClass}" style="width: ${Math.max(1.5, item.probability * 100)}%"></div>
      </div>
    `;
    probabilityBars.appendChild(row);
  });

  resultLoading.classList.add("hidden");
  resultContent.classList.remove("hidden");
}

function handleFile(blob, labelName) {
  const url = URL.createObjectURL(blob);
  previewImage.onload = () => {
    imageMeta.textContent = `${labelName} · ${previewImage.naturalWidth}×${previewImage.naturalHeight}`;
    uploadPrompt.classList.add("hidden");
    previewContainer.classList.remove("hidden");
    clearBtn.classList.remove("hidden");
    runInference(blob, previewImage);
    URL.revokeObjectURL(url);
  };
  previewImage.src = url;
}

function resetUI() {
  fileInput.value = "";
  previewImage.src = "";
  previewContainer.classList.add("hidden");
  uploadPrompt.classList.remove("hidden");
  clearBtn.classList.add("hidden");
  resultContent.classList.add("hidden");
  resultLoading.classList.add("hidden");
  latencyBadge.classList.add("hidden");
  resultEmpty.classList.remove("hidden");
}

// Event listeners
dropZone.addEventListener("click", () => fileInput.click());
dropZone.addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") {
    e.preventDefault();
    fileInput.click();
  }
});
dropZone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropZone.classList.add("dragover");
});
dropZone.addEventListener("dragleave", () => dropZone.classList.remove("dragover"));
dropZone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropZone.classList.remove("dragover");
  const file = e.dataTransfer.files[0];
  if (file && file.type.startsWith("image/")) {
    handleFile(file, file.name);
  }
});
fileInput.addEventListener("change", (e) => {
  const file = e.target.files[0];
  if (file) handleFile(file, file.name);
});
clearBtn.addEventListener("click", resetUI);

document.querySelectorAll(".sample-btn").forEach((btn) => {
  btn.addEventListener("click", async () => {
    const sampleName = btn.dataset.sample;
    try {
      const resp = await fetch(`./samples/${sampleName}.jpg`);
      if (!resp.ok) throw new Error("Sample image not found yet. Run train.py first.");
      const blob = await resp.blob();
      handleFile(blob, `sample_${sampleName}.jpg`);
    } catch (err) {
      alert(err.message);
    }
  });
});

// Tabs
document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach((b) => {
      b.classList.remove("active");
      b.setAttribute("aria-selected", "false");
    });
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    btn.setAttribute("aria-selected", "true");
    document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
  });
});

// Load MLflow metrics summary
async function loadMetrics() {
  try {
    const resp = await fetch("./metrics.json", { cache: "no-store" });
    if (!resp.ok) return;
    const data = await resp.json();
    if (!data.trained) return;

    const finalAcc = data.final.test_accuracy * 100;
    const finalF1 = data.final.test_macro_f1 * 100;
    const baseAcc = data.baseline.test_accuracy * 100;
    const gain = finalAcc - baseAcc;

    document.getElementById("kpiFinalAcc").textContent = `${finalAcc.toFixed(2)}%`;
    document.getElementById("kpiFinalF1").textContent = `${finalF1.toFixed(2)}%`;
    document.getElementById("kpiBaseAcc").textContent = `${baseAcc.toFixed(2)}%`;
    document.getElementById("kpiGain").textContent = `${gain >= 0 ? "+" : ""}${gain.toFixed(2)}%`;

    const paramsEl = document.getElementById("paramsTable");
    paramsEl.innerHTML = "";
    Object.entries(data.final.best_params || {}).forEach(([k, v]) => {
      const div = document.createElement("div");
      div.className = "kv-item";
      div.innerHTML = `<div class="kv-key">${k.replace(/_/g, " ")}</div><div class="kv-val">${v}</div>`;
      paramsEl.appendChild(div);
    });

    const tbody = document.getElementById("perClassBody");
    tbody.innerHTML = "";
    (data.per_class || []).forEach((row) => {
      const label = (CLASS_META[row.class] && CLASS_META[row.class].title) || row.class;
      const tr = document.createElement("tr");
      tr.innerHTML = `
        <td><strong>${label}</strong></td>
        <td>${(row.precision * 100).toFixed(2)}%</td>
        <td>${(row.recall * 100).toFixed(2)}%</td>
        <td>${(row.f1 * 100).toFixed(2)}%</td>
        <td>${row.support}</td>
      `;
      tbody.appendChild(tr);
    });
  } catch {
    // metrics.json not populated yet
  }
}

// Graceful fallback if evaluation plots aren't generated yet
["cmPlot", "curvesPlot"].forEach((id) => {
  const img = document.getElementById(id);
  img.addEventListener("error", () => {
    img.classList.add("hidden");
    img.nextElementSibling.classList.remove("hidden");
  });
});

initEngine();
loadMetrics();
