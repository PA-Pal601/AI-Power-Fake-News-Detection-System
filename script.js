const API_BASE = ""; // same-origin (Flask serves this file too)

const articleInput = document.getElementById("articleInput");
const wordCount = document.getElementById("wordCount");
const analyzeBtn = document.getElementById("analyzeBtn");
const sampleBtn = document.getElementById("sampleBtn");
const errorMsg = document.getElementById("errorMsg");

const verdictPlaceholder = document.getElementById("verdictPlaceholder");
const verdictLoading = document.getElementById("verdictLoading");
const verdictResult = document.getElementById("verdictResult");
const stamp = document.getElementById("stamp");
const stampText = document.getElementById("stampText");
const confidenceValue = document.getElementById("confidenceValue");
const confidenceFill = document.getElementById("confidenceFill");
const chipsFake = document.getElementById("chipsFake");
const chipsReal = document.getElementById("chipsReal");
const disclaimerText = document.getElementById("disclaimerText");

const statusDot = document.getElementById("statusDot");
const statusText = document.getElementById("statusText");

const SAMPLES = [
  "Scientists confirm coffee cures common cold overnight, doctors baffled by results nobody expected",
  "Local council approves new budget for road repairs after months of public consultation, officials say work begins next quarter",
  "Secret government document reveals shocking truth they don't want you to know about your tap water",
  "Federal Reserve raises interest rates by a quarter point, citing persistent inflation pressures in latest policy statement",
];

articleInput.addEventListener("input", () => {
  const words = articleInput.value.trim().split(/\s+/).filter(Boolean);
  wordCount.textContent = `${words.length} word${words.length === 1 ? "" : "s"}`;
});

sampleBtn.addEventListener("click", () => {
  const pick = SAMPLES[Math.floor(Math.random() * SAMPLES.length)];
  articleInput.value = pick;
  articleInput.dispatchEvent(new Event("input"));
  articleInput.focus();
});

analyzeBtn.addEventListener("click", runAnalysis);
articleInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) runAnalysis();
});

async function runAnalysis() {
  const text = articleInput.value.trim();
  errorMsg.textContent = "";

  if (text.split(/\s+/).filter(Boolean).length < 4) {
    errorMsg.textContent = "Please enter at least a short sentence (4+ words) to analyze.";
    return;
  }

  showLoading();

  try {
    const res = await fetch(`${API_BASE}/api/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    });
    const data = await res.json();

    if (!res.ok) {
      errorMsg.textContent = data.error || "Something went wrong. Please try again.";
      showPlaceholder();
      return;
    }

    renderResult(data);
  } catch (err) {
    errorMsg.textContent = "Could not reach the analysis server. Is the Flask backend running?";
    showPlaceholder();
  }
}

function showLoading() {
  verdictPlaceholder.hidden = true;
  verdictResult.hidden = true;
  verdictLoading.hidden = false;
  analyzeBtn.disabled = true;
}

function showPlaceholder() {
  verdictLoading.hidden = true;
  verdictResult.hidden = true;
  verdictPlaceholder.hidden = false;
  analyzeBtn.disabled = false;
}

function renderResult(data) {
  verdictLoading.hidden = true;
  verdictPlaceholder.hidden = true;
  verdictResult.hidden = false;
  analyzeBtn.disabled = false;

  const isFake = data.label === "FAKE";

  // reset stamp animation
  stamp.classList.remove("is-fake");
  stamp.style.animation = "none";
  void stamp.offsetWidth; // reflow to restart animation
  stamp.style.animation = "";

  stampText.textContent = isFake ? "LIKELY FAKE" : "LIKELY REAL";
  stamp.classList.toggle("is-fake", isFake);

  confidenceValue.textContent = `${data.confidence}%`;
  confidenceFill.style.width = "0%";
  requestAnimationFrame(() => {
    confidenceFill.style.width = `${data.confidence}%`;
    confidenceFill.style.background = isFake ? "var(--red)" : "var(--teal)";
  });

  chipsFake.innerHTML = "";
  chipsReal.innerHTML = "";

  const fakeWords = data.signals?.words_suggesting_fake || [];
  const realWords = data.signals?.words_suggesting_real || [];

  if (fakeWords.length) {
    fakeWords.forEach((w) => chipsFake.appendChild(makeChip(w, "fake")));
  } else {
    chipsFake.appendChild(makeChip("none detected", "empty"));
  }

  if (realWords.length) {
    realWords.forEach((w) => chipsReal.appendChild(makeChip(w, "real")));
  } else {
    chipsReal.appendChild(makeChip("none detected", "empty"));
  }

  disclaimerText.textContent = data.disclaimer || "";
}

function makeChip(word, type) {
  const span = document.createElement("span");
  span.className = `chip${type === "real" ? " chip--real" : ""}${type === "empty" ? " chip--empty" : ""}`;
  span.textContent = word;
  return span;
}

// ---------------- Health check + metrics on load ----------------
async function loadHealth() {
  try {
    const res = await fetch(`${API_BASE}/api/health`);
    const data = await res.json();
    if (data.model_loaded) {
      statusDot.classList.add("ok");
      statusText.textContent = `Model online · ${data.model_name}`;
    } else {
      statusDot.classList.add("err");
      statusText.textContent = "Model not loaded";
    }
  } catch (e) {
    statusDot.classList.add("err");
    statusText.textContent = "Backend unreachable";
  }
}

async function loadMetrics() {
  try {
    const res = await fetch(`${API_BASE}/api/metrics`);
    const m = await res.json();
    const grid = document.getElementById("statsGrid");
    if (!m || Object.keys(m).length === 0) return;

    const totalArticles = (m.n_train_samples || 0) + (m.n_test_samples || 0);
    const cells = [
      { value: `${(m.test_accuracy * 100).toFixed(1)}%`, label: "Test Accuracy" },
      { value: `${(m.cv_mean_accuracy * 100).toFixed(1)}%`, label: "Cross-Val Accuracy" },
      { value: m.model_name || "—", label: "Model" },
      { value: totalArticles.toLocaleString(), label: "Training Articles" },
    ];

    grid.innerHTML = cells
      .map(
        (c) => `<div class="stat"><div class="stat__value">${c.value}</div><div class="stat__label">${c.label}</div></div>`
      )
      .join("");
  } catch (e) {
    // silently ignore — stats card just keeps its placeholders
  }
}

loadHealth();
loadMetrics();
