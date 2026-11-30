/**
 * PulseAI - Frontend Controller & Interactivity
 * Handles Theme Toggling, Web Speech API Voice Input, Quick-tag Symptom Chips,
 * Real-time AJAX Analysis, and Interactive Chart.js Visualizations.
 */

document.addEventListener("DOMContentLoaded", () => {
  initTheme();
  initVoiceInput();
  initSymptomChips();
  initLiveAnalyzer();
  initDashboardCharts();
  initTableSearch();
});

/* ==========================================================================
   1. Theme Management (Light / Dark Mode)
   ========================================================================== */
function initTheme() {
  const toggleBtn = document.getElementById("themeToggleBtn");
  const storedTheme = localStorage.getItem("pulseai_theme") || "light";
  document.documentElement.setAttribute("data-theme", storedTheme);
  updateThemeIcon(storedTheme);

  if (toggleBtn) {
    toggleBtn.addEventListener("click", () => {
      const current = document.documentElement.getAttribute("data-theme") || "light";
      const next = current === "light" ? "dark" : "light";
      document.documentElement.setAttribute("data-theme", next);
      localStorage.setItem("pulseai_theme", next);
      updateThemeIcon(next);

      // Re-render charts with updated theme colors if on dashboard
      if (typeof window.renderChartsWithTheme === "function") {
        window.renderChartsWithTheme(next);
      }
    });
  }
}

function updateThemeIcon(theme) {
  const icon = document.getElementById("themeIcon");
  if (icon) {
    icon.textContent = theme === "dark" ? "☀️" : "🌙";
  }
}

/* ==========================================================================
   2. Voice Recognition (Web Speech API) - Robust Implementation
   ========================================================================== */
function createVoiceRecognition(voiceBtn, textarea, statusDiv) {
  const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;

  // Check HTTPS requirement (Chrome blocks mic on plain HTTP except localhost)
  if (location.protocol !== "https:" && location.hostname !== "localhost" && location.hostname !== "127.0.0.1") {
    voiceBtn.disabled = true;
    voiceBtn.title = "Microphone requires HTTPS. Run app on localhost or a secure server.";
    voiceBtn.style.opacity = "0.4";
    if (statusDiv) statusDiv.textContent = "⚠️ Voice requires HTTPS or localhost.";
    return null;
  }

  if (!SpeechRecognition) {
    voiceBtn.title = "Voice recognition not supported. Use Chrome or Edge.";
    voiceBtn.style.opacity = "0.4";
    if (statusDiv) statusDiv.textContent = "⚠️ Browser does not support voice input. Try Chrome/Edge.";
    return null;
  }

  const recognition = new SpeechRecognition();
  recognition.continuous = false;
  recognition.interimResults = true;        // Show live interim text
  recognition.maxAlternatives = 1;
  recognition.lang = "en-US";

  let isListening = false;
  let hadResult = false;

  function showStatus(msg, isError = false) {
    if (!statusDiv) return;
    statusDiv.style.display = "block";
    statusDiv.style.color = isError ? "#ef4444" : "var(--primary)";
    statusDiv.textContent = msg;
  }

  function resetBtn() {
    isListening = false;
    voiceBtn.classList.remove("listening");
    voiceBtn.innerHTML = `<span>🎙️</span> Speak Symptoms`;
  }

  voiceBtn.addEventListener("click", () => {
    if (isListening) {
      recognition.abort();
      resetBtn();
      showStatus("Stopped listening.");
      return;
    }
    hadResult = false;
    try {
      recognition.abort(); // Ensure clean state before starting
      setTimeout(() => {
        try {
          recognition.start();
        } catch (err) {
          showStatus("Could not start microphone: " + err.message, true);
          resetBtn();
        }
      }, 100);
    } catch (e) {
      // Ignore abort errors on first call
    }
  });

  recognition.onstart = () => {
    isListening = true;
    hadResult = false;
    voiceBtn.classList.add("listening");
    voiceBtn.innerHTML = `<span>🎙️</span> Listening… Click to Stop`;
    showStatus("🎙️ Listening… Speak clearly into your microphone.");
  };

  recognition.onresult = (event) => {
    let interim = "";
    let final = "";
    for (let i = event.resultIndex; i < event.results.length; i++) {
      const t = event.results[i][0].transcript;
      if (event.results[i].isFinal) { final += t; hadResult = true; }
      else interim += t;
    }
    if (interim) showStatus(`🎙️ Hearing: "${interim}"`);
    if (final) {
      if (textarea.value.trim()) {
        textarea.value += ", " + final.trim();
      } else {
        textarea.value = final.trim();
      }
      textarea.dispatchEvent(new Event("input"));
      showStatus(`✅ Added: "${final.trim()}"`);
    }
  };

  recognition.onend = () => {
    resetBtn();
    if (!hadResult && statusDiv && !statusDiv.textContent.startsWith("❌")) {
      showStatus("No speech detected. Try speaking louder or check microphone.", true);
    }
  };

  recognition.onerror = (event) => {
    resetBtn();
    const errorMessages = {
      "not-allowed":          "❌ Microphone permission denied. Click the 🔒 icon in browser address bar → Allow Microphone.",
      "network":              "❌ Network error. Check your internet connection and try again.",
      "no-speech":            "⚠️ No speech detected. Please speak clearly into your microphone.",
      "service-not-available":"❌ Speech service unavailable. Try refreshing the page.",
      "audio-capture":        "❌ No microphone found. Please connect a microphone and try again.",
      "aborted":              ""   // User intentionally stopped — no message needed
    };
    const msg = errorMessages[event.error] || `❌ Voice error: ${event.error}`;
    if (msg) showStatus(msg, true);
  };

  return recognition;
}

function initVoiceInput() {
  // --- Primary voice button on symptom checker page ---
  const voiceBtn = document.getElementById("voiceInputBtn");
  const textarea = document.getElementById("symptomsInput");

  if (voiceBtn && textarea) {
    // Create a status message div below the voice button (if not already in HTML)
    let statusDiv = document.getElementById("voiceStatusMsg");
    if (!statusDiv) {
      statusDiv = document.createElement("div");
      statusDiv.id = "voiceStatusMsg";
      statusDiv.style.cssText = "font-size: 12px; font-weight: 600; margin-top: 6px; min-height: 18px; display: none; transition: color 0.3s;";
      voiceBtn.insertAdjacentElement("afterend", statusDiv);
    }
    createVoiceRecognition(voiceBtn, textarea, statusDiv);
  }

  // --- Secondary voice button on dermatology notes field ---
  const skinVoiceBtn = document.getElementById("skinVoiceBtn");
  const skinInput = document.getElementById("skinSymptomInput");

  if (skinVoiceBtn && skinInput) {
    let skinStatusDiv = document.getElementById("skinVoiceStatus");
    if (!skinStatusDiv) {
      skinStatusDiv = document.createElement("div");
      skinStatusDiv.id = "skinVoiceStatus";
      skinStatusDiv.style.cssText = "font-size: 12px; font-weight: 600; margin-top: 6px; min-height: 18px; display: none; transition: color 0.3s;";
      skinVoiceBtn.insertAdjacentElement("afterend", skinStatusDiv);
    }
    createVoiceRecognition(skinVoiceBtn, skinInput, skinStatusDiv);
  }
}

/* ==========================================================================
   3. Quick-Tag Symptom Chips & Categories
   ========================================================================== */
function initSymptomChips() {
  const textarea = document.getElementById("symptomsInput");
  const chips = document.querySelectorAll(".symptom-chip");
  const catButtons = document.querySelectorAll(".cat-tab-btn");

  // Tab switching for categories
  catButtons.forEach(btn => {
    btn.addEventListener("click", () => {
      catButtons.forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      const targetCategory = btn.getAttribute("data-cat");

      document.querySelectorAll(".cat-cloud-group").forEach(group => {
        if (targetCategory === "all" || group.getAttribute("data-cat") === targetCategory) {
          group.style.display = "flex";
        } else {
          group.style.display = "none";
        }
      });
    });
  });

  // Clicking chip appends or removes from textarea
  chips.forEach(chip => {
    chip.addEventListener("click", () => {
      if (!textarea) return;
      const symptom = chip.getAttribute("data-symptom");
      let currentVal = textarea.value.trim();

      if (chip.classList.contains("selected")) {
        // Remove symptom
        chip.classList.remove("selected");
        const parts = currentVal.split(/,\s*/).filter(p => p.toLowerCase() !== symptom.toLowerCase());
        textarea.value = parts.join(", ");
      } else {
        // Add symptom
        chip.classList.add("selected");
        if (currentVal) {
          textarea.value = currentVal + ", " + symptom;
        } else {
          textarea.value = symptom;
        }
      }
      textarea.dispatchEvent(new Event("input"));
    });
  });

  // Quick preset sample buttons
  document.querySelectorAll(".quick-sample-btn").forEach(btn => {
    btn.addEventListener("click", (e) => {
      e.preventDefault();
      if (!textarea) return;
      textarea.value = btn.getAttribute("data-text");
      textarea.dispatchEvent(new Event("input"));
    });
  });
}

/* ==========================================================================
   4. Live Instant AJAX Symptom Analysis
   ========================================================================== */
function initLiveAnalyzer() {
  const form = document.getElementById("symptomForm");
  const liveCard = document.getElementById("liveResultCard");
  const textarea = document.getElementById("symptomsInput");
  if (!form || !liveCard || !textarea) return;

  let debounceTimer = null;

  textarea.addEventListener("input", () => {
    clearTimeout(debounceTimer);
    const text = textarea.value.trim();
    if (text.length < 5) {
      liveCard.style.display = "none";
      return;
    }

    debounceTimer = setTimeout(() => {
      fetchLivePrediction();
    }, 600);
  });

  async function fetchLivePrediction() {
    const text = textarea.value.trim();
    if (!text) return;

    const severity = document.querySelector('input[name="severity"]:checked')?.value || "moderate";
    const duration = document.querySelector('input[name="duration"]')?.value || "2";

    try {
      const resp = await fetch("/api/analyze", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ symptoms: text, severity, duration })
      });
      const data = await resp.json();
      if (resp.ok && data.prediction) {
        renderLiveResult(data);
      }
    } catch (err) {
      console.warn("Live analysis check skipped:", err);
    }
  }

  function renderLiveResult(data) {
    liveCard.style.display = "block";
    
    // Urgency styling
    const badge = document.getElementById("liveUrgencyBadge");
    if (badge) {
      badge.className = `badge-priority ${data.urgency}`;
      badge.textContent = `${data.urgency} Priority`;
    }

    // Prediction & confidence
    const predElem = document.getElementById("livePredictionText");
    if (predElem) predElem.textContent = data.prediction;

    const confElem = document.getElementById("liveConfidenceText");
    if (confElem) confElem.textContent = `${data.confidence.toFixed(1)}%`;

    const barElem = document.getElementById("liveConfidenceBar");
    if (barElem) barElem.style.width = `${data.confidence}%`;

    const specialistElem = document.getElementById("liveSpecialistText");
    if (specialistElem) specialistElem.textContent = data.specialist;

    const descElem = document.getElementById("liveDescText");
    if (descElem) descElem.textContent = data.description;
  }
}

/* ==========================================================================
   5. Interactive Clinical Dashboard Charts (Chart.js)
   ========================================================================== */
let conditionChartInstance = null;
let urgencyChartInstance = null;
let symptomChartInstance = null;

async function initDashboardCharts() {
  const condCanvas = document.getElementById("conditionChart");
  const urgCanvas = document.getElementById("urgencyChart");
  const symCanvas = document.getElementById("symptomChart");
  if (!condCanvas) return;

  try {
    const res = await fetch("/api/analytics");
    const stats = await res.json();
    renderCharts(stats);

    window.renderChartsWithTheme = (theme) => {
      renderCharts(stats, theme);
    };
  } catch (err) {
    console.error("Failed to load dashboard chart data:", err);
  }
}

function renderCharts(stats, theme = null) {
  if (typeof Chart === "undefined") return;

  const isDark = (theme || document.documentElement.getAttribute("data-theme")) === "dark";
  const textColor = isDark ? "#94a3b8" : "#475569";
  const gridColor = isDark ? "rgba(255, 255, 255, 0.06)" : "rgba(0, 0, 0, 0.05)";

  // 1. Condition Breakdown Doughnut Chart
  const condCanvas = document.getElementById("conditionChart");
  if (condCanvas && stats.conditions) {
    if (conditionChartInstance) conditionChartInstance.destroy();

    const labels = Object.keys(stats.conditions);
    const dataVals = Object.values(stats.conditions);

    conditionChartInstance = new Chart(condCanvas, {
      type: "doughnut",
      data: {
        labels: labels.length ? labels : ["No data yet"],
        datasets: [{
          data: dataVals.length ? dataVals : [1],
          backgroundColor: [
            "#0284c7", "#0d9488", "#f59e0b", "#8b5cf6",
            "#ec4899", "#10b981", "#ef4444", "#3b82f6", "#6366f1"
          ],
          borderWidth: 2,
          borderColor: isDark ? "#131d33" : "#ffffff"
        }]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: {
            position: "bottom",
            labels: { color: textColor, boxWidth: 12, font: { family: "'Plus Jakarta Sans', sans-serif" } }
          }
        },
        cutout: "65%"
      }
    });
  }

  // 2. Urgency Breakdown Bar Chart
  const urgCanvas = document.getElementById("urgencyChart");
  if (urgCanvas && stats.urgencies) {
    if (urgencyChartInstance) urgencyChartInstance.destroy();

    urgencyChartInstance = new Chart(urgCanvas, {
      type: "bar",
      data: {
        labels: ["Urgent Emergency", "Moderate Clinical", "Mild Home Care"],
        datasets: [{
          label: "Consultations",
          data: [
            stats.urgencies["Urgent"] || 0,
            stats.urgencies["Moderate"] || 0,
            stats.urgencies["Mild"] || 0
          ],
          backgroundColor: ["#ef4444", "#f59e0b", "#10b981"],
          borderRadius: 8
        }]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { display: false }
        },
        scales: {
          y: {
            beginAtZero: true,
            ticks: { color: textColor, stepSize: 1 },
            grid: { color: gridColor }
          },
          x: {
            ticks: { color: textColor },
            grid: { display: false }
          }
        }
      }
    });
  }

  // 3. Top Symptoms Encountered Horizontal Bar Chart
  const symCanvas = document.getElementById("symptomChart");
  if (symCanvas && stats.symptoms_freq) {
    if (symptomChartInstance) symptomChartInstance.destroy();

    const symLabels = Object.keys(stats.symptoms_freq);
    const symCounts = Object.values(stats.symptoms_freq);

    symptomChartInstance = new Chart(symCanvas, {
      type: "bar",
      indexAxis: "y",
      data: {
        labels: symLabels.length ? symLabels : ["None logged"],
        datasets: [{
          label: "Frequency",
          data: symCounts.length ? symCounts : [0],
          backgroundColor: "#38bdf8",
          borderRadius: 6
        }]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { display: false } },
        scales: {
          x: {
            beginAtZero: true,
            ticks: { color: textColor, stepSize: 1 },
            grid: { color: gridColor }
          },
          y: {
            ticks: { color: textColor },
            grid: { display: false }
          }
        }
      }
    });
  }
}

/* ==========================================================================
   6. Table Live Search & Filter
   ========================================================================== */
function initTableSearch() {
  const searchInput = document.getElementById("tableSearchInput");
  const table = document.getElementById("historyTable");
  if (!searchInput || !table) return;

  searchInput.addEventListener("input", () => {
    const query = searchInput.value.toLowerCase();
    const rows = table.querySelectorAll("tbody tr");

    rows.forEach(row => {
      const text = row.textContent.toLowerCase();
      row.style.display = text.includes(query) ? "" : "none";
    });
  });
}
