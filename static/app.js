/* ==========================================================================
   MNIST Studio — Frontend Controller
   Zero-dependency interactive client for the Starlette + TensorFlow backend.
   ========================================================================== */

(() => {
  "use strict";

  const HISTORY_KEY = "mnist_studio_history_v2";
  const THEME_KEY = "mnist_studio_theme_v2";

  const state = {
    inputMode: "draw",       // draw | upload | batch
    detectMode: "single",    // single | multi
    tool: "pen",             // pen | eraser
    brushSize: 20,
    drawing: false,
    hasStroke: false,
    lastPoint: null,
    undoStack: [],
    redoStack: [],
    uploadedFile: null,
    uploadedDataUrl: null,
    lastSourceType: "canvas",
    lastDataUrl: null,
    lastResult: null,
    lastGrid28: null,
    batchResults: [],
    autoPredictTimer: null,
    predictInFlight: false,
    modelsMeta: [],
    metricsData: null,
    errorSamples: [],
    historyMetric: "accuracy",
    cmModelId: "ensemble",
    archModelId: "advanced_cnn",
    activeMultiIndex: 0,
    feedbackSubmitted: false,
    sessionHistory: [],
  };

  // ---------------- DOM Helpers ----------------
  const $ = (sel) => document.querySelector(sel);
  const $$ = (sel) => Array.from(document.querySelectorAll(sel));

  function showToast(msg, duration = 2400) {
    const el = $("#toast");
    el.textContent = msg;
    el.classList.remove("hidden");
    clearTimeout(showToast._timer);
    showToast._timer = setTimeout(() => el.classList.add("hidden"), duration);
  }

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function formatParams(n) {
    if (n == null) return "—";
    if (n >= 1e6) return (n / 1e6).toFixed(2) + "M";
    if (n >= 1e3) return (n / 1e3).toFixed(1) + "K";
    return String(n);
  }

  function downloadCsv(filename, rows) {
    const csv = rows
      .map((r) => r.map((v) => `"${String(v ?? "").replace(/"/g, '""')}"`).join(","))
      .join("\n");
    const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  }

  // ---------------- Theme ----------------
  function initTheme() {
    const saved = localStorage.getItem(THEME_KEY) || "dark";
    document.documentElement.setAttribute("data-theme", saved);
    $("#themeToggle").addEventListener("click", () => {
      const cur = document.documentElement.getAttribute("data-theme");
      const next = cur === "dark" ? "light" : "dark";
      document.documentElement.setAttribute("data-theme", next);
      localStorage.setItem(THEME_KEY, next);
      if (state.metricsData) {
        renderTrainingHistoryChart();
        renderComparisonChart();
      }
    });
  }

  // ---------------- Navigation ----------------
  function switchTab(tab) {
    $$(".nav-tab").forEach((b) => b.classList.toggle("active", b.dataset.tab === tab));
    $$(".view").forEach((v) => v.classList.toggle("active", v.id === `view-${tab}`));
    if (tab === "analytics" && state.metricsData) {
      renderAnalytics();
    } else if (tab === "history") {
      renderSessionHistory();
      loadServerFeedback();
    } else if (tab === "architecture") {
      renderArchitectureExplorer();
    }
    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  function initNavigation() {
    $$(".nav-tab").forEach((btn) => {
      btn.addEventListener("click", () => switchTab(btn.dataset.tab));
    });
    const brand = $("[data-nav='studio']");
    if (brand) brand.addEventListener("click", (e) => { e.preventDefault(); switchTab("studio"); });

    $("#shortcutsBtn").addEventListener("click", () => $("#shortcutsModal").classList.remove("hidden"));
    $("#closeShortcutsBtn").addEventListener("click", () => $("#shortcutsModal").classList.add("hidden"));
    $("#shortcutsModal").addEventListener("click", (e) => {
      if (e.target === $("#shortcutsModal")) $("#shortcutsModal").classList.add("hidden");
    });
  }

  // ---------------- Canvas Drawing ----------------
  const canvas = $("#drawCanvas");
  const ctx = canvas.getContext("2d", { willReadFrequently: true });

  function resetCanvasBitmap(clearStacks = true) {
    ctx.save();
    ctx.globalCompositeOperation = "source-over";
    ctx.fillStyle = "#000000";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.restore();
    state.hasStroke = false;
    $("#canvasHint").classList.remove("hidden-hint");
    if (clearStacks) {
      state.undoStack = [];
      state.redoStack = [];
      updateUndoRedoButtons();
    }
  }

  function pushUndoSnapshot() {
    try {
      const snap = ctx.getImageData(0, 0, canvas.width, canvas.height);
      state.undoStack.push(snap);
      if (state.undoStack.length > 30) state.undoStack.shift();
      state.redoStack = [];
      updateUndoRedoButtons();
    } catch (_) {}
  }

  function updateUndoRedoButtons() {
    $("#undoBtn").disabled = state.undoStack.length === 0;
    $("#redoBtn").disabled = state.redoStack.length === 0;
  }

  function canvasHasInk() {
    const data = ctx.getImageData(0, 0, canvas.width, canvas.height).data;
    for (let i = 0; i < data.length; i += 16) {
      if (data[i] > 20 || data[i + 1] > 20 || data[i + 2] > 20) return true;
    }
    return false;
  }

  function getCanvasCoords(e) {
    const rect = canvas.getBoundingClientRect();
    return {
      x: ((e.clientX - rect.left) / rect.width) * canvas.width,
      y: ((e.clientY - rect.top) / rect.height) * canvas.height,
    };
  }

  function drawStrokeSegment(from, to) {
    ctx.save();
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.lineWidth = state.detectMode === "multi" ? Math.max(10, state.brushSize * 0.85) : state.brushSize;
    ctx.strokeStyle = state.tool === "eraser" ? "#000000" : "#ffffff";
    ctx.beginPath();
    ctx.moveTo(from.x, from.y);
    ctx.lineTo(to.x, to.y);
    ctx.stroke();
    ctx.restore();
  }

  function scheduleAutoPredict() {
    if (!$("#autoPredictToggle").checked || state.inputMode !== "draw") return;
    clearTimeout(state.autoPredictTimer);
    state.autoPredictTimer = setTimeout(() => {
      if (canvasHasInk()) {
        runPrediction();
      }
    }, 480);
  }

  function initCanvas() {
    resetCanvasBitmap(true);

    canvas.addEventListener("pointerdown", (e) => {
      if (e.button !== 0 && e.pointerType === "mouse") return;
      e.preventDefault();
      canvas.setPointerCapture(e.pointerId);
      pushUndoSnapshot();
      state.drawing = true;
      const pt = getCanvasCoords(e);
      state.lastPoint = pt;
      drawStrokeSegment(pt, { x: pt.x + 0.1, y: pt.y + 0.1 });
      state.hasStroke = true;
      $("#canvasHint").classList.add("hidden-hint");
    });

    canvas.addEventListener("pointermove", (e) => {
      if (!state.drawing) return;
      e.preventDefault();
      const pt = getCanvasCoords(e);
      drawStrokeSegment(state.lastPoint, pt);
      state.lastPoint = pt;
    });

    const endStroke = () => {
      if (!state.drawing) return;
      state.drawing = false;
      state.lastPoint = null;
      if (!canvasHasInk()) {
        state.hasStroke = false;
        $("#canvasHint").classList.remove("hidden-hint");
      } else {
        scheduleAutoPredict();
      }
    };
    canvas.addEventListener("pointerup", endStroke);
    canvas.addEventListener("pointercancel", endStroke);

    $("#penToolBtn").addEventListener("click", () => {
      state.tool = "pen";
      $("#penToolBtn").classList.add("active");
      $("#eraserToolBtn").classList.remove("active");
    });
    $("#eraserToolBtn").addEventListener("click", () => {
      state.tool = "eraser";
      $("#eraserToolBtn").classList.add("active");
      $("#penToolBtn").classList.remove("active");
    });

    $("#undoBtn").addEventListener("click", undoCanvas);
    $("#redoBtn").addEventListener("click", redoCanvas);
    $("#clearCanvasBtn").addEventListener("click", () => {
      clearTimeout(state.autoPredictTimer);
      resetCanvasBitmap(true);
      state.lastDataUrl = null;
      showResultState("empty");
      $("#pipelineCard").classList.add("hidden");
    });

    $("#brushSize").addEventListener("input", (e) => {
      state.brushSize = Number(e.target.value);
      $("#brushSizeVal").textContent = `${state.brushSize}px`;
    });
  }

  function undoCanvas() {
    if (!state.undoStack.length) return;
    state.redoStack.push(ctx.getImageData(0, 0, canvas.width, canvas.height));
    const snap = state.undoStack.pop();
    ctx.putImageData(snap, 0, 0);
    updateUndoRedoButtons();
    state.hasStroke = canvasHasInk();
    $("#canvasHint").classList.toggle("hidden-hint", state.hasStroke);
    if (state.hasStroke) scheduleAutoPredict();
  }

  function redoCanvas() {
    if (!state.redoStack.length) return;
    state.undoStack.push(ctx.getImageData(0, 0, canvas.width, canvas.height));
    const snap = state.redoStack.pop();
    ctx.putImageData(snap, 0, 0);
    updateUndoRedoButtons();
    state.hasStroke = canvasHasInk();
    $("#canvasHint").classList.toggle("hidden-hint", state.hasStroke);
    if (state.hasStroke) scheduleAutoPredict();
  }

  function loadImageUrlOntoCanvas(url, sourceLabel = "sample") {
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => {
      setInputMode("draw");
      setDetectMode("single");
      resetCanvasBitmap(true);
      const pad = 28;
      const scale = Math.min((canvas.width - pad * 2) / img.width, (canvas.height - pad * 2) / img.height);
      const dw = img.width * scale;
      const dh = img.height * scale;
      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(img, (canvas.width - dw) / 2, (canvas.height - dh) / 2, dw, dh);
      ctx.imageSmoothingEnabled = true;
      state.hasStroke = true;
      state.lastSourceType = sourceLabel;
      $("#canvasHint").classList.add("hidden-hint");
      runPrediction();
    };
    img.src = url;
  }

  // ---------------- Input & Detect Mode ----------------
  function setInputMode(mode) {
    state.inputMode = mode;
    $$("#inputModeTabs .seg-btn").forEach((b) => b.classList.toggle("active", b.dataset.inputMode === mode));
    $$(".input-pane").forEach((p) => p.classList.toggle("active", p.id === `pane-${mode}`));
    $("#predictBtn").classList.toggle("hidden", mode === "batch");
    $("#autoPredictToggle").closest(".toggle-chip").classList.toggle("hidden", mode !== "draw");
    updatePredictBtnLabel();
  }

  function setDetectMode(mode) {
    if (state.detectMode === mode) return;
    state.detectMode = mode;
    $$("#detectModeToggle .seg-btn").forEach((b) => b.classList.toggle("active", b.dataset.detectMode === mode));

    const stage = $("#canvasStage");
    const guides = $("#canvasGuides");
    stage.classList.toggle("multi", mode === "multi");
    guides.className = `canvas-guides ${mode}`;

    if (mode === "multi") {
      canvas.width = 690;
      canvas.height = 300;
      $("#canvasHint").textContent = "Draw multiple digits (e.g. 2026)";
      $("#brushSize").value = "16";
      state.brushSize = 16;
      $("#brushSizeVal").textContent = "16px";
    } else {
      canvas.width = 320;
      canvas.height = 320;
      $("#canvasHint").textContent = "Draw a digit (0–9)";
      $("#brushSize").value = "20";
      state.brushSize = 20;
      $("#brushSizeVal").textContent = "20px";
    }
    resetCanvasBitmap(true);
    updatePredictBtnLabel();
  }

  function updatePredictBtnLabel() {
    $("#predictBtnText").textContent =
      state.detectMode === "multi" ? "Recognize Sequence" : "Recognize Digit";
  }

  function initModeControls() {
    $$("#inputModeTabs .seg-btn").forEach((b) =>
      b.addEventListener("click", () => setInputMode(b.dataset.inputMode))
    );
    $$("#detectModeToggle .seg-btn").forEach((b) =>
      b.addEventListener("click", () => setDetectMode(b.dataset.detectMode))
    );

    $("#modelSelect").addEventListener("change", () => {
      if (state.lastDataUrl && state.inputMode !== "batch") {
        runPrediction(state.lastDataUrl);
      } else if (state.uploadedFile && state.inputMode === "upload") {
        runPrediction();
      } else if (state.inputMode === "draw" && canvasHasInk()) {
        runPrediction();
      }
    });

    $("#gradcamToggle").addEventListener("change", () => {
      if (state.lastDataUrl && state.inputMode !== "batch") {
        runPrediction(state.lastDataUrl);
      }
    });

    $("#enhancePhotoToggle").addEventListener("change", () => {
      if (state.lastDataUrl && state.inputMode !== "batch") {
        runPrediction(state.lastDataUrl);
      }
    });

    $("#predictBtn").addEventListener("click", () => runPrediction());
  }

  // ---------------- Upload & Batch ----------------
  function initUploaders() {
    const dropzone = $("#uploadDropzone");
    const fileInput = $("#fileInput");

    dropzone.addEventListener("click", (e) => {
      if (e.target.closest("#clearUploadBtn")) return;
      fileInput.click();
    });
    dropzone.addEventListener("dragover", (e) => { e.preventDefault(); dropzone.classList.add("dragover"); });
    dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
    dropzone.addEventListener("drop", (e) => {
      e.preventDefault();
      dropzone.classList.remove("dragover");
      const file = e.dataTransfer.files?.[0];
      if (file) handleSingleFile(file);
    });
    fileInput.addEventListener("change", () => {
      const file = fileInput.files?.[0];
      if (file) handleSingleFile(file);
    });
    $("#clearUploadBtn").addEventListener("click", (e) => {
      e.stopPropagation();
      state.uploadedFile = null;
      state.uploadedDataUrl = null;
      fileInput.value = "";
      $("#dropzonePreview").classList.add("hidden");
      $("#dropzoneEmpty").classList.remove("hidden");
      showResultState("empty");
      $("#pipelineCard").classList.add("hidden");
    });

    // Batch uploader
    const batchDrop = $("#batchDropzone");
    const batchInput = $("#batchFileInput");
    batchDrop.addEventListener("click", () => batchInput.click());
    batchDrop.addEventListener("dragover", (e) => { e.preventDefault(); batchDrop.classList.add("dragover"); });
    batchDrop.addEventListener("dragleave", () => batchDrop.classList.remove("dragover"));
    batchDrop.addEventListener("drop", (e) => {
      e.preventDefault();
      batchDrop.classList.remove("dragover");
      if (e.dataTransfer.files?.length) handleBatchFiles(e.dataTransfer.files);
    });
    batchInput.addEventListener("change", () => {
      if (batchInput.files?.length) handleBatchFiles(batchInput.files);
    });

    $("#exportBatchCsvBtn").addEventListener("click", () => {
      if (!state.batchResults.length) return;
      const rows = [["filename", "predicted_digit", "confidence_pct", "entropy_bits", "runner_up", "status"]];
      state.batchResults.forEach((r) => {
        rows.push([
          r.filename,
          r.ok ? r.predicted_digit : "",
          r.ok ? r.confidence : "",
          r.ok ? r.entropy_bits : "",
          r.ok && r.top2?.[1] ? `${r.top2[1].digit} (${r.top2[1].probability}%)` : "",
          r.ok ? (r.is_low_confidence ? "Low Confidence" : "OK") : r.error,
        ]);
      });
      downloadCsv("mnist_batch_predictions.csv", rows);
      showToast("Batch CSV exported!");
    });
  }

  function handleSingleFile(file) {
    if (!file.type.startsWith("image/")) {
      showToast("Please upload a valid image file.");
      return;
    }
    state.uploadedFile = file;
    state.lastSourceType = "upload";
    const reader = new FileReader();
    reader.onload = () => {
      state.uploadedDataUrl = reader.result;
      $("#uploadedPreviewImg").src = reader.result;
      $("#dropzoneEmpty").classList.add("hidden");
      $("#dropzonePreview").classList.remove("hidden");
      runPrediction();
    };
    reader.readAsDataURL(file);
  }

  async function handleBatchFiles(fileList) {
    const files = Array.from(fileList).slice(0, 40);
    const statusEl = $("#batchStatus");
    statusEl.classList.remove("hidden");
    statusEl.textContent = `Processing ${files.length} images…`;
    showResultState("loading");
    $("#pipelineCard").classList.add("hidden");

    const fd = new FormData();
    files.forEach((f) => fd.append("files", f));
    fd.append("model_id", $("#modelSelect").value || "ensemble");
    fd.append("enhance_photo", String($("#enhancePhotoToggle").checked));

    try {
      const res = await fetch("/api/predict-batch", { method: "POST", body: fd });
      const data = await res.json();
      if (!data.ok) {
        showResultState("error", data.error || "Batch prediction failed.");
        return;
      }
      state.batchResults = data.results || [];
      statusEl.textContent = `Completed ${data.succeeded}/${data.total_files} images in ${data.latency_ms} ms`;
      renderBatchResult(data);
    } catch (err) {
      showResultState("error", `Network error: ${err.message}`);
    }
  }

  // ---------------- Prediction Flow ----------------
  function showResultState(which, errorMsg = "") {
    $("#resultsEmpty").classList.toggle("hidden", which !== "empty");
    $("#resultsLoading").classList.toggle("hidden", which !== "loading");
    $("#resultsError").classList.toggle("hidden", which !== "error");
    $("#singleResultView").classList.toggle("hidden", which !== "single");
    $("#multiResultView").classList.toggle("hidden", which !== "multi");
    $("#batchResultView").classList.toggle("hidden", which !== "batch");
    if (which === "error") $("#resultsErrorText").textContent = errorMsg;
  }

  async function runPrediction(overrideDataUrl = null) {
    if (state.predictInFlight) return;

    let dataUrl = overrideDataUrl;
    if (!dataUrl) {
      if (state.inputMode === "draw") {
        if (!canvasHasInk()) {
          showToast("Draw a digit first!");
          return;
        }
        dataUrl = canvas.toDataURL("image/png");
        if (state.lastSourceType !== "sample" && state.lastSourceType !== "error-gallery") {
          state.lastSourceType = "canvas";
        }
      } else if (state.inputMode === "upload") {
        if (!state.uploadedDataUrl) {
          showToast("Upload an image first!");
          return;
        }
        dataUrl = state.uploadedDataUrl;
      } else {
        return;
      }
    }

    state.lastDataUrl = dataUrl;
    state.predictInFlight = true;
    state.feedbackSubmitted = false;
    showResultState("loading");

    const modelId = $("#modelSelect").value || "ensemble";
    const includeGradcam = $("#gradcamToggle").checked;
    const enhancePhoto = $("#enhancePhotoToggle").checked;

    try {
      const res = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          image: dataUrl,
          model_id: modelId,
          mode: state.detectMode,
          enhance_photo: enhancePhoto,
          gradcam: includeGradcam,
        }),
      });
      const data = await res.json();
      if (!data.ok) {
        showResultState("error", data.error || "Could not detect any digit.");
        $("#pipelineCard").classList.add("hidden");
        return;
      }

      state.lastResult = data;
      if (data.mode === "multi") {
        renderMultiResult(data);
        recordHistory({
          preview: data.digits?.[0]?.final_28 || "",
          predicted: data.predicted_number,
          mode: "multi",
          model: data.model_name,
          confidence: data.average_confidence,
          latency: data.latency_ms,
        });
      } else {
        renderSingleResult(data);
        recordHistory({
          preview: data.stages?.final_28 || "",
          predicted: String(data.predicted_digit),
          mode: "single",
          model: data.model_name,
          confidence: data.confidence,
          latency: data.latency_ms,
        });
      }
    } catch (err) {
      showResultState("error", `Server error: ${err.message}`);
    } finally {
      state.predictInFlight = false;
    }
  }

  function renderSingleResult(data) {
    showResultState("single");
    $("#predictedDigitBig").textContent = data.predicted_digit;

    const confBadge = $("#confidenceBadge");
    confBadge.textContent = `${data.confidence.toFixed(2)}%`;
    confBadge.className = "conf-badge " + (data.confidence >= 90 ? "" : data.confidence >= 70 ? "medium" : "low");

    $("#latencyChip").textContent = `${data.latency_ms} ms`;
    $("#confidenceMeterFill").style.width = `${Math.min(100, data.confidence)}%`;
    $("#entropyText").textContent = `Entropy: ${data.entropy_bits.toFixed(3)} bits`;
    $("#uncertaintyText").textContent = `Uncertainty: ${data.uncertainty_pct.toFixed(1)}%`;
    $("#activeModelLabel").textContent = data.model_name;

    const agreeChip = $("#agreementChip");
    if (data.agreement) {
      agreeChip.classList.remove("hidden", "warn");
      agreeChip.textContent = data.agreement.unanimous
        ? `${data.agreement.agreed}/${data.agreement.total} agree`
        : `${data.agreement.agreed}/${data.agreement.total} split`;
      if (!data.agreement.unanimous) agreeChip.classList.add("warn");
    } else {
      agreeChip.classList.add("hidden");
    }

    $("#lowConfBanner").classList.toggle("hidden", !data.is_low_confidence);

    // Top-3 pills
    $("#top3Row").innerHTML = (data.top3 || [])
      .map((t, i) => `<span class="top3-pill">#${i + 1} <strong>${t.digit}</strong> ${t.probability.toFixed(1)}%</span>`)
      .join("");

    // Probability distribution bars
    $("#probBars").innerHTML = (data.probabilities || [])
      .map((p, digit) => {
        const isTop = digit === data.predicted_digit;
        return `
          <div class="prob-row ${isTop ? "top" : ""}">
            <span class="prob-digit">${digit}</span>
            <div class="prob-track"><div class="prob-fill" style="width:${Math.max(p, 0.2)}%"></div></div>
            <span class="prob-pct">${p.toFixed(2)}%</span>
          </div>`;
      })
      .join("");

    // Ensemble votes
    const votesSec = $("#votesSection");
    if (data.model_votes && data.model_votes.length > 1) {
      votesSec.classList.remove("hidden");
      $("#votesGrid").innerHTML = data.model_votes
        .map((v) => {
          const agrees = v.predicted_digit === data.predicted_digit;
          return `
            <div class="vote-card ${agrees ? "agree" : "disagree"}">
              <span class="vote-name">${escapeHtml(v.display_name)} <span class="muted">(${Math.round(v.weight * 100)}%)</span></span>
              <div class="vote-bottom">
                <span class="vote-digit">${v.predicted_digit}</span>
                <span class="vote-conf">${v.confidence.toFixed(1)}%</span>
              </div>
            </div>`;
        })
        .join("");
    } else {
      votesSec.classList.add("hidden");
    }

    // Reset feedback controls
    $("#feedbackBar").classList.remove("hidden");
    $("#feedbackPicker").classList.add("hidden");
    $("#feedbackDone").classList.add("hidden");

    // Pipeline & Grad-CAM
    renderPipelineSingle(data);
  }

  function renderMultiResult(data) {
    showResultState("multi");
    $("#multiNumberText").textContent = data.predicted_number;
    $("#multiCount").textContent = data.digit_count;
    $("#multiAvgConf").textContent = `${data.average_confidence.toFixed(1)}%`;
    $("#multiMinConf").textContent = `${data.min_confidence.toFixed(1)}%`;
    $("#multiLatency").textContent = `${data.latency_ms} ms`;

    // Overlay image + bounding boxes
    $("#multiOverlayImg").src = data.cleaned_preview || data.grayscale_preview;
    const boxesLayer = $("#multiBoxesLayer");
    boxesLayer.innerHTML = data.digits
      .map((d, i) => {
        const b = d.bbox;
        return `
          <div class="bbox-rect ${d.is_low_confidence ? "low" : ""} ${i === 0 ? "active" : ""}"
               data-seg-idx="${i}"
               style="left:${b.x_pct}%;top:${b.y_pct}%;width:${b.w_pct}%;height:${b.h_pct}%;">
            <span class="bbox-tag">${d.predicted_digit} · ${d.confidence.toFixed(0)}%</span>
          </div>`;
      })
      .join("");

    // Segmented digit cards
    $("#multiCardsGrid").innerHTML = data.digits
      .map(
        (d, i) => `
          <div class="digit-seg-card ${i === 0 ? "active" : ""}" data-seg-idx="${i}">
            <img src="${d.final_28}" alt="Digit ${d.predicted_digit}" />
            <div class="digit-seg-meta">
              <span class="digit-seg-val">${d.predicted_digit}</span>
              <span class="digit-seg-conf">${d.confidence.toFixed(1)}%</span>
            </div>
          </div>`
      )
      .join("");

    const selectSeg = (idx) => {
      state.activeMultiIndex = idx;
      $$("[data-seg-idx]").forEach((el) =>
        el.classList.toggle("active", Number(el.dataset.segIdx) === idx)
      );
      const item = data.digits[idx];
      if (item) {
        renderPipelineMultiDigit(data, item);
      }
    };

    $$("[data-seg-idx]").forEach((el) => {
      el.addEventListener("click", () => selectSeg(Number(el.dataset.segIdx)));
    });

    if (data.digits.length) {
      selectSeg(0);
    }
  }

  function renderBatchResult(data) {
    showResultState("batch");
    $("#batchKpis").innerHTML = `
      <div class="batch-kpi"><span>Total</span><strong>${data.total_files}</strong></div>
      <div class="batch-kpi"><span>Avg Confidence</span><strong>${data.average_confidence.toFixed(1)}%</strong></div>
      <div class="batch-kpi"><span>Low Conf</span><strong>${data.low_confidence_count}</strong></div>
      <div class="batch-kpi"><span>Latency</span><strong>${data.latency_ms} ms</strong></div>
    `;
    $("#batchTableBody").innerHTML = (data.results || [])
      .map((r) => {
        if (!r.ok) {
          return `
            <tr>
              <td>—</td>
              <td>${escapeHtml(r.filename)}</td>
              <td colspan="3" class="muted">${escapeHtml(r.error)}</td>
              <td><span class="chip warn">Error</span></td>
            </tr>`;
        }
        const runner = r.top2?.[1] ? `${r.top2[1].digit} (${r.top2[1].probability}%)` : "—";
        return `
          <tr>
            <td><img class="table-thumb" src="${r.thumbnail}" alt="${r.predicted_digit}" /></td>
            <td class="small-text">${escapeHtml(r.filename)}</td>
            <td class="mono"><strong>${r.predicted_digit}</strong></td>
            <td class="mono">${r.confidence.toFixed(2)}%</td>
            <td class="mono small-text muted">${runner}</td>
            <td>${r.is_low_confidence ? '<span class="chip warn">Low Conf</span>' : '<span class="chip">OK</span>'}</td>
          </tr>`;
      })
      .join("");
  }

  // ---------------- Pipeline & 28x28 Inspector ----------------
  function renderPipelineSingle(data) {
    const card = $("#pipelineCard");
    card.classList.remove("hidden");
    const stages = data.stages || {};
    const items = [
      { title: "1. Grayscale", desc: data.was_inverted ? "Auto-inverted (light paper)" : "Native dark canvas", src: stages.grayscale },
      { title: "2. Cleaned & Thresholded", desc: "Illumination & noise cleanup", src: stages.cleaned },
      { title: "3. Tight Bounding Crop", desc: "Isolated stroke region", src: stages.cropped },
      { title: "4. 28×28 COM Tensor", desc: "Center-of-Mass aligned", src: stages.final_28, pixelated: true },
    ];
    if (data.gradcam?.overlay) {
      items.push({
        title: "5. Grad-CAM Overlay",
        desc: `Attention (${data.gradcam.source_model})`,
        src: data.gradcam.overlay,
      });
    }
    $("#pipelineStages").innerHTML = items
      .filter((it) => it.src)
      .map(
        (it) => `
          <div class="stage-card">
            <img src="${it.src}" alt="${escapeHtml(it.title)}" class="${it.pixelated ? "pixelated" : ""}" />
            <div class="stage-title">${escapeHtml(it.title)}</div>
            <div class="stage-desc">${escapeHtml(it.desc)}</div>
          </div>`
      )
      .join("");

    state.lastGrid28 = data.grid_28 || null;
    if (!$("#pixelInspector").classList.contains("hidden") && state.lastGrid28) {
      drawPixelGrid(state.lastGrid28);
    }
  }

  function renderPipelineMultiDigit(parentData, item) {
    const card = $("#pipelineCard");
    card.classList.remove("hidden");
    const items = [
      { title: "Full Cleaned Frame", desc: `${parentData.digit_count} digits segmented`, src: parentData.cleaned_preview },
      { title: `Digit #${item.index + 1} Crop`, desc: `Predicted: ${item.predicted_digit}`, src: item.cropped },
      { title: "28×28 COM Tensor", desc: `Confidence: ${item.confidence.toFixed(1)}%`, src: item.final_28, pixelated: true },
    ];
    if (item.gradcam?.overlay) {
      items.push({ title: "Grad-CAM Overlay", desc: item.gradcam.source_model, src: item.gradcam.overlay });
    }
    $("#pipelineStages").innerHTML = items
      .filter((it) => it.src)
      .map(
        (it) => `
          <div class="stage-card">
            <img src="${it.src}" alt="${escapeHtml(it.title)}" class="${it.pixelated ? "pixelated" : ""}" />
            <div class="stage-title">${escapeHtml(it.title)}</div>
            <div class="stage-desc">${escapeHtml(it.desc)}</div>
          </div>`
      )
      .join("");

    state.lastGrid28 = item.grid_28 || null;
    if (!$("#pixelInspector").classList.contains("hidden") && state.lastGrid28) {
      drawPixelGrid(state.lastGrid28);
    }
  }

  function drawPixelGrid(grid) {
    const pCanvas = $("#pixelGridCanvas");
    const pCtx = pCanvas.getContext("2d");
    const cell = 12; // 28 * 12 = 336
    pCtx.clearRect(0, 0, pCanvas.width, pCanvas.height);

    for (let r = 0; r < 28; r++) {
      for (let c = 0; c < 28; c++) {
        const val = grid[r]?.[c] ?? 0;
        const g = Math.round(val * 255);
        pCtx.fillStyle = `rgb(${g},${g},${g})`;
        pCtx.fillRect(c * cell, r * cell, cell, cell);
        pCtx.strokeStyle = "rgba(99,102,241,0.14)";
        pCtx.lineWidth = 0.5;
        pCtx.strokeRect(c * cell, r * cell, cell, cell);
      }
    }
  }

  function initPixelInspector() {
    $("#togglePixelGridBtn").addEventListener("click", () => {
      const box = $("#pixelInspector");
      const opening = box.classList.contains("hidden");
      box.classList.toggle("hidden", !opening);
      $("#togglePixelGridBtn").textContent = opening ? "Hide 28×28 Tensor Grid" : "Inspect 28×28 Tensor Grid";
      if (opening && state.lastGrid28) {
        drawPixelGrid(state.lastGrid28);
      }
    });

    const pCanvas = $("#pixelGridCanvas");
    pCanvas.addEventListener("mousemove", (e) => {
      if (!state.lastGrid28) return;
      const rect = pCanvas.getBoundingClientRect();
      const c = Math.min(27, Math.max(0, Math.floor(((e.clientX - rect.left) / rect.width) * 28)));
      const r = Math.min(27, Math.max(0, Math.floor(((e.clientY - rect.top) / rect.height) * 28)));
      const v = state.lastGrid28[r]?.[c] ?? 0;
      $("#pixelReadout").textContent = `Row: ${r} · Col: ${c} · Value: ${v.toFixed(2)} (${Math.round(v * 255)}/255)`;
    });

    $("#copyNumberBtn").addEventListener("click", async () => {
      const txt = $("#multiNumberText").textContent;
      if (!txt || txt === "—") return;
      try {
        await navigator.clipboard.writeText(txt);
        showToast(`Copied "${txt}"`);
      } catch (_) {
        showToast("Copy unavailable in this browser.");
      }
    });
  }

  // ---------------- Feedback (Active Learning) ----------------
  function initFeedback() {
    $("#digitPickerRow").innerHTML = Array.from({ length: 10 }, (_, d) =>
      `<button class="digit-pick-btn" data-true-digit="${d}">${d}</button>`
    ).join("");

    $("#fbYesBtn").addEventListener("click", () => {
      if (!state.lastResult || state.lastResult.mode !== "single") return;
      submitFeedback(state.lastResult.predicted_digit);
    });

    $("#fbNoBtn").addEventListener("click", () => {
      $("#feedbackPicker").classList.remove("hidden");
    });

    $$(".digit-pick-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        submitFeedback(Number(btn.dataset.trueDigit));
      });
    });
  }

  async function submitFeedback(trueDigit) {
    if (!state.lastResult || state.feedbackSubmitted) return;
    state.feedbackSubmitted = true;
    const payload = {
      predicted_digit: state.lastResult.predicted_digit,
      true_digit: trueDigit,
      model_id: state.lastResult.model_id,
      confidence: state.lastResult.confidence,
      mode: state.lastResult.mode,
      source: state.lastSourceType,
    };
    try {
      const res = await fetch("/api/feedback", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (data.ok) {
        $("#feedbackBar").classList.add("hidden");
        $("#feedbackPicker").classList.add("hidden");
        const done = $("#feedbackDone");
        done.textContent = trueDigit === payload.predicted_digit
          ? `Thanks! Logged correct prediction (${trueDigit}) to active-learning log.`
          : `Correction logged: Predicted ${payload.predicted_digit} → True ${trueDigit}.`;
        done.classList.remove("hidden");
      }
    } catch (_) {
      showToast("Could not save feedback.");
    }
  }

  // ---------------- History ----------------
  function loadLocalHistory() {
    try {
      state.sessionHistory = JSON.parse(localStorage.getItem(HISTORY_KEY) || "[]");
    } catch (_) {
      state.sessionHistory = [];
    }
  }

  function recordHistory(item) {
    const entry = {
      ...item,
      time: new Date().toLocaleTimeString(),
      iso: new Date().toISOString(),
    };
    state.sessionHistory.unshift(entry);
    if (state.sessionHistory.length > 60) state.sessionHistory.length = 60;
    try {
      localStorage.setItem(HISTORY_KEY, JSON.stringify(state.sessionHistory));
    } catch (_) {}
    $("#histTotalRuns").textContent = state.sessionHistory.length;
  }

  function renderSessionHistory() {
    const filter = $("#historyFilterDigit").value;
    const rows = filter === "all"
      ? state.sessionHistory
      : state.sessionHistory.filter((r) => String(r.predicted).includes(filter));

    $("#histTotalRuns").textContent = state.sessionHistory.length;
    if (!rows.length) {
      $("#historyTableBody").innerHTML = `<tr><td colspan="7" class="muted" style="text-align:center;padding:22px;">No predictions recorded yet.</td></tr>`;
      return;
    }

    $("#historyTableBody").innerHTML = rows
      .map(
        (r) => `
          <tr>
            <td>${r.preview ? `<img class="table-thumb" src="${r.preview}" alt="${escapeHtml(r.predicted)}" />` : "—"}</td>
            <td class="mono"><strong>${escapeHtml(r.predicted)}</strong></td>
            <td><span class="chip muted">${escapeHtml(r.mode)}</span></td>
            <td class="small-text">${escapeHtml(r.model)}</td>
            <td class="mono">${Number(r.confidence).toFixed(2)}%</td>
            <td class="mono small-text muted">${r.latency} ms</td>
            <td class="small-text muted">${escapeHtml(r.time)}</td>
          </tr>`
      )
      .join("");
  }

  async function loadServerFeedback() {
    try {
      const res = await fetch("/api/feedback");
      const data = await res.json();
      $("#histFeedbackCount").textContent = data.total ?? 0;
      $("#histVerifiedAcc").textContent = data.user_verified_accuracy != null ? `${data.user_verified_accuracy}%` : "—";
      const entries = data.entries || [];
      if (!entries.length) {
        $("#feedbackTableBody").innerHTML = `<tr><td colspan="6" class="muted" style="text-align:center;padding:22px;">No feedback entries yet. Mark predictions in Studio!</td></tr>`;
        return;
      }
      $("#feedbackTableBody").innerHTML = entries
        .map(
          (e) => `
            <tr>
              <td class="small-text muted mono">${escapeHtml(e.timestamp)}</td>
              <td class="small-text">${escapeHtml(e.model_id)}</td>
              <td class="mono"><strong>${e.predicted_digit}</strong></td>
              <td class="mono"><strong>${e.true_digit}</strong></td>
              <td>${e.is_correct ? '<span class="chip">Correct</span>' : '<span class="chip warn">Corrected</span>'}</td>
              <td class="mono">${Number(e.confidence).toFixed(2)}%</td>
            </tr>`
        )
        .join("");
    } catch (_) {}
  }

  function initHistoryControls() {
    $("#historyFilterDigit").addEventListener("change", renderSessionHistory);
    $("#exportHistoryBtn").addEventListener("click", () => {
      if (!state.sessionHistory.length) return showToast("No history to export.");
      const rows = [["timestamp", "predicted", "mode", "model", "confidence_pct", "latency_ms"]];
      state.sessionHistory.forEach((r) => rows.push([r.iso, r.predicted, r.mode, r.model, r.confidence, r.latency]));
      downloadCsv("mnist_session_history.csv", rows);
      showToast("Session history exported!");
    });
    $("#clearHistoryBtn").addEventListener("click", () => {
      state.sessionHistory = [];
      localStorage.removeItem(HISTORY_KEY);
      renderSessionHistory();
      showToast("Session history cleared.");
    });
    $("#clearFeedbackBtn").addEventListener("click", async () => {
      await fetch("/api/feedback", { method: "DELETE" });
      loadServerFeedback();
      showToast("Server feedback log cleared.");
    });
  }

  // ---------------- Analytics Rendering ----------------
  function renderAnalytics() {
    const m = state.metricsData;
    if (!m) return;

    const bestId = m.best_model;
    const bestModel = m.models[bestId];
    $("#anTestSamples").textContent = (m.dataset?.test_samples || 10000).toLocaleString();
    $("#anBestAcc").textContent = `${bestModel.accuracy.toFixed(2)}%`;
    $("#anBestF1").textContent = (bestModel.macro_f1 * 100).toFixed(2) + "%";
    $("#metricsGeneratedAt").textContent = `Updated: ${m.generated_at}`;

    // Comparison Table
    const order = ["deep_mlp", "baseline_cnn", "advanced_cnn", "ensemble"].filter((k) => m.models[k]);
    $("#comparisonTableBody").innerHTML = order
      .map((id) => {
        const md = m.models[id];
        const isBest = id === bestId;
        return `
          <tr>
            <td><strong>${escapeHtml(md.display_name)}</strong>${isBest ? '<span class="badge-best">Best</span>' : ""}</td>
            <td class="mono"><strong>${md.accuracy.toFixed(2)}%</strong></td>
            <td class="mono">${md.errors_count}</td>
            <td class="mono">${md.loss.toFixed(4)}</td>
            <td class="mono">${md.macro_f1.toFixed(4)}</td>
            <td class="mono">${formatParams(md.params)}</td>
            <td class="mono">${md.size_mb} MB</td>
            <td class="mono">${md.latency_ms} ms</td>
          </tr>`;
      })
      .join("");

    renderComparisonChart();
    renderTrainingHistoryChart();

    // Confusion matrix selector
    const cmSelect = $("#cmModelSelect");
    if (!cmSelect.options.length) {
      cmSelect.innerHTML = order
        .map((id) => `<option value="${id}">${escapeHtml(m.models[id].display_name)}</option>`)
        .join("");
      cmSelect.value = m.models[state.cmModelId] ? state.cmModelId : bestId;
      cmSelect.addEventListener("change", () => {
        state.cmModelId = cmSelect.value;
        renderConfusionMatrix();
        renderPerClass();
      });
    }
    state.cmModelId = cmSelect.value;
    renderConfusionMatrix();
    renderPerClass();
    renderErrorsGallery();
  }

  function renderComparisonChart() {
    const m = state.metricsData;
    if (!m) return;
    const order = ["deep_mlp", "baseline_cnn", "advanced_cnn", "ensemble"].filter((k) => m.models[k]);
    const colors = { deep_mlp: "#f59e0b", baseline_cnn: "#38bdf8", advanced_cnn: "#6366f1", ensemble: "#10b981" };
    const isLight = document.documentElement.getAttribute("data-theme") === "light";
    const textCol = isLight ? "#475569" : "#a1a4b5";
    const gridCol = isLight ? "rgba(15,23,42,0.08)" : "rgba(255,255,255,0.08)";

    const w = 420;
    const h = 210;
    const padL = 42, padR = 14, padT = 20, padB = 34;
    const plotW = w - padL - padR;
    const plotH = h - padT - padB;
    const minAcc = Math.max(95, Math.floor(Math.min(...order.map((k) => m.models[k].accuracy)) - 1));
    const maxAcc = 100;

    const bars = order.map((id, i) => {
      const md = m.models[id];
      const bw = Math.min(54, plotW / order.length - 18);
      const x = padL + (i + 0.5) * (plotW / order.length) - bw / 2;
      const frac = Math.max(0.03, (md.accuracy - minAcc) / (maxAcc - minAcc));
      const bh = frac * plotH;
      const y = padT + plotH - bh;
      const shortName = md.display_name.replace("Soft-Voting ", "");
      return `
        <rect x="${x}" y="${y}" width="${bw}" height="${bh}" rx="6" fill="${colors[id] || "#6366f1"}" />
        <text x="${x + bw / 2}" y="${y - 5}" text-anchor="middle" fill="${textCol}" font-size="10.5" font-weight="700" font-family="JetBrains Mono">${md.accuracy.toFixed(2)}%</text>
        <text x="${x + bw / 2}" y="${h - 12}" text-anchor="middle" fill="${textCol}" font-size="10" font-weight="600">${escapeHtml(shortName)}</text>
      `;
    }).join("");

    const ticks = [minAcc, (minAcc + maxAcc) / 2, maxAcc].map((t) => {
      const y = padT + plotH - ((t - minAcc) / (maxAcc - minAcc)) * plotH;
      return `
        <line x1="${padL}" y1="${y}" x2="${w - padR}" y2="${y}" stroke="${gridCol}" stroke-dasharray="3 3" />
        <text x="${padL - 6}" y="${y + 3}" text-anchor="end" fill="${textCol}" font-size="9.5" font-family="JetBrains Mono">${t.toFixed(0)}%</text>
      `;
    }).join("");

    $("#comparisonChartBox").innerHTML = `<svg viewBox="0 0 ${w} ${h}" width="100%" role="img" aria-label="Model accuracy chart">${ticks}${bars}</svg>`;
  }

  function renderTrainingHistoryChart() {
    const m = state.metricsData;
    if (!m || !m.histories) return;
    const metric = state.historyMetric;
    const isAcc = metric === "accuracy";
    const seriesKeys = Object.keys(m.histories).filter((k) => m.histories[k]?.accuracy?.length);
    if (!seriesKeys.length) {
      $("#trainingHistoryChart").innerHTML = `<p class="muted small-text">No training history curves available.</p>`;
      return;
    }

    const palette = {
      advanced_cnn: { color: "#6366f1", name: "Advanced CNN" },
      baseline_cnn: { color: "#38bdf8", name: "Baseline CNN" },
      deep_mlp: { color: "#f59e0b", name: "Deep MLP" },
    };

    const isLight = document.documentElement.getAttribute("data-theme") === "light";
    const textCol = isLight ? "#475569" : "#a1a4b5";
    const gridCol = isLight ? "rgba(15,23,42,0.08)" : "rgba(255,255,255,0.08)";

    const w = 860, h = 250, padL = 52, padR = 20, padT = 18, padB = 34;
    const plotW = w - padL - padR;
    const plotH = h - padT - padB;

    const maxEpochs = Math.max(...seriesKeys.map((k) => m.histories[k].accuracy.length));
    const allVals = [];
    seriesKeys.forEach((k) => {
      const tr = m.histories[k][isAcc ? "accuracy" : "loss"];
      const va = m.histories[k][isAcc ? "val_accuracy" : "val_loss"];
      tr.forEach((v) => allVals.push(isAcc ? v * 100 : v));
      va.forEach((v) => allVals.push(isAcc ? v * 100 : v));
    });

    let yMin = Math.min(...allVals);
    let yMax = Math.max(...allVals);
    const pad = (yMax - yMin) * 0.1 || 0.05;
    yMin = isAcc ? Math.max(80, Math.floor(yMin - pad)) : Math.max(0, yMin - pad);
    yMax = isAcc ? Math.min(100, Math.ceil(yMax + pad)) : yMax + pad;

    const xOf = (ep) => padL + (maxEpochs > 1 ? (ep / (maxEpochs - 1)) * plotW : plotW / 2);
    const yOf = (val) => padT + plotH - ((val - yMin) / Math.max(yMax - yMin, 1e-6)) * plotH;

    let grid = "";
    for (let i = 0; i <= 4; i++) {
      const v = yMin + (i / 4) * (yMax - yMin);
      const y = yOf(v);
      grid += `<line x1="${padL}" y1="${y}" x2="${w - padR}" y2="${y}" stroke="${gridCol}" />`;
      grid += `<text x="${padL - 8}" y="${y + 4}" text-anchor="end" fill="${textCol}" font-size="10" font-family="JetBrains Mono">${isAcc ? v.toFixed(1) + "%" : v.toFixed(3)}</text>`;
    }
    for (let ep = 0; ep < maxEpochs; ep++) {
      const x = xOf(ep);
      grid += `<text x="${x}" y="${h - 10}" text-anchor="middle" fill="${textCol}" font-size="10" font-family="JetBrains Mono">E${ep + 1}</text>`;
    }

    let paths = "";
    let legend = "";
    seriesKeys.forEach((k) => {
      const meta = palette[k] || { color: "#10b981", name: k };
      const tr = m.histories[k][isAcc ? "accuracy" : "loss"].map((v) => (isAcc ? v * 100 : v));
      const va = m.histories[k][isAcc ? "val_accuracy" : "val_loss"].map((v) => (isAcc ? v * 100 : v));

      const trD = tr.map((v, i) => `${i === 0 ? "M" : "L"}${xOf(i).toFixed(1)},${yOf(v).toFixed(1)}`).join(" ");
      const vaD = va.map((v, i) => `${i === 0 ? "M" : "L"}${xOf(i).toFixed(1)},${yOf(v).toFixed(1)}`).join(" ");

      paths += `<path d="${trD}" fill="none" stroke="${meta.color}" stroke-width="1.6" stroke-dasharray="5 4" opacity="0.65" />`;
      paths += `<path d="${vaD}" fill="none" stroke="${meta.color}" stroke-width="2.6" stroke-linecap="round" />`;
      va.forEach((v, i) => {
        paths += `<circle cx="${xOf(i).toFixed(1)}" cy="${yOf(v).toFixed(1)}" r="3" fill="${meta.color}"><title>${meta.name} Val E${i + 1}: ${isAcc ? v.toFixed(2) + "%" : v.toFixed(4)}</title></circle>`;
      });

      legend += `
        <span class="legend-item"><span class="legend-swatch" style="background:${meta.color}"></span>${meta.name} (Val)</span>
        <span class="legend-item"><span class="legend-swatch dashed" style="border-color:${meta.color}"></span>${meta.name} (Train)</span>
      `;
    });

    $("#trainingHistoryChart").innerHTML = `<svg viewBox="0 0 ${w} ${h}" width="100%">${grid}${paths}</svg>`;
    $("#historyLegend").innerHTML = legend;
  }

  function renderConfusionMatrix() {
    const md = state.metricsData?.models?.[state.cmModelId];
    if (!md?.confusion_matrix) return;
    const cm = md.confusion_matrix;
    const isLight = document.documentElement.getAttribute("data-theme") === "light";

    let html = `<div class="cm-grid"><div class="cm-axis" title="True \\ Predicted">T\\P</div>`;
    for (let c = 0; c < 10; c++) html += `<div class="cm-axis">${c}</div>`;

    for (let r = 0; r < 10; r++) {
      const rowTotal = cm[r].reduce((a, b) => a + b, 0) || 1;
      html += `<div class="cm-axis">${r}</div>`;
      for (let c = 0; c < 10; c++) {
        const val = cm[r][c];
        const isDiag = r === c;
        let bg, fg;
        if (isDiag) {
          const alpha = Math.max(0.28, Math.min(0.95, val / rowTotal));
          bg = `rgba(99, 102, 241, ${alpha.toFixed(2)})`;
          fg = alpha > 0.45 ? "#ffffff" : (isLight ? "#0f172a" : "#e5e7eb");
        } else if (val > 0) {
          const alpha = Math.max(0.18, Math.min(0.85, val / 12));
          bg = `rgba(244, 63, 94, ${alpha.toFixed(2)})`;
          fg = alpha > 0.45 ? "#fff" : (isLight ? "#881337" : "#fecdd3");
        } else {
          bg = isLight ? "rgba(15,23,42,0.035)" : "rgba(255,255,255,0.03)";
          fg = isLight ? "#94a3b8" : "#52586e";
        }
        const pct = ((val / rowTotal) * 100).toFixed(2);
        html += `<div class="cm-cell" style="background:${bg};color:${fg}" data-r="${r}" data-c="${c}" data-val="${val}" data-pct="${pct}">${val}</div>`;
      }
    }
    html += `</div>`;
    $("#confusionMatrixContainer").innerHTML = html;

    $$("#confusionMatrixContainer .cm-cell").forEach((cell) => {
      cell.addEventListener("mouseenter", () => {
        const { r, c, val, pct } = cell.dataset;
        const kind = r === c ? "Correctly classified" : "Misclassified";
        $("#cmReadout").textContent = `${kind} · True ${r} → Pred ${c}: ${val} samples (${pct}% of class ${r})`;
      });
    });
  }

  function renderPerClass() {
    const md = state.metricsData?.models?.[state.cmModelId];
    if (!md?.per_class) return;
    $("#perClassModelLabel").textContent = md.display_name;

    $("#perClassBars").innerHTML = md.per_class
      .map((row) => {
        const pct = row.f1 * 100;
        const barH = Math.max(8, ((pct - 96) / 4) * 76); // zoom nicely into 96-100% range
        return `
          <div class="pc-col" title="Digit ${row.digit}: F1 ${pct.toFixed(2)}%">
            <span class="pc-val">${pct.toFixed(1)}</span>
            <div class="pc-bar" style="height:${Math.min(82, Math.max(10, barH))}px"></div>
            <span class="pc-label">${row.digit}</span>
          </div>`;
      })
      .join("");

    $("#perClassTableBody").innerHTML = md.per_class
      .map(
        (r) => `
          <tr>
            <td class="mono"><strong>${r.digit}</strong></td>
            <td class="mono">${(r.precision * 100).toFixed(2)}%</td>
            <td class="mono">${(r.recall * 100).toFixed(2)}%</td>
            <td class="mono"><strong>${(r.f1 * 100).toFixed(2)}%</strong></td>
            <td class="mono muted">${r.support}</td>
          </tr>`
      )
      .join("");
  }

  function renderErrorsGallery() {
    const items = state.errorSamples || [];
    if (!items.length) {
      $("#errorsGallery").innerHTML = `<p class="muted small-text">No error samples exported yet.</p>`;
      return;
    }
    $("#errorsGallery").innerHTML = items
      .map(
        (it, i) => `
          <div class="err-card" data-err-idx="${i}" title="Click to test this hard digit in Studio">
            <img src="${it.image}" alt="True ${it.true_label}, Predicted ${it.predicted_label}" />
            <div class="err-labels">
              <span class="err-true">T:${it.true_label}</span>
              <span class="err-pred">P:${it.predicted_label}</span>
            </div>
            <div class="err-conf">${it.confidence.toFixed(1)}% wrong conf</div>
          </div>`
      )
      .join("");

    $$("#errorsGallery .err-card").forEach((el) => {
      el.addEventListener("click", () => {
        const it = items[Number(el.dataset.errIdx)];
        if (!it) return;
        switchTab("studio");
        loadImageUrlOntoCanvas(it.image, "error-gallery");
        showToast(`Loaded hard test digit (True: ${it.true_label})`);
      });
    });
  }

  // ---------------- Architecture Explorer ----------------
  function renderArchitectureExplorer() {
    const select = $("#archModelSelect");
    const withArch = state.modelsMeta.filter((m) => m.architecture && m.architecture.length);
    if (!withArch.length) return;

    if (!select.options.length) {
      select.innerHTML = withArch
        .map((m) => `<option value="${m.id}">${escapeHtml(m.display_name)} (${formatParams(m.params)} params)</option>`)
        .join("");
      select.value = withArch.some((m) => m.id === "advanced_cnn") ? "advanced_cnn" : withArch[0].id;
      select.addEventListener("change", () => {
        state.archModelId = select.value;
        renderArchitectureExplorer();
      });
    }

    const md = withArch.find((m) => m.id === select.value) || withArch[0];
    $("#archModelDesc").textContent = `${md.description} — Accuracy: ${md.accuracy?.toFixed(2) ?? "—"}%, Size: ${md.size_mb ?? "—"} MB, Median Latency: ${md.latency_ms ?? "—"} ms.`;
    $("#archTableBody").innerHTML = md.architecture
      .map(
        (layer, i) => `
          <tr>
            <td class="mono muted">${i + 1}</td>
            <td class="mono"><strong>${escapeHtml(layer.name)}</strong></td>
            <td><span class="chip muted">${escapeHtml(layer.type)}</span></td>
            <td class="mono small-text">${escapeHtml(layer.output_shape)}</td>
            <td class="mono">${layer.params.toLocaleString()}</td>
          </tr>`
      )
      .join("");
  }

  // ---------------- Keyboard Shortcuts ----------------
  function initShortcuts() {
    document.addEventListener("keydown", (e) => {
      if (e.target.matches("input, select, textarea")) return;
      if (e.key === "Escape") {
        $("#shortcutsModal").classList.add("hidden");
      } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z") {
        e.preventDefault();
        undoCanvas();
      } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "y") {
        e.preventDefault();
        redoCanvas();
      } else if (e.key.toLowerCase() === "c" && state.inputMode === "draw") {
        $("#clearCanvasBtn").click();
      } else if (e.key === "Enter" && $("#view-studio").classList.contains("active")) {
        runPrediction();
      } else if (e.key === "1") {
        setInputMode("draw");
      } else if (e.key === "2") {
        setInputMode("upload");
      } else if (e.key === "3") {
        setInputMode("batch");
      }
    });
  }

  // ---------------- Initial Data Bootstrap ----------------
  async function bootstrap() {
    try {
      const [healthRes, modelsRes, metricsRes, errorsRes] = await Promise.all([
        fetch("/api/health"),
        fetch("/api/models"),
        fetch("/api/metrics"),
        fetch("/api/errors"),
      ]);

      const health = await healthRes.json();
      $("#apiStatusDot").classList.add(health.status === "ok" ? "online" : "offline");
      $("#apiStatusText").textContent = health.status === "ok"
        ? `Ready · TF ${health.tensorflow_version}`
        : "Offline";

      const modelsPayload = await modelsRes.json();
      state.modelsMeta = modelsPayload.models || [];
      $("#heroModelsCount").textContent = state.modelsMeta.length;

      const select = $("#modelSelect");
      select.innerHTML = state.modelsMeta
        .map((m) => {
          const accLabel = m.accuracy != null ? ` (${m.accuracy.toFixed(2)}%)` : "";
          return `<option value="${m.id}">${escapeHtml(m.display_name)}${accLabel}</option>`;
        })
        .join("");
      if (modelsPayload.default_model) select.value = modelsPayload.default_model;

      if (metricsRes.ok) {
        state.metricsData = await metricsRes.json();
        const bestId = state.metricsData.best_model;
        const bestAcc = state.metricsData.models?.[bestId]?.accuracy;
        if (bestAcc != null) $("#heroBestAcc").textContent = `${bestAcc.toFixed(2)}%`;
        const red = state.metricsData.error_reduction_vs_baseline_pct;
        if (red != null) $("#heroErrorRed").textContent = red > 0 ? `-${red.toFixed(1)}%` : `${red.toFixed(1)}%`;

        // Quick test samples strip
        const samples = state.metricsData.samples || [];
        $("#samplesRow").innerHTML = samples
          .map(
            (s) => `
              <button class="sample-tile" data-sample-url="${s.url}" title="Test MNIST digit ${s.digit}">
                <img src="${s.url}" alt="Sample ${s.digit}" />
                <span>${s.digit}</span>
              </button>`
          )
          .join("");
        $$(".sample-tile").forEach((btn) => {
          btn.addEventListener("click", () => loadImageUrlOntoCanvas(btn.dataset.sampleUrl, "sample"));
        });
      }

      if (errorsRes.ok) {
        const errPayload = await errorsRes.json();
        state.errorSamples = errPayload.samples || [];
      }

      // History metric toggle
      $$("#historyMetricToggle .seg-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
          state.historyMetric = btn.dataset.histMetric;
          $$("#historyMetricToggle .seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
          renderTrainingHistoryChart();
        });
      });

      loadServerFeedback();
    } catch (err) {
      $("#apiStatusDot").classList.add("offline");
      $("#apiStatusText").textContent = "Server Offline";
      console.error("Bootstrap error:", err);
    }
  }

  // ---------------- Start App ----------------
  document.addEventListener("DOMContentLoaded", () => {
    initTheme();
    initNavigation();
    initCanvas();
    initModeControls();
    initUploaders();
    initPixelInspector();
    initFeedback();
    loadLocalHistory();
    initHistoryControls();
    initShortcuts();
    $("#histTotalRuns").textContent = state.sessionHistory.length;
    bootstrap();
  });
})();
