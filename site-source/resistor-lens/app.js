(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const fileInput = $("file-input");
  const cameraInput = $("camera-input");
  const dropZone = $("drop-zone");
  const previewPanel = $("preview-panel");
  const imagePreview = $("image-preview");
  const overlayCanvas = $("overlay-canvas");
  const previewStatusText = $("preview-status-text");
  const analysisSpinner = $("analysis-spinner");
  const resultsPanel = $("results-panel");
  const cameraPanel = $("camera-panel");
  const cameraVideo = $("camera-video");
  const toast = $("toast");
  const state = { file: null, objectUrl: null, image: null, cameraStream: null, results: [], analysisSize: null, requestId: 0, abortController: null };

  function showToast(message) {
    toast.textContent = message;
    toast.hidden = false;
    clearTimeout(showToast.timer);
    showToast.timer = setTimeout(() => { toast.hidden = true; }, 4500);
  }

  function clearImage() {
    state.requestId += 1;
    state.abortController?.abort();
    if (state.objectUrl) URL.revokeObjectURL(state.objectUrl);
    state.file = null; state.objectUrl = null; state.image = null; state.results = []; state.analysisSize = null;
    previewPanel.hidden = true; resultsPanel.hidden = true; $("clear-button").hidden = true;
    imagePreview.removeAttribute("src"); previewStatusText.textContent = "Pronto para analisar"; analysisSpinner.hidden = true;
    overlayCanvas.width = 1; overlayCanvas.height = 1;
    dropZone.hidden = false; stopCamera();
  }

  function isImageFile(file) { return Boolean(file && (file.type?.startsWith("image/") || /\.(jpe?g|png|webp|bmp|tiff?)$/i.test(file.name || ""))); }

  function loadFile(file, autoAnalyze = true) {
    if (!isImageFile(file)) return showToast("Escolha uma imagem JPG, PNG ou WEBP.");
    if (file.size > 20 * 1024 * 1024) return showToast("A imagem precisa ter no máximo 20 MB.");
    state.abortController?.abort();
    if (state.objectUrl) URL.revokeObjectURL(state.objectUrl);
    state.file = file; state.objectUrl = URL.createObjectURL(file);
    const image = new Image();
    image.onload = () => {
      state.image = image; imagePreview.src = state.objectUrl; $("file-name").textContent = file.name || "foto-da-camera.jpg";
      dropZone.hidden = true; cameraPanel.hidden = true; previewPanel.hidden = false; resultsPanel.hidden = true; $("clear-button").hidden = false;
      previewStatusText.textContent = `${image.naturalWidth} × ${image.naturalHeight}px · pronto`; analysisSpinner.hidden = true;
      if (autoAnalyze) analyzeImage();
    };
    image.onerror = () => showToast("Não consegui abrir esta imagem.");
    image.src = state.objectUrl;
  }

  function onFiles(files) {
    const file = Array.from(files || []).find(isImageFile);
    if (file) loadFile(file);
    else if (files?.length) showToast("Solte um arquivo de imagem JPG, PNG ou WEBP.");
  }

  function hasFiles(event) {
    const dataTransfer = event.dataTransfer;
    if (!dataTransfer) return false;
    return Boolean(dataTransfer.files?.length || Array.from(dataTransfer.items || []).some((item) => item.kind === "file") || Array.from(dataTransfer.types || []).some((type) => type === "Files" || type === "application/x-moz-file"));
  }
  function handleDragEnter(event) { if (!hasFiles(event)) return; event.preventDefault(); event.dataTransfer.dropEffect = "copy"; dropZone.classList.add("is-dragging"); }
  function handleDragOver(event) { if (!hasFiles(event)) return; event.preventDefault(); event.dataTransfer.dropEffect = "copy"; dropZone.classList.add("is-dragging"); }
  function handleDragLeave(event) { if (!event.relatedTarget || !dropZone.contains(event.relatedTarget)) dropZone.classList.remove("is-dragging"); }
  function handleDrop(event) { if (!hasFiles(event)) return; event.preventDefault(); event.stopPropagation(); dropZone.classList.remove("is-dragging"); onFiles(event.dataTransfer.files); }

  dropZone.addEventListener("click", () => fileInput.click());
  dropZone.addEventListener("keydown", (event) => { if (event.key === "Enter" || event.key === " ") { event.preventDefault(); fileInput.click(); } });
  fileInput.addEventListener("change", () => { onFiles(fileInput.files); fileInput.value = ""; });
  cameraInput.addEventListener("change", () => { onFiles(cameraInput.files); cameraInput.value = ""; });
  dropZone.addEventListener("dragenter", handleDragEnter);
  dropZone.addEventListener("dragover", handleDragOver);
  dropZone.addEventListener("dragleave", handleDragLeave);
  dropZone.addEventListener("drop", handleDrop);
  window.addEventListener("dragenter", (event) => { if (hasFiles(event)) { event.preventDefault(); event.dataTransfer.dropEffect = "copy"; } }, true);
  window.addEventListener("dragover", (event) => { if (hasFiles(event)) { event.preventDefault(); event.dataTransfer.dropEffect = "copy"; } }, true);
  window.addEventListener("drop", (event) => {
    if (!hasFiles(event)) return;
    event.preventDefault();
    dropZone.classList.remove("is-dragging");
    if (!dropZone.contains(event.target)) onFiles(event.dataTransfer.files);
  }, true);
  $("clear-button").addEventListener("click", clearImage);
  $("new-image-button").addEventListener("click", () => { clearImage(); $("analyzer").scrollIntoView({ behavior: "smooth" }); });
  $("analyze-button").addEventListener("click", analyzeImage);
  $("result-list").addEventListener("click", (event) => {
    const toggle = event.target.closest("[data-correction-toggle]");
    const cancel = event.target.closest("[data-correction-cancel]");
    const item = event.target.closest("li");
    if (toggle && item) {
      const form = item.querySelector(".correction-form");
      form.hidden = !form.hidden;
      if (!form.hidden) form.querySelector("input").focus();
    } else if (cancel && item) {
      item.querySelector(".correction-form").hidden = true;
    }
  });
  $("result-list").addEventListener("submit", async (event) => {
    const form = event.target.closest("form[data-correction-form]");
    if (!form) return;
    event.preventDefault();
    await submitCorrection(Number(form.dataset.correctionForm), form);
  });

  $("demo-button").addEventListener("click", async () => {
    const demoButton = $("demo-button");
    demoButton.disabled = true;
    showToast("Carregando a imagem de exemplo…");
    try {
      const response = await fetch("/assets/Electronic-Axial-Lead-Resistors-Array.png?v=0.7", { cache: "no-store" });
      if (!response.ok) throw new Error();
      const blob = await response.blob();
      if (!blob.type.startsWith("image/")) throw new Error();
      loadFile(new File([blob], "Electronic-Axial-Lead-Resistors-Array.png", { type: blob.type || "image/png" }));
    } catch { showToast("A imagem de exemplo não está disponível."); }
    finally { demoButton.disabled = false; }
  });

  const colorLabels = { black: "Preto", brown: "Marrom", red: "Vermelho", orange: "Laranja", yellow: "Amarelo", green: "Verde", blue: "Azul", violet: "Violeta", gray: "Cinza", white: "Branco", gold: "Dourado", silver: "Prateado" };
  const colorDigits = ["black", "brown", "red", "orange", "yellow", "green", "blue", "violet", "gray", "white"];
  const colorMultipliers = { black: 0, brown: 1, red: 2, orange: 3, yellow: 4, green: 5, blue: 6, violet: 7, gray: 8, white: 9, gold: -1, silver: -2 };
  const toleranceColors = ["brown", "red", "green", "blue", "violet", "gray", "gold", "silver"];
  const toleranceLabels = { brown: "±1%", red: "±2%", green: "±0,5%", blue: "±0,25%", violet: "±0,1%", gray: "±0,05%", gold: "±5%", silver: "±10%" };

  function setColorOptions(selectId, colors, selected) {
    const select = $(selectId);
    select.innerHTML = colors.map((color) => `<option value="${color}"${color === selected ? " selected" : ""}>${colorLabels[color]}</option>`).join("");
  }

  function renderBandPreview(targetId, bands) {
    $(targetId).innerHTML = bands.map((color, index) => `<span class="band-chip ${color}"><i></i>${index + 1}. ${colorLabels[color]}</span>`).join("");
  }

  const diagramColors = { black: "#171717", brown: "#713b1c", red: "#d52d2d", orange: "#f07818", yellow: "#f1d21b", green: "#22a34a", blue: "#278bd8", violet: "#8856bb", gray: "#9b9b9b", white: "#ffffff", gold: "#c7a43a", silver: "#b8bec4" };
  function renderResistorDiagram(bands, digitCount) {
    const bandGroup = $("diagram-bands");
    const labelGroup = $("diagram-labels");
    const positions = digitCount === 2 ? [235, 295, 355, 500] : [220, 275, 330, 385, 500];
    const width = digitCount === 2 ? 24 : 18;
    const labels = digitCount === 2 ? ["1ª faixa", "2ª faixa", "Multiplicador", "Tolerância"] : ["1ª faixa", "2ª faixa", "3ª faixa", "Multiplicador", "Tolerância"];
    bandGroup.innerHTML = bands.map((color, index) => `<rect x="${positions[index]}" y="50" width="${width}" height="92" rx="2" fill="${diagramColors[color]}" stroke="#24221f" stroke-width="1.2" />`).join("");
    labelGroup.innerHTML = bands.map((color, index) => {
      const center = positions[index] + width / 2;
      const above = index === digitCount;
      const labelY = above ? 22 : 190;
      const lineStart = above ? 30 : 177;
      const lineEnd = above ? 51 : 141;
      return `<text x="${center}" y="${labelY}" text-anchor="middle">${labels[index]}</text><line x1="${center}" y1="${lineStart}" x2="${center}" y2="${lineEnd}" stroke="#24221f" stroke-width="1.4" marker-end="url(#diagram-arrow)" />`;
    }).join("");
    $("resistor-diagram-title").textContent = `Resistor de ${digitCount + 2} faixas: ${bands.map((color) => colorLabels[color]).join(", ")}`;
  }

  function currentDiagramBands(mode) {
    return mode === "5"
      ? [$("five-band-1").value, $("five-band-2").value, $("five-band-3").value, $("five-multiplier").value, $("five-tolerance").value]
      : [$("four-band-1").value, $("four-band-2").value, $("four-multiplier").value, $("four-tolerance").value];
  }

  function valueToBands(value, digitCount, tolerance) {
    value = Number(value);
    if (!Number.isFinite(value) || value <= 0) return null;
    let exponent = Math.floor(Math.log10(value)) - (digitCount - 1);
    let significant = Math.round(value / (10 ** exponent));
    if (significant >= 10 ** digitCount) { significant = Math.round(significant / 10); exponent += 1; }
    const multiplier = Object.keys(colorMultipliers).find((color) => colorMultipliers[color] === exponent);
    if (!multiplier || !tolerance) return null;
    const digits = String(significant).padStart(digitCount, "0").slice(-digitCount);
    const bands = digits.split("").map((digit) => colorDigits[Number(digit)]).concat(multiplier, tolerance);
    return { bands, value: Number(digits) * (10 ** exponent), tolerance: toleranceLabels[tolerance] };
  }

  function bandsToValue(bands, digitCount) {
    const digits = bands.slice(0, digitCount).map((color) => colorDigits.indexOf(color));
    const multiplier = colorMultipliers[bands[digitCount]];
    const tolerance = toleranceLabels[bands[digitCount + 1]];
    if (digits.some((digit) => digit < 0) || multiplier == null || !tolerance || digits[0] == null) return null;
    return { value: Number(digits.join("")) * (10 ** multiplier), tolerance };
  }

  function initCalculator() {
    setColorOptions("four-band-1", colorDigits, "yellow"); setColorOptions("four-band-2", colorDigits, "violet");
    setColorOptions("five-band-1", colorDigits, "yellow"); setColorOptions("five-band-2", colorDigits, "violet"); setColorOptions("five-band-3", colorDigits, "black");
    setColorOptions("four-multiplier", Object.keys(colorMultipliers), "brown");
    setColorOptions("five-multiplier", Object.keys(colorMultipliers), "brown");
    setColorOptions("four-tolerance", toleranceColors, "gold");
    setColorOptions("five-tolerance", toleranceColors, "gold");
    setColorOptions("four-value-tolerance", toleranceColors, "gold");
    setColorOptions("five-value-tolerance", toleranceColors, "gold");
    renderBandPreview("four-value-colors", ["yellow", "violet", "brown", "gold"]);
    renderBandPreview("five-value-colors", ["yellow", "violet", "black", "brown", "gold"]);
    renderResistorDiagram(["yellow", "violet", "brown", "gold"], 2);
    $("four-to-colors").addEventListener("click", () => {
      const converted = valueToBands($("four-ohms").value, 2, $("four-value-tolerance").value);
      if (!converted) return showToast("Informe um valor positivo de resistência.");
      renderBandPreview("four-value-colors", converted.bands); $("four-result").textContent = `${formatOhms(converted.value)} · ${converted.tolerance}`;
    });
    $("five-to-colors").addEventListener("click", () => {
      const converted = valueToBands($("five-ohms").value, 3, $("five-value-tolerance").value);
      if (!converted) return showToast("Informe um valor positivo de resistência.");
      renderBandPreview("five-value-colors", converted.bands); $("five-result").textContent = `${formatOhms(converted.value)} · ${converted.tolerance}`;
    });
    $("four-to-value").addEventListener("click", () => {
      const converted = bandsToValue([$("four-band-1").value, $("four-band-2").value, $("four-multiplier").value, $("four-tolerance").value], 2);
      $("four-result").textContent = converted ? `${formatOhms(converted.value)} · ${converted.tolerance}` : "Sequência de faixas inválida";
    });
    $("five-to-value").addEventListener("click", () => {
      const converted = bandsToValue([$("five-band-1").value, $("five-band-2").value, $("five-band-3").value, $("five-multiplier").value, $("five-tolerance").value], 3);
      $("five-result").textContent = converted ? `${formatOhms(converted.value)} · ${converted.tolerance}` : "Sequência de faixas inválida";
    });
  }

  function setCalculatorMode(mode) {
    const normalized = mode === "5" ? "5" : "4";
    const showFour = normalized === "4";
    const fourPanel = $("four-calculator");
    const fivePanel = $("five-calculator");
    fourPanel.hidden = !showFour;
    fivePanel.hidden = showFour;
    fourPanel.setAttribute("aria-hidden", String(!showFour));
    fivePanel.setAttribute("aria-hidden", String(showFour));
    $("band-count-select").value = normalized;
    renderResistorDiagram(currentDiagramBands(normalized), showFour ? 2 : 3);
  }

  let detectorVisibility = null;
  function toggleCalculator(open) {
    const panel = $("calculator-panel");
    const page = $("top");
    const detectorSections = { intro: $("intro-panel"), analyzer: $("analyzer"), results: $("results-panel") };
    if (open) {
      detectorVisibility = Object.fromEntries(Object.entries(detectorSections).map(([key, section]) => [key, section.hidden]));
      Object.values(detectorSections).forEach((section) => { section.hidden = true; });
      panel.hidden = false;
      page.classList.add("calculator-mode");
      $("calculator-button").setAttribute("aria-expanded", "true");
      panel.scrollIntoView({ behavior: "smooth", block: "start" });
      return;
    }
    panel.hidden = true;
    if (detectorVisibility) Object.entries(detectorSections).forEach(([key, section]) => { section.hidden = detectorVisibility[key]; });
    detectorVisibility = null;
    page.classList.remove("calculator-mode");
    $("calculator-button").setAttribute("aria-expanded", "false");
    page.scrollIntoView({ behavior: "smooth", block: "start" });
  }
  $("calculator-button").addEventListener("click", () => toggleCalculator($("calculator-panel").hidden));
  $("detector-button").addEventListener("click", () => toggleCalculator(false));
  $("close-calculator").addEventListener("click", () => toggleCalculator(false));
  initCalculator();
  $("band-count-select").addEventListener("change", (event) => setCalculatorMode(event.target.value));
  setCalculatorMode("4");
  $("four-to-colors").addEventListener("click", () => {
    const converted = valueToBands($("four-ohms").value, 2, $("four-value-tolerance").value);
    if (converted) renderResistorDiagram(converted.bands, 2);
  });
  $("five-to-colors").addEventListener("click", () => {
    const converted = valueToBands($("five-ohms").value, 3, $("five-value-tolerance").value);
    if (converted) renderResistorDiagram(converted.bands, 3);
  });
  $("four-to-value").addEventListener("click", () => renderResistorDiagram(currentDiagramBands("4"), 2));
  $("five-to-value").addEventListener("click", () => renderResistorDiagram(currentDiagramBands("5"), 3));
  ["four-band-1", "four-band-2", "four-multiplier", "four-tolerance"].forEach((id) => $(id).addEventListener("change", () => { if (!$("four-calculator").hidden) renderResistorDiagram(currentDiagramBands("4"), 2); }));
  ["five-band-1", "five-band-2", "five-band-3", "five-multiplier", "five-tolerance"].forEach((id) => $(id).addEventListener("change", () => { if (!$("five-calculator").hidden) renderResistorDiagram(currentDiagramBands("5"), 3); }));

  $("camera-button").addEventListener("click", (event) => {
    event.stopPropagation();
    const mobileDevice = /Android|iPhone|iPad|iPod/i.test(navigator.userAgent) || window.matchMedia("(pointer: coarse)").matches;
    if (mobileDevice) cameraInput.setAttribute("capture", "environment");
    else cameraInput.removeAttribute("capture");
    cameraInput.click();
  });
  $("close-camera").addEventListener("click", () => { stopCamera(); dropZone.hidden = false; });
  $("capture-button").addEventListener("click", () => {
    if (!cameraVideo.videoWidth) return showToast("A câmera ainda não está pronta.");
    const canvas = document.createElement("canvas"); canvas.width = cameraVideo.videoWidth; canvas.height = cameraVideo.videoHeight;
    canvas.getContext("2d").drawImage(cameraVideo, 0, 0); canvas.toBlob((blob) => { stopCamera(); loadFile(new File([blob], "foto-da-camera.jpg", { type: "image/jpeg" })); }, "image/jpeg", .94);
  });
  function stopCamera() { if (state.cameraStream) state.cameraStream.getTracks().forEach((track) => track.stop()); state.cameraStream = null; cameraVideo.srcObject = null; cameraPanel.hidden = true; }

  function formatOhms(value) {
    if (value == null || !Number.isFinite(Number(value))) return "Não identificado";
    value = Number(value);
    if (value >= 1000000) return `${(value / 1000000).toFixed(value % 1000000 ? 2 : 0).replace(".", ",")} MΩ`;
    if (value >= 1000) return `${(value / 1000).toFixed(value % 1000 ? 2 : 0).replace(".", ",")} kΩ`;
    return `${value} Ω`;
  }

  function normalizeResult(result, index, scaleX = 1, scaleY = 1) {
    const bbox = result.bbox || [result.x, result.y, result.x + result.w, result.y + result.h];
    const bands = (result.bands || []).map((band) => typeof band === "string" ? band : band.color).filter(Boolean);
    const value = result.value_ohms ?? result.value;
    return {
      id: result.id || index + 1, x: bbox[0] * scaleX, y: bbox[1] * scaleY, w: (bbox[2] - bbox[0]) * scaleX, h: (bbox[3] - bbox[1]) * scaleY, value: typeof value === "number" ? value : null,
      displayValue: result.value && typeof result.value === "string" ? result.value : formatOhms(value), bands, labelsText: result.labelsText || bands.join(" · ") || "faixas não lidas",
      confidence: result.confidence >= .78 || result.confidence === "alta" ? "alta" : result.confidence >= .45 || result.confidence === "média" ? "média" : "baixa",
      tolerancePct: typeof result.tolerance_pct === "number" ? result.tolerance_pct : null,
      tolerance: result.tolerance_pct != null ? `±${String(result.tolerance_pct).replace(".", ",")} %` : "tolerância não lida"
    };
  }

  async function analyzeImage() {
    if (!state.file || !state.image) return showToast("Escolha uma imagem antes de analisar.");
    const requestId = ++state.requestId;
    state.abortController?.abort(); state.abortController = new AbortController();
    $("analyze-button").disabled = true; previewStatusText.textContent = "Analisando…"; analysisSpinner.hidden = false;
    const body = new FormData(); body.append("image", state.file, state.file.name || "image.jpg");
    try {
      const response = await fetch("/api/analyze", { method: "POST", body, signal: state.abortController.signal, headers: { Accept: "application/json" }, cache: "no-store" });
      const payload = await response.json().catch(() => ({}));
      if (requestId !== state.requestId) return;
      if (!response.ok || !payload.ok) throw new Error(payload.error || "O servidor não conseguiu analisar a imagem.");
      const analysisWidth = payload.analysis_size?.[0] || state.image.naturalWidth;
      const analysisHeight = payload.analysis_size?.[1] || state.image.naturalHeight;
      const scaleX = state.image.naturalWidth / analysisWidth;
      const scaleY = state.image.naturalHeight / analysisHeight;
      state.analysisSize = [analysisWidth, analysisHeight];
      state.results = (payload.results || []).map((result, index) => normalizeResult(result, index, scaleX, scaleY));
      drawOverlay(); renderResults();
      previewStatusText.textContent = `${state.results.length} componente${state.results.length === 1 ? "" : "s"} encontrado${state.results.length === 1 ? "" : "s"}`; analysisSpinner.hidden = true;
    } catch (error) {
      if (error.name !== "AbortError") { state.results = []; resultsPanel.hidden = true; previewStatusText.textContent = "Falha na análise"; analysisSpinner.hidden = true; showToast(error.message || "Falha na análise."); }
    } finally {
      if (requestId === state.requestId) $("analyze-button").disabled = false;
    }
  }

  function drawOverlay() {
    if (!state.image) return;
    const imageRect = imagePreview.getBoundingClientRect(), frameRect = imagePreview.parentElement.getBoundingClientRect(), naturalW = state.image.naturalWidth, naturalH = state.image.naturalHeight;
    overlayCanvas.width = naturalW; overlayCanvas.height = naturalH; overlayCanvas.style.inset = "auto"; overlayCanvas.style.left = `${imageRect.left - frameRect.left}px`; overlayCanvas.style.top = `${imageRect.top - frameRect.top}px`; overlayCanvas.style.width = `${imageRect.width}px`; overlayCanvas.style.height = `${imageRect.height}px`;
    const ctx = overlayCanvas.getContext("2d"); ctx.clearRect(0, 0, naturalW, naturalH); ctx.lineWidth = Math.max(4, naturalW / 450); ctx.font = `bold ${Math.max(18, naturalW / 45)}px system-ui`;
    state.results.forEach((result, index) => { ctx.strokeStyle = result.value != null ? "#48d69b" : "#f1a24b"; ctx.fillStyle = ctx.strokeStyle; ctx.strokeRect(result.x, result.y, result.w, result.h); ctx.fillRect(result.x, Math.max(0, result.y - naturalW / 22), naturalW / 17, naturalW / 22); ctx.fillStyle = "#17251f"; ctx.fillText(String(index + 1), result.x + naturalW / 180, Math.max(naturalW / 70, result.y - naturalW / 62)); });
  }

  function renderResults() {
    resultsPanel.hidden = false;
    const readable = state.results.filter((result) => result.value != null), counts = new Map(); readable.forEach((result) => counts.set(result.value, (counts.get(result.value) || 0) + 1));
    const dominant = [...counts.entries()].sort((a, b) => b[1] - a[1])[0]; $("count-value").textContent = state.results.length; $("dominant-value").textContent = dominant ? formatOhms(dominant[0]) : "—"; $("dominant-detail").textContent = dominant ? `${dominant[1]} de ${state.results.length} leituras` : "nenhuma leitura"; $("read-rate").textContent = `${state.results.length ? Math.round(readable.length / state.results.length * 100) : 0}%`;
    const high = state.results.filter((result) => result.confidence === "alta").length; $("confidence-badge").textContent = high === state.results.length && state.results.length ? "confiança alta" : readable.length ? "confiança mista" : "sem leitura";
    $("result-list").innerHTML = state.results.map((result, index) => `<li><span>#${index + 1}</span><span class="reading"><strong>${escapeHtml(result.displayValue)}</strong><small>${escapeHtml(result.labelsText)}${result.value != null ? ` · ${escapeHtml(result.tolerance)}` : ""}</small></span><span class="confidence-${result.confidence === "alta" ? "high" : result.confidence === "média" ? "medium" : "low"}">${result.confidence}</span></li>`).join("");
    $("result-list").innerHTML = state.results.map((result, index) => {
      const confidenceClass = result.confidence === "alta" ? "high" : result.confidence === "média" ? "medium" : "low";
      const feedbackAction = result.feedbackSubmitted
        ? '<small class="correction-queued">Enviado para validação humana</small>'
        : '<button class="correction-toggle" type="button" data-correction-toggle>Informar valor correto</button>';
      return '<li><span>#' + (index + 1) + '</span><span class="reading"><strong>' + escapeHtml(result.displayValue) +
        '</strong><small>' + escapeHtml(result.labelsText) + (result.value != null ? ' · ' + escapeHtml(result.tolerance) : '') +
        '</small>' + feedbackAction + '</span><span class="confidence-' + confidenceClass + '">' + result.confidence +
        '</span><form class="correction-form" data-correction-form="' + index + '" hidden><label>Qual é o valor correto?' +
        '<input name="correctedValue" type="text" inputmode="decimal" autocomplete="off" maxlength="32" placeholder="Ex.: 4,7 kΩ" required>' +
        '</label><div class="correction-actions"><button class="button button-primary" type="submit">Enviar para revisão</button>' +
        '<button class="button button-secondary" type="button" data-correction-cancel>Cancelar</button></div>' +
        '<small>O recorte vai para uma fila de revisão humana e não altera o modelo automaticamente.</small></form></li>';
    }).join("");
    setTimeout(drawOverlay, 0); resultsPanel.scrollIntoView({ behavior: "smooth", block: "start" });
  }

  function parseOhmsInput(text) {
    const clean = String(text).trim().replace(/\s/g, "").replace(/Ω|ohms?/gi, "").replace(",", ".");
    const match = clean.match(/^(\d+(?:\.\d+)?)([mMkKgG]?)$/);
    if (!match) return null;
    const suffix = match[2];
    const multiplier = suffix === "m" ? .001 : suffix.toLowerCase() === "k" ? 1e3 : suffix === "M" ? 1e6 : suffix.toLowerCase() === "g" ? 1e9 : 1;
    const value = Number(match[1]) * multiplier;
    return Number.isFinite(value) && value > 0 ? value : null;
  }
  function resistorCropDataUrl(result) {
    if (!state.image || result.w <= 0 || result.h <= 0) return null;
    const paddingX = Math.max(8, result.w * .22), paddingY = Math.max(8, result.h * .35);
    const left = Math.max(0, Math.floor(result.x - paddingX)), top = Math.max(0, Math.floor(result.y - paddingY));
    const right = Math.min(state.image.naturalWidth, Math.ceil(result.x + result.w + paddingX));
    const bottom = Math.min(state.image.naturalHeight, Math.ceil(result.y + result.h + paddingY));
    const width = right - left, height = bottom - top;
    if (width < 12 || height < 12) return null;
    const scale = Math.min(1, 1200 / Math.max(width, height));
    const canvas = document.createElement("canvas");
    canvas.width = Math.max(1, Math.round(width * scale)); canvas.height = Math.max(1, Math.round(height * scale));
    const context = canvas.getContext("2d");
    if (!context) return null;
    context.drawImage(state.image, left, top, width, height, 0, 0, canvas.width, canvas.height);
    return canvas.toDataURL("image/jpeg", .9);
  }
  async function submitCorrection(index, form) {
    const result = state.results[index];
    const correctedOhms = parseOhmsInput(form.elements.correctedValue.value);
    if (!result || correctedOhms == null) return showToast("Informe um valor válido, como 4,7 kΩ.");
    const cropDataUrl = resistorCropDataUrl(result);
    if (!cropDataUrl) return showToast("Não consegui recortar este resistor. Tente analisar a imagem novamente.");
    const submitButton = form.querySelector('button[type="submit"]');
    submitButton.disabled = true;
    try {
      const response = await fetch("/api/feedback", {
        method: "POST",
        headers: { "Content-Type": "application/json", Accept: "application/json" },
        body: JSON.stringify({
          crop_data_url: cropDataUrl,
          detected_ohms: result.value,
          corrected_ohms: correctedOhms,
          tolerance_pct: result.tolerancePct,
          bands: result.bands,
          confidence: result.confidence
        }),
        cache: "no-store"
      });
      const payload = await response.json().catch(() => ({}));
      if (!response.ok || !payload.ok) throw new Error(payload.error || "Não consegui enviar a correção.");
      result.feedbackSubmitted = true;
      renderResults();
      showToast("Correção enviada. Ela só entrará no conjunto após validação humana.");
    } catch (error) {
      showToast(error.message || "Não consegui enviar a correção.");
      submitButton.disabled = false;
    }
  }
  function escapeHtml(value) { return String(value).replace(/[&<>"']/g, (char) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[char])); }
})();
