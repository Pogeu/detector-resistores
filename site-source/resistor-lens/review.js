(() => {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const tokenKey = "resistor-review-token";
  const loginPanel = $("review-login");
  const reviewPanel = $("review-panel");
  const queue = $("review-queue");
  const loginStatus = $("login-status");
  const queueStatus = $("queue-status");
  let token = "";
  let currentStatus = "pending";
  let objectUrls = [];

  function authHeaders(extra = {}) {
    return { ...extra, Authorization: "Bearer " + token };
  }
  function setStatus(target, message, isError = false) {
    target.textContent = message;
    target.classList.toggle("is-error", isError);
  }
  function formatOhms(value) {
    value = Number(value);
    if (!Number.isFinite(value)) return "—";
    if (value >= 1e6) return (value / 1e6).toLocaleString("pt-BR", { maximumFractionDigits: 3 }) + " MΩ";
    if (value >= 1e3) return (value / 1e3).toLocaleString("pt-BR", { maximumFractionDigits: 3 }) + " kΩ";
    return value.toLocaleString("pt-BR", { maximumFractionDigits: 3 }) + " Ω";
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
  function escapeHtml(value) {
    return String(value).replace(/[&<>"']/g, (char) => ({
      "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
    }[char]));
  }
  async function responseJson(response) {
    const payload = await response.json().catch(() => ({}));
    if (!response.ok || !payload.ok) throw new Error(payload.error || "Não foi possível acessar a fila.");
    return payload;
  }
  async function openReviewPanel(candidate) {
    token = candidate;
    const response = await fetch("/api/review/submissions?status=pending", {
      headers: authHeaders({ Accept: "application/json" }),
      cache: "no-store"
    });
    await responseJson(response);
    sessionStorage.setItem(tokenKey, token);
    loginPanel.hidden = true;
    reviewPanel.hidden = false;
    await loadQueue();
  }
  async function loadQueue() {
    setStatus(queueStatus, "Carregando fila…");
    const response = await fetch("/api/review/submissions?status=" + encodeURIComponent(currentStatus), {
      headers: authHeaders({ Accept: "application/json" }),
      cache: "no-store"
    });
    const payload = await responseJson(response);
    for (const url of objectUrls) URL.revokeObjectURL(url);
    objectUrls = [];
    if (!payload.submissions.length) {
      queue.innerHTML = '<div class="review-empty">Nenhuma correção ' + (currentStatus === "pending" ? "pendente" : currentStatus === "approved" ? "aprovada" : "rejeitada") + '.</div>';
    } else {
      queue.innerHTML = payload.submissions.map((item) => {
        const predicted = item.detected_ohms == null ? "Sem leitura" : formatOhms(item.detected_ohms);
        const tolerance = item.tolerance_pct == null ? "Não lida" : "±" + String(item.tolerance_pct).replace(".", ",") + "%";
        const bands = Array.isArray(item.bands) && item.bands.length ? item.bands.join(" · ") : "faixas não lidas";
        const actions = currentStatus === "pending"
          ? '<div class="review-card-actions"><button class="button button-primary" type="button" data-decision="approved" data-id="' + escapeHtml(item.id) + '">Aprovar para dataset</button><button class="button button-secondary" type="button" data-decision="rejected" data-id="' + escapeHtml(item.id) + '">Rejeitar</button></div>'
          : "";
        const valueInput = currentStatus === "pending"
          ? '<label>Valor validado<input data-value-for="' + escapeHtml(item.id) + '" type="text" inputmode="decimal" value="' + escapeHtml(formatOhms(item.corrected_ohms)) + '" required></label>'
          : '<p><strong>Valor validado:</strong> ' + escapeHtml(formatOhms(item.corrected_ohms)) + '</p>';
        return '<article class="review-card"><img alt="Recorte do resistor" data-crop-id="' + escapeHtml(item.id) + '">' +
          '<div><h2>Correção ' + escapeHtml(item.id.slice(0, 8)) + '</h2>' +
          '<p><strong>Leitura do modelo:</strong> ' + escapeHtml(predicted) + '</p>' +
          '<p><strong>Valor informado:</strong> ' + escapeHtml(formatOhms(item.corrected_ohms)) + '</p>' +
          '<p><strong>Faixas:</strong> ' + escapeHtml(bands) + ' · confiança ' + escapeHtml(item.confidence || "—") + '</p>' +
          '<p><strong>Tolerância lida:</strong> ' + escapeHtml(tolerance) + '</p>' +
          valueInput + actions + '</div></article>';
      }).join("");
      for (const image of queue.querySelectorAll("img[data-crop-id]")) {
        loadCrop(image, image.dataset.cropId);
      }
    }
    setStatus(queueStatus, payload.submissions.length + " item(ns) nesta fila.");
  }
  async function loadCrop(image, id) {
    try {
      const response = await fetch("/api/review/submissions/" + encodeURIComponent(id) + "/crop", {
        headers: authHeaders(),
        cache: "no-store"
      });
      if (!response.ok) throw new Error();
      const url = URL.createObjectURL(await response.blob());
      objectUrls.push(url);
      image.src = url;
    } catch {
      image.alt = "Não foi possível carregar o recorte";
    }
  }
  async function decide(id, decision, button) {
    let correctedOhms;
    if (decision === "approved") {
      const input = queue.querySelector('[data-value-for="' + CSS.escape(id) + '"]');
      correctedOhms = parseOhmsInput(input?.value || "");
      if (correctedOhms == null) {
        setStatus(queueStatus, "Informe um valor válido, como 4,7 kΩ.", true);
        input?.focus();
        return;
      }
    }
    button.disabled = true;
    try {
      const response = await fetch("/api/review/submissions/" + encodeURIComponent(id) + "/decision", {
        method: "POST",
        headers: authHeaders({ "Content-Type": "application/json", Accept: "application/json" }),
        body: JSON.stringify({ decision, corrected_ohms: correctedOhms }),
        cache: "no-store"
      });
      await responseJson(response);
      await loadQueue();
    } catch (error) {
      setStatus(queueStatus, error.message || "Não foi possível salvar a revisão.", true);
      button.disabled = false;
    }
  }
  $("login-form").addEventListener("submit", async (event) => {
    event.preventDefault();
    const candidate = $("review-token").value.trim();
    if (!candidate) return;
    setStatus(loginStatus, "Verificando acesso…");
    try {
      await openReviewPanel(candidate);
      $("review-token").value = "";
    } catch (error) {
      token = "";
      sessionStorage.removeItem(tokenKey);
      setStatus(loginStatus, error.message || "Token inválido.", true);
    }
  });
  $("review-panel").addEventListener("click", async (event) => {
    const filter = event.target.closest("[data-status]");
    if (filter) {
      currentStatus = filter.dataset.status;
      for (const button of reviewPanel.querySelectorAll("[data-status]")) {
        button.setAttribute("aria-pressed", String(button === filter));
      }
      await loadQueue();
      return;
    }
    const decisionButton = event.target.closest("[data-decision]");
    if (decisionButton) await decide(decisionButton.dataset.id, decisionButton.dataset.decision, decisionButton);
  });
  $("export-button").addEventListener("click", async () => {
    try {
      const response = await fetch("/api/review/export", { headers: authHeaders(), cache: "no-store" });
      if (!response.ok) throw new Error("Não foi possível gerar o pacote de aprovados.");
      const url = URL.createObjectURL(await response.blob());
      const link = document.createElement("a");
      link.href = url;
      link.download = "resistor-corrections-approved.zip";
      link.click();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    } catch (error) {
      setStatus(queueStatus, error.message || "Falha ao baixar o dataset.", true);
    }
  });
  $("logout-button").addEventListener("click", () => {
    token = "";
    sessionStorage.removeItem(tokenKey);
    loginPanel.hidden = false;
    reviewPanel.hidden = true;
    setStatus(loginStatus, "Sessão encerrada.");
  });
  const savedToken = sessionStorage.getItem(tokenKey);
  if (savedToken) {
    openReviewPanel(savedToken).catch(() => {
      sessionStorage.removeItem(tokenKey);
      token = "";
    });
  }
})();
