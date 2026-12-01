const trainInput = document.getElementById("trainFile");
const trainDrop = document.getElementById("trainDrop");
const trainFileLabel = document.getElementById("trainFileLabel");
const trainBtn = document.getElementById("trainBtn");
const trainStatus = document.getElementById("trainStatus");

const testInput = document.getElementById("testFile");
const testDrop = document.getElementById("testDrop");
const testFileLabel = document.getElementById("testFileLabel");
const detectBtn = document.getElementById("detectBtn");
const detectStatus = document.getElementById("detectStatus");
const detectStep = document.getElementById("detectStep");
const metricsBlock = document.getElementById("metricsBlock");

const emptyState = document.getElementById("emptyState");
const results = document.getElementById("results");
const alertsBody = document.getElementById("alertsBody");

function setStatus(el, msg, kind) {
  el.textContent = msg || "";
  el.className = "status-line" + (kind ? " " + kind : "");
}

function wireFileInput(input, drop, label, enableBtn) {
  input.addEventListener("change", () => {
    if (input.files.length > 0) {
      label.textContent = input.files[0].name;
      drop.classList.add("has-file");
      enableBtn();
    }
  });
}

wireFileInput(trainInput, trainDrop, trainFileLabel, () => { trainBtn.disabled = false; });
wireFileInput(testInput, testDrop, testFileLabel, () => { detectBtn.disabled = false; });

trainBtn.addEventListener("click", async () => {
  if (!trainInput.files.length) return;
  trainBtn.disabled = true;
  setStatus(trainStatus, "Training model — this can take a moment…");

  const formData = new FormData();
  formData.append("train_file", trainInput.files[0]);

  try {
    const res = await fetch("/api/train", { method: "POST", body: formData });
    const data = await res.json();

    if (!res.ok) {
      setStatus(trainStatus, data.error || "Training failed.", "error");
      trainBtn.disabled = false;
      return;
    }

    setStatus(trainStatus, "Model trained.", "ok");
    renderMetrics(data.metrics);
    detectStep.hidden = false;
    trainBtn.disabled = false;
  } catch (err) {
    setStatus(trainStatus, "Could not reach the server: " + err.message, "error");
    trainBtn.disabled = false;
  }
});

detectBtn.addEventListener("click", async () => {
  if (!testInput.files.length) return;
  detectBtn.disabled = true;
  setStatus(detectStatus, "Scoring transactions…");

  const formData = new FormData();
  formData.append("test_file", testInput.files[0]);

  try {
    const res = await fetch("/api/detect", { method: "POST", body: formData });
    const data = await res.json();

    if (!res.ok) {
      setStatus(detectStatus, data.error || "Detection failed.", "error");
      detectBtn.disabled = false;
      return;
    }

    setStatus(detectStatus, "Done.", "ok");
    renderResults(data);
    detectBtn.disabled = false;
  } catch (err) {
    setStatus(detectStatus, "Could not reach the server: " + err.message, "error");
    detectBtn.disabled = false;
  }
});

function renderMetrics(metrics) {
  metricsBlock.hidden = false;
  document.getElementById("mRows").textContent = metrics.n_rows.toLocaleString();
  document.getElementById("mFraud").textContent = metrics.n_fraud.toLocaleString();

  const fraudReport = metrics.report["1"] || {};
  document.getElementById("mPrecision").textContent = fraudReport.precision != null ? fraudReport.precision.toFixed(3) : "—";
  document.getElementById("mRecall").textContent = fraudReport.recall != null ? fraudReport.recall.toFixed(3) : "—";
  document.getElementById("mF1").textContent = fraudReport["f1-score"] != null ? fraudReport["f1-score"].toFixed(3) : "—";
  document.getElementById("mAuc").textContent = metrics.roc_auc != null ? metrics.roc_auc.toFixed(3) : "—";
}

function renderResults(data) {
  emptyState.hidden = true;
  results.hidden = false;

  document.getElementById("hTotal").textContent = data.total_scored.toLocaleString();
  document.getElementById("hAlerts").textContent = data.total_alerts.toLocaleString();
  document.getElementById("downloadLink").href = data.download_url;

  alertsBody.innerHTML = "";
  data.alerts.forEach(row => {
    const tr = document.createElement("tr");

    const riskPct = Math.min(100, Math.round((row.final_risk_score || 0) * 100));
    const ruleList = Array.isArray(row.triggered_rules) ? row.triggered_rules : [];

    tr.innerHTML = `
      <td class="txn-id">${(row.trans_num || "").slice(0, 12)}</td>
      <td>${formatAmount(row.amt)}</td>
      <td>${row.category || "—"}</td>
      <td>
        <div class="risk-cell">
          <div class="risk-bar"><div class="risk-bar-fill" style="width:${riskPct}%"></div></div>
          <span class="risk-value">${riskPct}%</span>
        </div>
      </td>
      <td>
        <div class="rule-tags">
          ${ruleList.map(r => `<span class="rule-tag">${r.replace(/_/g, " ")}</span>`).join("")}
        </div>
      </td>
    `;
    alertsBody.appendChild(tr);
  });
}

function formatAmount(v) {
  if (v == null) return "—";
  return "₦" + Number(v).toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 });
}
