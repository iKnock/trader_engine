const SECTION_META = {
  backtest: {
    title: "Backtest & Benchmark Lab",
    subtitle: "Evaluate rule-based, ML, and meta-labeled strategies through the centralized BacktestEngine."
  },
  eda: {
    title: "SQL Data Quality & Exploratory Analysis",
    subtitle: "Inspect OHLCV integrity, missing candle gaps, return outliers, and UTC hourly volatility via SQL."
  },
  mlops: {
    title: "ML Tuning, Model Registry & Drift Monitor",
    subtitle: "Run purged walk-forward hyperparameter & threshold sweeps, version models, and monitor PSI drift."
  },
  agents: {
    title: "2-Agent Research & Risk Analyst",
    subtitle: "DataAnalystAgent and RiskReviewerAgent audit KPIs, SQL EDA, drift, and past reports into an executive memo."
  },
  execution: {
    title: "Execution & Risk Control Center",
    subtitle: "Paper-first execution with SQLite audit trail, emergency kill switch, and multi-gate real-money protection."
  }
};

const PALETTE = ["#0f766e", "#2563eb", "#d97706", "#dc2626", "#059669", "#475569", "#0284c7"];
let killSwitchActive = false;

function toast(msg) {
  const el = document.getElementById("toast");
  el.textContent = msg;
  el.classList.add("show");
  clearTimeout(window.__toastTimer);
  window.__toastTimer = setTimeout(() => el.classList.remove("show"), 3200);
}

async function apiJson(url, options = {}) {
  const resp = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...options
  });
  const data = await resp.json().catch(() => ({}));
  if (!resp.ok) {
    throw new Error(data.detail || `HTTP ${resp.status}`);
  }
  return data;
}

function fmtPct(v) {
  if (v === null || v === undefined) return "—";
  return `${(v * 100).toFixed(2)}%`;
}

function fmtNum(v, digits = 3) {
  if (v === null || v === undefined) return "—";
  return Number(v).toFixed(digits);
}

function getGlobalDataParams() {
  const csvVal = document.getElementById("global-csv").value;
  return {
    source: document.getElementById("global-source").value,
    csv_path: csvVal || null,
    timeframe: document.getElementById("global-timeframe").value
  };
}

function setupNavigation() {
  document.querySelectorAll(".nav-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.section;
      document.querySelectorAll(".nav-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      document.querySelectorAll(".section").forEach((s) => s.classList.remove("active"));
      document.getElementById(`section-${target}`).classList.add("active");
      document.getElementById("page-title").textContent = SECTION_META[target].title;
      document.getElementById("page-subtitle").textContent = SECTION_META[target].subtitle;
      if (target === "mlops") loadRegistry();
      if (target === "execution") loadExecutionState();
    });
  });
}

function updateSafetyBadges(safety) {
  killSwitchActive = !!safety.kill_switch_active;
  const ks = document.getElementById("sb-kill-status");
  ks.textContent = killSwitchActive ? "ACTIVE" : "OFF";
  ks.className = `badge ${killSwitchActive ? "badge-bad" : "badge-ok"}`;

  const live = document.getElementById("sb-live-status");
  live.textContent = safety.live_env_armed ? "ARMED" : "LOCKED";
  live.className = `badge ${safety.live_env_armed ? "badge-warn" : "badge-neutral"}`;

  const keys = document.getElementById("sb-keys-status");
  keys.textContent = safety.exchange_keys_configured ? "SET" : "UNSET";
  keys.className = `badge ${safety.exchange_keys_configured ? "badge-ok" : "badge-neutral"}`;

  const btn = document.getElementById("btn-toggle-kill");
  if (btn) {
    btn.textContent = killSwitchActive ? "Deactivate Kill Switch" : "Activate Kill Switch";
    btn.className = `btn ${killSwitchActive ? "btn-secondary" : "btn-danger"}`;
  }
}

async function initMeta() {
  try {
    const meta = await apiJson("/api/meta");
    const csvSelect = document.getElementById("global-csv");
    csvSelect.innerHTML = "";
    meta.csv_files.forEach((f) => {
      const opt = document.createElement("option");
      opt.value = f.path;
      opt.textContent = `${f.exchange}/${f.name}`;
      if (f.name.includes("BTC_euro_15")) opt.selected = true;
      csvSelect.appendChild(opt);
    });

    const stratWrap = document.getElementById("bt-strategies");
    stratWrap.innerHTML = "";
    meta.strategies.forEach((s) => {
      const lbl = document.createElement("label");
      lbl.className = "checkbox-item";
      lbl.innerHTML = `<input type="checkbox" value="${s}" checked /> ${s}`;
      stratWrap.appendChild(lbl);
    });

    updateSafetyBadges(meta.safety);
  } catch (err) {
    toast(`Failed to load metadata: ${err.message}`);
  }
}

function drawLineChart(canvasId, seriesMap, legendId) {
  const canvas = document.getElementById(canvasId);
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  canvas.width = Math.max(300, rect.width * dpr);
  canvas.height = Math.max(200, rect.height * dpr);
  const ctx = canvas.getContext("2d");
  ctx.scale(dpr, dpr);

  const w = rect.width;
  const h = rect.height;
  const pad = { top: 16, right: 16, bottom: 26, left: 54 };
  ctx.clearRect(0, 0, w, h);

  const names = Object.keys(seriesMap);
  const allVals = names.flatMap((k) => seriesMap[k]);
  if (!allVals.length) return;

  let minV = Math.min(...allVals);
  let maxV = Math.max(...allVals);
  if (minV === maxV) { minV -= 0.01; maxV += 0.01; }

  const plotW = w - pad.left - pad.right;
  const plotH = h - pad.top - pad.bottom;

  // Horizontal grid lines + y labels
  ctx.strokeStyle = "#e5e9f0";
  ctx.fillStyle = "#64748b";
  ctx.font = "11px JetBrains Mono, monospace";
  ctx.lineWidth = 1;
  for (let g = 0; g <= 4; g++) {
    const frac = g / 4;
    const y = pad.top + frac * plotH;
    const val = maxV - frac * (maxV - minV);
    ctx.beginPath();
    ctx.moveTo(pad.left, y);
    ctx.lineTo(w - pad.right, y);
    ctx.stroke();
    ctx.fillText(val.toFixed(3), 6, y + 4);
  }

  const legendEl = document.getElementById(legendId);
  legendEl.innerHTML = "";

  names.forEach((name, idx) => {
    const vals = seriesMap[name];
    const color = name === "buy_and_hold" ? "#64748b" : PALETTE[idx % PALETTE.length];
    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = name === "buy_and_hold" ? 1.6 : 2.0;
    if (name === "buy_and_hold") ctx.setLineDash([5, 4]);
    ctx.beginPath();
    vals.forEach((v, i) => {
      const x = pad.left + (i / Math.max(1, vals.length - 1)) * plotW;
      const y = pad.top + ((maxV - v) / (maxV - minV)) * plotH;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
    ctx.restore();

    const item = document.createElement("span");
    item.className = "legend-item";
    item.innerHTML = `<span class="legend-swatch" style="background:${color}"></span>${name}`;
    legendEl.appendChild(item);
  });
}

function drawBarChart(canvasId, items, labelKey, valueKey) {
  const canvas = document.getElementById(canvasId);
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  canvas.width = Math.max(300, rect.width * dpr);
  canvas.height = Math.max(200, rect.height * dpr);
  const ctx = canvas.getContext("2d");
  ctx.scale(dpr, dpr);

  const w = rect.width;
  const h = rect.height;
  const pad = { top: 16, right: 12, bottom: 26, left: 48 };
  ctx.clearRect(0, 0, w, h);
  if (!items.length) return;

  const vals = items.map((d) => Number(d[valueKey] || 0));
  const maxV = Math.max(...vals, 1e-6);
  const plotW = w - pad.left - pad.right;
  const plotH = h - pad.top - pad.bottom;
  const barW = Math.max(4, plotW / items.length - 4);

  ctx.fillStyle = "#64748b";
  ctx.font = "10.5px JetBrains Mono, monospace";
  ctx.fillText(`${(maxV * 100).toFixed(2)}%`, 4, pad.top + 8);
  ctx.fillText("0.00%", 4, h - pad.bottom);

  items.forEach((d, i) => {
    const val = Number(d[valueKey] || 0);
    const barH = (val / maxV) * plotH;
    const x = pad.left + i * (plotW / items.length) + 2;
    const y = pad.top + (plotH - barH);
    ctx.fillStyle = "#0f766e";
    ctx.fillRect(x, y, barW, barH);
    if (i % 3 === 0) {
      ctx.fillStyle = "#64748b";
      ctx.fillText(String(d[labelKey]), x, h - 8);
    }
  });
}

async function runBacktest() {
  const btn = document.getElementById("btn-run-backtest");
  btn.disabled = true;
  btn.textContent = "Running...";
  try {
    const selected = Array.from(document.querySelectorAll("#bt-strategies input:checked")).map((i) => i.value);
    const payload = {
      ...getGlobalDataParams(),
      strategies: selected.length ? selected : ["all"],
      fee_bps: Number(document.getElementById("bt-fee").value),
      slippage_bps: Number(document.getElementById("bt-slippage").value),
      rf: Number(document.getElementById("bt-rf").value),
      asset_class: document.getElementById("bt-asset-class").value
    };
    const data = await apiJson("/api/backtest", { method: "POST", body: JSON.stringify(payload) });

    drawLineChart("equity-canvas", data.equity_curves, "equity-legend");
    document.getElementById("bt-latest-sig").textContent = data.latest_renko_macd_signal;

    const kpis = data.kpi_summary;
    const bh = kpis.buy_and_hold || {};
    document.getElementById("bt-bh-ret").textContent = fmtPct(bh.total_return);

    const nonBh = Object.entries(kpis).filter(([k]) => k !== "buy_and_hold");
    if (nonBh.length) {
      nonBh.sort((a, b) => (b[1].sharpe ?? -999) - (a[1].sharpe ?? -999));
      document.getElementById("bt-top-name").textContent = nonBh[0][0];
      document.getElementById("bt-top-sharpe").textContent = fmtNum(nonBh[0][1].sharpe, 2);
    }

    const tbody = document.getElementById("bt-kpi-body");
    tbody.innerHTML = "";
    Object.entries(kpis).forEach(([name, m]) => {
      const tr = document.createElement("tr");
      const retCls = (m.total_return || 0) >= 0 ? "pos" : "neg";
      tr.innerHTML = `
        <td><strong>${name}</strong></td>
        <td class="num ${retCls}">${fmtPct(m.total_return)}</td>
        <td class="num">${fmtPct(m.cagr)}</td>
        <td class="num">${fmtPct(m.volatility)}</td>
        <td class="num">${fmtNum(m.sharpe, 2)}</td>
        <td class="num">${fmtNum(m.sortino, 2)}</td>
        <td class="num neg">${fmtPct(m.max_dd)}</td>
        <td class="num">${fmtPct(m.win_rate)}</td>
        <td class="num">${fmtNum(m.profit_factor, 2)}</td>
        <td class="num">${fmtPct(m.exposure_pct)}</td>
        <td class="num">${m.trades ?? 0}</td>
      `;
      tbody.appendChild(tr);
    });
    toast("Backtest completed.");
  } catch (err) {
    toast(`Backtest error: ${err.message}`);
  } finally {
    btn.disabled = false;
    btn.textContent = "Run Backtest";
  }
}

async function runEDA() {
  const btn = document.getElementById("btn-run-eda");
  btn.disabled = true;
  try {
    const payload = {
      ...getGlobalDataParams(),
      outlier_threshold: Number(document.getElementById("eda-outlier").value)
    };
    const data = await apiJson("/api/eda", { method: "POST", body: JSON.stringify(payload) });
    document.getElementById("eda-rows").textContent = data.summary.row_count;
    document.getElementById("eda-dups").textContent = data.summary.duplicate_timestamps;
    const dq = data.data_quality;
    document.getElementById("eda-anom").textContent = dq.high_below_low + dq.non_positive_prices + dq.negative_volume;
    document.getElementById("eda-gaps").textContent = dq.missing_candle_gaps;
    document.getElementById("eda-outliers").textContent = data.return_outliers.length;

    drawBarChart("eda-hourly-canvas", data.hourly_profile_utc, "hour_utc", "avg_range_pct");

    const tbody = document.getElementById("eda-events-body");
    tbody.innerHTML = "";
    const rows = [
      ...data.return_outliers.map((o) => ({ ts: o.ts_utc, type: "Return Outlier", val: fmtPct(o.bar_ret) })),
      ...dq.top_gaps.map((g) => ({ ts: `${g.from_utc} -> ${g.to_utc}`, type: "Missing Gap", val: `${g.gap_minutes}m` }))
    ];
    if (!rows.length) {
      tbody.innerHTML = `<tr><td colspan="3" style="color: var(--positive);">No gaps or outliers detected.</td></tr>`;
    } else {
      rows.forEach((r) => {
        const tr = document.createElement("tr");
        tr.innerHTML = `<td>${r.ts}</td><td><span class="badge badge-warn">${r.type}</span></td><td class="num">${r.val}</td>`;
        tbody.appendChild(tr);
      });
    }
    toast("SQL EDA audit completed.");
  } catch (err) {
    toast(`EDA error: ${err.message}`);
  } finally {
    btn.disabled = false;
  }
}

async function runTuning() {
  const btn = document.getElementById("btn-run-tune");
  btn.disabled = true;
  btn.textContent = "Tuning...";
  try {
    const models = document.getElementById("tune-models").value.split(",").map((s) => s.trim()).filter(Boolean);
    const thresholds = document.getElementById("tune-thresholds").value.split(",").map((s) => Number(s.trim())).filter((n) => !Number.isNaN(n));
    const payload = {
      ...getGlobalDataParams(),
      primary_strategy: document.getElementById("tune-primary").value,
      model_types: models,
      thresholds,
      register_best: document.getElementById("tune-register").checked
    };
    const data = await apiJson("/api/tune", { method: "POST", body: JSON.stringify(payload) });
    const tbody = document.getElementById("tune-body");
    tbody.innerHTML = "";
    data.leaderboard.forEach((r, idx) => {
      const tr = document.createElement("tr");
      tr.innerHTML = `
        <td>${idx === 0 ? "<strong>" + r.model_type + " (Best)</strong>" : r.model_type}</td>
        <td class="num">${fmtNum(r.prob_threshold, 2)}</td>
        <td class="num">${fmtNum(r.roc_auc, 3)}</td>
        <td class="num">${fmtNum(r.precision, 3)}</td>
        <td class="num">${fmtNum(r.recall, 3)}</td>
        <td class="num">${fmtNum(r.f1, 3)}</td>
        <td class="num">${fmtNum(r.sharpe, 2)}</td>
        <td class="num neg">${fmtPct(r.max_dd)}</td>
        <td class="num">${r.trades}</td>
      `;
      tbody.appendChild(tr);
    });
    if (data.registered_entry) {
      toast(`Registered ${data.registered_entry.model_name} ${data.registered_entry.version}`);
      loadRegistry();
    } else {
      toast("Walk-forward tuning completed.");
    }
  } catch (err) {
    toast(`Tuning error: ${err.message}`);
  } finally {
    btn.disabled = false;
    btn.textContent = "Run Walk-Forward Tuning";
  }
}

async function loadRegistry() {
  try {
    const data = await apiJson("/api/registry");
    const tbody = document.getElementById("registry-body");
    tbody.innerHTML = "";
    if (!data.versions.length) {
      tbody.innerHTML = `<tr><td colspan="5" style="color: var(--text-secondary);">No models registered yet.</td></tr>`;
      return;
    }
    data.versions.slice().reverse().forEach((v) => {
      const tr = document.createElement("tr");
      tr.innerHTML = `
        <td>${v.model_name}</td>
        <td><span class="badge badge-neutral">${v.version}</span></td>
        <td style="font-family: var(--font-mono); font-size: 12px;">${v.git_commit}</td>
        <td class="num">${fmtNum(v.metrics?.sharpe, 2)}</td>
        <td class="num">${fmtNum(v.metrics?.f1, 3)}</td>
      `;
      tbody.appendChild(tr);
    });
  } catch (err) {
    toast(`Registry error: ${err.message}`);
  }
}

async function runDrift() {
  try {
    const data = await apiJson("/api/drift", {
      method: "POST",
      body: JSON.stringify(getGlobalDataParams())
    });
    const st = document.getElementById("drift-status");
    st.textContent = data.status;
    st.className = `badge ${data.status === "OK" ? "badge-ok" : data.status === "WARNING" ? "badge-warn" : "badge-bad"}`;
    document.getElementById("drift-max-psi").textContent = `max PSI = ${fmtNum(data.max_psi, 4)}`;

    const tbody = document.getElementById("drift-body");
    tbody.innerHTML = "";
    Object.entries(data.psi_by_feature).forEach(([feat, psi]) => {
      const cls = psi >= 0.25 ? "badge-bad" : psi >= 0.1 ? "badge-warn" : "badge-ok";
      const lbl = psi >= 0.25 ? "DRIFT" : psi >= 0.1 ? "WARN" : "OK";
      const tr = document.createElement("tr");
      tr.innerHTML = `<td>${feat}</td><td class="num">${fmtNum(psi, 4)}</td><td><span class="badge ${cls}">${lbl}</span></td>`;
      tbody.appendChild(tr);
    });
    toast("PSI feature drift check completed.");
  } catch (err) {
    toast(`Drift error: ${err.message}`);
  }
}

async function runAgents() {
  const btn = document.getElementById("btn-run-agents");
  btn.disabled = true;
  btn.textContent = "Analyzing...";
  try {
    const data = await apiJson("/api/agents/review", {
      method: "POST",
      body: JSON.stringify(getGlobalDataParams())
    });
    document.getElementById("ag-verdict").textContent = data.risk_review.verdict;
    document.getElementById("ag-best").textContent = data.analyst_brief.best_strategy;
    document.getElementById("ag-drift").textContent = data.risk_review.drift_status;
    document.getElementById("ag-rag").textContent = data.analyst_brief.retrieved_context_count;
    document.getElementById("ag-memo").textContent = data.risk_review.executive_memo;
    toast("2-Agent research review completed.");
  } catch (err) {
    toast(`Agent error: ${err.message}`);
  } finally {
    btn.disabled = false;
    btn.textContent = "Run Agent Review";
  }
}

async function loadExecutionState() {
  try {
    const symbol = encodeURIComponent(document.getElementById("ex-symbol").value || "BTC/EUR");
    const data = await apiJson(`/api/execution/state?symbol=${symbol}`);
    document.getElementById("ex-cash").textContent = fmtNum(data.paper_cash, 2);
    document.getElementById("ex-pos").textContent = fmtNum(data.paper_position, 6);
    document.getElementById("ex-peak").textContent = fmtNum(data.paper_peak_equity, 2);
    updateSafetyBadges({
      kill_switch_active: data.kill_switch_active,
      live_env_armed: data.live_env_armed,
      exchange_keys_configured: document.getElementById("sb-keys-status").textContent === "SET"
    });

    const tbody = document.getElementById("ex-orders-body");
    tbody.innerHTML = "";
    if (!data.orders.length) {
      tbody.innerHTML = `<tr><td colspan="8" style="color: var(--text-secondary);">No orders recorded yet.</td></tr>`;
      return;
    }
    data.orders.forEach((o) => {
      const tr = document.createElement("tr");
      tr.innerHTML = `
        <td style="font-family: var(--font-mono); font-size: 12px;">${o.timestamp.slice(0, 19)}</td>
        <td><span class="badge badge-neutral">${o.mode}</span></td>
        <td>${o.symbol}</td>
        <td><span class="badge ${o.side === "buy" ? "badge-ok" : "badge-bad"}">${o.side.toUpperCase()}</span></td>
        <td class="num">${fmtNum(o.quantity, 6)}</td>
        <td class="num">${fmtNum(o.fill_price, 2)}</td>
        <td class="num">${fmtNum(o.fee, 4)}</td>
        <td>${o.status}</td>
      `;
      tbody.appendChild(tr);
    });
  } catch (err) {
    toast(`Execution state error: ${err.message}`);
  }
}

async function toggleKillSwitch() {
  try {
    const data = await apiJson("/api/execution/kill-switch", {
      method: "POST",
      body: JSON.stringify({ active: !killSwitchActive })
    });
    killSwitchActive = data.kill_switch_active;
    await initMeta();
    toast(killSwitchActive ? "Kill switch ACTIVATED — all orders halted." : "Kill switch deactivated.");
  } catch (err) {
    toast(`Kill switch error: ${err.message}`);
  }
}

async function runExecution() {
  const btn = document.getElementById("btn-run-exec");
  btn.disabled = true;
  try {
    const payload = {
      ...getGlobalDataParams(),
      symbol: document.getElementById("ex-symbol").value,
      strategy: document.getElementById("ex-strategy").value,
      mode: document.getElementById("ex-mode").value,
      max_order_notional: Number(document.getElementById("ex-notional").value),
      confirm_live_trading: document.getElementById("ex-confirm-live").checked,
      approval_phrase: document.getElementById("ex-approval-phrase").value
    };
    const data = await apiJson("/api/execution/run", {
      method: "POST",
      body: JSON.stringify(payload)
    });
    toast(data.executed ? `Executed ${data.fill.side.toUpperCase()} (${data.fill.mode}): ${data.fill.status}` : data.message);
    await loadExecutionState();
  } catch (err) {
    toast(`Execution blocked/failed: ${err.message}`);
  } finally {
    btn.disabled = false;
  }
}

document.addEventListener("DOMContentLoaded", async () => {
  setupNavigation();
  await initMeta();

  document.getElementById("btn-run-backtest").addEventListener("click", runBacktest);
  document.getElementById("btn-run-eda").addEventListener("click", runEDA);
  document.getElementById("btn-run-tune").addEventListener("click", runTuning);
  document.getElementById("btn-refresh-registry").addEventListener("click", loadRegistry);
  document.getElementById("btn-run-drift").addEventListener("click", runDrift);
  document.getElementById("btn-run-agents").addEventListener("click", runAgents);
  document.getElementById("btn-refresh-exec").addEventListener("click", loadExecutionState);
  document.getElementById("btn-toggle-kill").addEventListener("click", toggleKillSwitch);
  document.getElementById("btn-run-exec").addEventListener("click", runExecution);

  document.getElementById("ex-mode").addEventListener("change", (e) => {
    document.getElementById("live-gate-panel").style.display = e.target.value === "live" ? "block" : "none";
  });
});
