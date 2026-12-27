/* Bitcoin AI static demo — app bootstrap, state, actions and navigation. */
(function () {
  "use strict";
  const Core = window.BitcoinDemoCore;
  const Charts = window.BitcoinDemoCharts;
  const Views = window.BitcoinDemoViews;
  const STORAGE_KEY = "bitcoin-ai-demo-ledger-v1";
  const VALID_VIEWS = ["overview", "market", "forecast", "models", "backtest", "data", "ledger"];
  const MONTHS_SHORT = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
  const MONTHS_LONG = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"];

  const state = {
    snapshot: null, backtest: null, series: {}, followup: null,
    view: "overview",
    ovRange: 180, ovHorizon: 1,
    marketInterval: "1d", marketLookback: 180,
    marketOverlays: { sma20: false, sma50: true, ema12: false, ema26: false, bb: true, volume: true },
    forecastHorizon: 1, forecastModel: "linear_regression",
    labHorizon: 1, labMetric: "rmse", labModel: "linear_regression",
    btHorizon: 1, btMetric: "rmse",
    ledger: [], ledgerFilter: "all", ledgerHorizon: "all", ledgerSearch: "", ledgerFocus: false,
    chain: { ok: null, broken: [] },
  };
  const indicatorCache = new Map();
  let weeklyBars = null;
  let sma200Daily = [];

  const esc = (s) => String(s === null || s === undefined ? "" : s)
    .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;").replace(/'/g, "&#39;");
  const isNum = (v) => typeof v === "number" && isFinite(v);
  const usd = (v, d) => isNum(v) ? new Intl.NumberFormat("en-US", { style: "currency", currency: "USD", minimumFractionDigits: d === undefined ? 2 : d, maximumFractionDigits: d === undefined ? 2 : d }).format(v) : "—";
  function compact(v, prefix) {
    if (!isNum(v)) return "—";
    const a = Math.abs(v); let s;
    if (a >= 1e12) s = (a / 1e12).toFixed(2) + "T";
    else if (a >= 1e9) s = (a / 1e9).toFixed(2) + "B";
    else if (a >= 1e6) s = (a / 1e6).toFixed(2) + "M";
    else if (a >= 1e4) s = (a / 1e3).toFixed(0) + "K";
    else if (a >= 1e3) s = (a / 1e3).toFixed(1) + "K";
    else s = String(Math.round(a * 100) / 100);
    return (v < 0 ? "-" : "") + (prefix || "") + s;
  }
  const num = (v, d) => isNum(v) ? v.toFixed(d === undefined ? 2 : d) : "—";
  function pct(v, d, sign) {
    if (!isNum(v)) return "—";
    d = d === undefined ? 2 : d;
    const s = Math.abs(v).toFixed(d);
    if (Number(s) === 0) return (0).toFixed(d) + "%";
    return (v < 0 ? "-" : (sign ? "+" : "")) + s + "%";
  }
  function paramNum(v) {
    if (!isNum(v)) return String(v);
    if (v === 0) return "0";
    const a = Math.abs(v);
    if (a >= 1000) return Number(v.toFixed(1)).toLocaleString("en-US");
    return String(Number(v.toPrecision(4)));
  }
  function parseDay(value) {
    const s = String(value || "").slice(0, 10);
    const d = new Date(s + "T00:00:00Z");
    return isNaN(d.getTime()) ? null : d;
  }
  function dateLong(value) {
    const d = parseDay(value);
    return d ? d.getUTCDate() + " " + MONTHS_SHORT[d.getUTCMonth()] + " " + d.getUTCFullYear() : String(value || "—");
  }
  function monthDay(value) {
    const d = parseDay(value);
    return d ? MONTHS_SHORT[d.getUTCMonth()] + " " + d.getUTCDate() : String(value || "—");
  }
  function axisDate(value, interval) {
    const s = String(value || "");
    if (interval === "1h" || interval === "4h") return s.slice(5, 10) + " " + s.slice(11, 13) + "h";
    const d = parseDay(s);
    if (!d) return s;
    if (interval === "1w") return MONTHS_SHORT[d.getUTCMonth()] + " ’" + String(d.getUTCFullYear()).slice(2);
    return MONTHS_SHORT[d.getUTCMonth()] + " " + d.getUTCDate();
  }
  const fmt = {
    usd, compactUsd: (v) => compact(v, "$"), compactNum: (v) => compact(v, ""),
    compactSigned: (v, d) => isNum(v) ? (v > 0 ? "+" : (v < 0 ? "-" : "")) + compact(Math.abs(v), "") : "—",
    num, pct, paramNum, dateLong, monthDay, axisDate,
  };

  // ---------- app facade handed to the view modules ----------
  const app = {
    state, core: Core, charts: Charts, esc, fmt,
    get snapshot() { return state.snapshot; },
    get backtest() { return state.backtest; },
    get series() { return state.series; },
    get followup() { return state.followup; },
    get sma200() { return sma200Daily; },
    getSeriesBars(interval) {
      if (interval === "1w") {
        if (!weeklyBars) weeklyBars = Core.weeklyFromDaily(state.series["1d"].bars);
        return weeklyBars;
      }
      return (state.series[interval] || state.series["1d"]).bars;
    },
    getIndicators(interval) {
      if (!indicatorCache.has(interval)) indicatorCache.set(interval, Core.computeIndicators(app.getSeriesBars(interval)));
      return indicatorCache.get(interval);
    },
    modelBy(model, horizon) {
      return state.snapshot.models.find((m) => m.model === model && Number(m.horizon) === Number(horizon));
    },
    forecastsFor(horizon) {
      const order = state.snapshot.config.models;
      return state.snapshot.forecasts
        .filter((f) => Number(f.horizon) === Number(horizon))
        .sort((a, b) => order.indexOf(a.model) - order.indexOf(b.model));
    },
    snapshotLedgerFor(horizon) { return app.forecastsFor(horizon); },
  };

  // ---------- DOM refs / tiny UI helpers ----------
  const viewEl = document.getElementById("view");
  const navEl = document.getElementById("nav");
  const sideFootEl = document.getElementById("side-foot");
  const toastEl = document.getElementById("toast");
  let toastTimer = null;
  function toast(message, tone) {
    if (!toastEl) return;
    toastEl.textContent = message;
    toastEl.className = "toast show" + (tone === "warn" ? " warn" : (tone === "error" ? " error" : ""));
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => { toastEl.className = "toast"; }, 5200);
  }
  function deepCopy(value) { return JSON.parse(JSON.stringify(value)); }

  // ---------- ledger persistence (browser only) ----------
  function loadLedger() {
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      if (raw) {
        const parsed = JSON.parse(raw);
        if (Array.isArray(parsed)) return parsed.filter((r) => r && typeof r === "object" && typeof r.record_hash === "string");
      }
    } catch (e) { /* storage unavailable or corrupt: fall back to seed */ }
    return deepCopy(state.snapshot.ledger);
  }
  function saveLedger() {
    try { localStorage.setItem(STORAGE_KEY, JSON.stringify(state.ledger)); return true; }
    catch (e) { toast("Could not save the demo ledger in this browser (storage unavailable or full). Changes remain only until you reload.", "warn"); return false; }
  }
  async function refreshChain() {
    try { state.chain = await Core.verifyChain(state.ledger); }
    catch (e) { state.chain = { ok: false, broken: [] }; }
    return state.chain;
  }
  async function refreshChainAndRerender() {
    await refreshChain();
    if (state.view === "ledger") render();
  }
  function currentViewFromHash() {
    const h = location.hash.replace(/^#\/?/, "");
    return VALID_VIEWS.includes(h) ? h : "overview";
  }
  function updateNav() {
    if (!navEl) return;
    navEl.querySelectorAll("button[data-view]").forEach((b) => {
      if (b.dataset.view === state.view) b.setAttribute("aria-current", "page");
      else b.removeAttribute("aria-current");
    });
  }
  function updateSideFoot() {
    if (!sideFootEl || !state.snapshot) return;
    const daily = state.series["1d"].bars, close = daily[daily.length - 1][4];
    const sum = Core.ledgerSummary(state.ledger);
    sideFootEl.innerHTML =
      '<div class="row"><span>Data</span><b>Snapshot · 25 Dec 2026</b></div>' +
      '<div class="row"><span>BTC/USD</span><b class="mono">' + esc(usd(close)) + "</b></div>" +
      '<div class="row"><span>Models</span><b>8 × 3 horizons</b></div>' +
      '<div class="row"><span>Demo ledger</span><b>' + sum.total + " records · " + sum.resolved + " resolved</b></div>" +
      '<div class="disc">Static demo: real pipeline forecasts and metrics, bundled data, no live feeds. Research &amp; education only — not financial advice.</div>';
  }
  function render() {
    if (!state.snapshot) return;
    try {
      Charts.reset();
      const fn = Views[state.view] || Views.overview;
      const result = fn(app);
      viewEl.innerHTML = result.html;
      updateNav();
      Charts.mount(viewEl);
      if (typeof result.after === "function") result.after(viewEl);
      updateSideFoot();
    } catch (err) {
      console.error(err);
      viewEl.innerHTML = '<div class="error-state"><b>Could not render this view.</b>' + esc(err && err.message ? err.message : String(err)) + "</div>";
    }
  }
  function setView(view, opts) {
    opts = opts || {};
    if (!VALID_VIEWS.includes(view)) view = "overview";
    state.view = view;
    const target = "#" + view;
    if (location.hash !== target) {
      try { history.replaceState(null, "", target); } catch (e) { location.hash = view; }
    }
    render();
    if (opts.scroll) {
      const el = document.getElementById("app");
      if (el) el.scrollIntoView({ behavior: opts.smooth === false ? "auto" : "smooth", block: "start" });
    }
    if (opts.focusView) { try { viewEl.focus({ preventScroll: true }); } catch (e) { /* noop */ } }
  }

  // ---------- use-case scenarios ----------
  function runScenario(name) {
    if (name === "market") {
      state.marketInterval = "1d"; state.marketLookback = 180;
      state.marketOverlays = { sma20: false, sma50: true, ema12: false, ema26: false, bb: true, volume: true };
      setView("market", { scroll: true });
      toast("Market Analysis: 180 daily candles with SMA 50 and Bollinger (20, 2) enabled.");
    } else if (name === "models") {
      state.labHorizon = 30; state.labMetric = "rmse"; state.labModel = "nbeats";
      setView("models", { scroll: true });
      toast("Model Lab: 8 models ranked by +30d holdout RMSE — inspecting N-BEATS.");
    } else if (name === "backtest") {
      state.btHorizon = 1; state.btMetric = "rmse";
      setView("backtest", { scroll: true });
      toast("Backtesting: +1d walk-forward RMSE, sorted best first, against the naive baseline.");
    } else if (name === "ledger") {
      setView("ledger", { scroll: true });
      toast("Ledger: click “Resolve pending +1d forecasts with sample bar” to settle them against the 26 Dec close.", "warn");
    } else if (name === "forecast") {
      setView("forecast", { scroll: true });
    }
  }

  // ---------- ledger actions ----------
  async function recordForecasts(horizon) {
    const forecasts = app.forecastsFor(horizon);
    let created = 0, existing = 0;
    for (const f of forecasts) {
      const res = await Core.appendLedgerRecord(state.ledger, {
        model: f.model, label: f.label, model_version: f.model_version, horizon: f.horizon,
        origin_date: f.origin_date, target_date: f.target_date, origin_price: f.origin_close,
        predicted_price: f.predicted_price, interval_low: f.interval_low, interval_high: f.interval_high,
        interval_coverage: f.interval_coverage, interval_basis: f.interval_basis,
        input_data_until: f.input_data_until, data_source: f.data_source, data_status: f.data_status,
      });
      if (res.created) created++; else existing++;
    }
    if (created > 0) {
      saveLedger();
      await refreshChain();
      render();
      toast("Recorded " + created + " new +" + horizon + "d forecast" + (created === 1 ? "" : "s") + " in your browser ledger" + (existing ? " (" + existing + " already present)" : "") + ".");
    } else {
      toast("All " + forecasts.length + " +" + horizon + "d forecasts are already in the demo ledger.", "warn");
      render();
    }
  }
  async function resolveWithSampleBar() {
    const fu = state.followup;
    const completeBars = fu.bars.filter((b) => String(b[0]) <= String(fu.complete_through));
    const now = new Date().toISOString().replace(/\.\d{3}Z$/, "Z");
    const res = Core.resolveLedger(state.ledger, completeBars, now);
    if (res.resolved > 0) {
      saveLedger();
      await refreshChain();
      render();
      const bar = completeBars[completeBars.length - 1];
      toast("Resolved " + res.resolved + " pending +1d forecast" + (res.resolved === 1 ? "" : "s") + " against the " + fu.complete_through + " close of " + usd(bar[4]) + ". " + res.waiting + " still pending.");
    } else {
      toast("Nothing new to resolve: no pending record targets " + fu.complete_through + " or earlier. Record forecasts in section 03 or reset the sample ledger.", "warn");
    }
  }
  function exportLedgerCsv() {
    if (!state.ledger.length) return;
    const csv = Core.ledgerToCsv(state.ledger);
    const blob = new Blob([csv], { type: "text/csv;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url; a.download = "bitcoin-ai-demo-ledger.csv"; a.style.display = "none";
    document.body.appendChild(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1500);
    toast("Exported " + state.ledger.length + " ledger record" + (state.ledger.length === 1 ? "" : "s") + " as CSV.");
  }
  async function resetLedger() {
    if (!window.confirm("Reset the demo ledger to the 24 seeded pipeline forecasts? Any local changes in this browser will be lost.")) return;
    state.ledger = deepCopy(state.snapshot.ledger);
    state.ledgerFilter = "all"; state.ledgerHorizon = "all"; state.ledgerSearch = "";
    saveLedger();
    await refreshChain();
    render();
    toast("Demo ledger reset to the 24 seed forecasts (all pending, chain intact).");
  }
  async function clearLedger() {
    if (!window.confirm("Clear all records from this browser's demo ledger? You can restore the sample ledger with “Reset to sample ledger”.")) return;
    state.ledger = [];
    state.ledgerFilter = "all"; state.ledgerHorizon = "all"; state.ledgerSearch = "";
    saveLedger();
    await refreshChain();
    render();
    toast("Demo ledger cleared. Use “Reset to sample ledger” to restore the 24 seed records.", "warn");
  }

  // ---------- delegated events inside #view ----------
  async function onClick(e) {
    const target = e.target.closest("[data-action]");
    if (!target || !viewEl.contains(target)) return;
    if (target.matches("select, input")) return;
    const action = target.dataset.action;
    switch (action) {
      case "scenario": runScenario(target.dataset.scenario); break;
      case "ov-range": state.ovRange = Number(target.dataset.range); render(); break;
      case "ov-horizon": state.ovHorizon = Number(target.dataset.horizon); render(); break;
      case "open-forecast": {
        state.forecastHorizon = Number(target.dataset.horizon) || 1;
        state.forecastModel = target.dataset.model || state.forecastModel;
        setView("forecast", { scroll: true });
        break;
      }
      case "select-forecast-horizon": state.forecastHorizon = Number(target.dataset.horizon); render(); break;
      case "select-forecast-model": state.forecastModel = target.dataset.model; render(); break;
      case "record-forecasts": await recordForecasts(state.forecastHorizon); break;
      case "market-interval": state.marketInterval = target.dataset.interval; render(); break;
      case "market-lookback": state.marketLookback = Number(target.dataset.lookback); render(); break;
      case "lab-horizon": state.labHorizon = Number(target.dataset.horizon); render(); break;
      case "lab-select-model": state.labModel = target.dataset.model; render(); break;
      case "bt-horizon": state.btHorizon = Number(target.dataset.horizon); render(); break;
      case "ledger-resolve": await resolveWithSampleBar(); break;
      case "ledger-verify": {
        const c = await refreshChain();
        render();
        toast(c.ok ? "Hash chain intact — all " + state.ledger.length + " records verified with SHA-256." : "Hash chain broken at record(s): " + c.broken.join(", "), c.ok ? undefined : "error");
        break;
      }
      case "ledger-export": exportLedgerCsv(); break;
      case "ledger-reset": await resetLedger(); break;
      case "ledger-clear": await clearLedger(); break;
      default: break;
    }
  }
  function onChange(e) {
    const target = e.target.closest("[data-action]");
    if (!target || !viewEl.contains(target)) return;
    const action = target.dataset.action;
    switch (action) {
      case "forecast-model": state.forecastModel = target.value; render(); break;
      case "lab-metric": state.labMetric = target.value; render(); break;
      case "bt-metric": state.btMetric = target.value; render(); break;
      case "market-overlay": state.marketOverlays[target.dataset.overlay] = target.checked; render(); break;
      case "ledger-filter": state.ledgerFilter = target.value; render(); break;
      case "ledger-horizon": state.ledgerHorizon = target.value; render(); break;
      default: break;
    }
  }
  function onInput(e) {
    const target = e.target.closest("[data-action]");
    if (!target || target.dataset.action !== "ledger-search") return;
    state.ledgerSearch = target.value;
    state.ledgerFocus = true;
    render();
  }
  function onKeydown(e) {
    if (e.key !== "Enter" && e.key !== " ") return;
    const row = e.target.closest("tr.clickable[data-action]");
    if (!row || !viewEl.contains(row)) return;
    e.preventDefault();
    row.click();
  }

  function bindGlobal() {
    viewEl.addEventListener("click", onClick);
    viewEl.addEventListener("change", onChange);
    viewEl.addEventListener("input", onInput);
    viewEl.addEventListener("keydown", onKeydown);
    if (navEl) navEl.addEventListener("click", (e) => {
      const btn = e.target.closest("button[data-view]");
      if (!btn) return;
      setView(btn.dataset.view, { scroll: true });
    });
    window.addEventListener("hashchange", () => {
      const raw = location.hash.replace(/^#\/?/, "");
      if (raw === "use-cases") {
        if (state.view !== "overview") {
          state.view = "overview"; render();
          try { history.replaceState(null, "", "#use-cases"); } catch (e) { /* noop */ }
        }
        requestAnimationFrame(() => {
          const uc = document.getElementById("use-cases");
          if (uc) uc.scrollIntoView({ behavior: "smooth", block: "start" });
        });
      } else if (VALID_VIEWS.includes(raw)) {
        if (raw !== state.view) { state.view = raw; render(); }
      }
    });
  }

  // ---------- boot ----------
  async function fetchJson(relative) {
    const res = await fetch(relative, { cache: "no-cache" });
    if (!res.ok) throw new Error("Could not load " + relative + " (HTTP " + res.status + ")");
    return res.json();
  }
  async function init() {
    bindGlobal();
    try {
      const loaded = await Promise.all([
        fetchJson("sample/demo_snapshot.json"), fetchJson("sample/backtest.json"),
        fetchJson("sample/btc_1d.json"), fetchJson("sample/btc_4h.json"),
        fetchJson("sample/btc_1h.json"), fetchJson("sample/followup_daily.json"),
      ]);
      state.snapshot = loaded[0]; state.backtest = loaded[1];
      state.series = { "1d": loaded[2], "4h": loaded[3], "1h": loaded[4] };
      state.followup = loaded[5];
      sma200Daily = Core.sma(state.series["1d"].bars.map((b) => b[4]), 200);
      state.ledger = loadLedger();
      await refreshChain();
      saveLedger();
      state.view = currentViewFromHash();
      render();
      updateNav();
      if (location.hash.replace(/^#\/?/, "") === "use-cases") {
        requestAnimationFrame(() => { const uc = document.getElementById("use-cases"); if (uc) uc.scrollIntoView({ behavior: "smooth", block: "start" }); });
      }
    } catch (err) {
      console.error(err);
      if (viewEl) {
        viewEl.innerHTML = '<div class="error-state"><b>The bundled demo data could not be loaded.</b>' +
          "This page reads its snapshot files with <code>fetch()</code>, so it needs to be opened through a web server (for example the GitHub Pages URL) rather than as a <code>file://</code> path. " +
          "If you opened it over HTTP and still see this, confirm the <code>docs/sample/</code> files were uploaded intact. Details: " + esc(err && err.message ? err.message : String(err)) + "</div>";
      }
    }
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();
