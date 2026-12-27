/* Bitcoin AI static demo — core browser helpers.
 *
 * Indicators are a direct JavaScript port of features/indicators.py so the
 * charts and market-structure numbers are computed from the bundled OHLCV
 * snapshot in the browser (no pre-rendered indicator values).
 * Ledger hashing mirrors forecasting/tracker.py's SHA-256 chain.
 */
(function (global) {
  "use strict";

  const DAY_MS = 86400000;
  const TRADING_DAYS_PER_YEAR = 365;

  function parseDate(value) {
    if (value instanceof Date) return value;
    const s = String(value);
    return new Date(s.length <= 10 ? s + "T00:00:00Z" : s.replace(" ", "T") + "Z");
  }

  function isoDay(value) {
    return parseDate(value).toISOString().slice(0, 10);
  }

  function num(value) {
    return value === null || value === undefined || value === "" ? null : Number(value);
  }

  function sma(values, window) {
    const out = new Array(values.length).fill(null);
    let sum = 0;
    let valid = 0;
    for (let i = 0; i < values.length; i++) {
      const v = typeof values[i] === "number" && isFinite(values[i]) ? values[i] : null;
      if (v === null) {
        sum = 0;
        valid = 0;
        continue;
      }
      sum += v;
      valid++;
      if (valid > window) {
        const old = values[i - window];
        sum -= typeof old === "number" && isFinite(old) ? old : 0;
        valid = window;
      }
      if (valid === window) out[i] = sum / window;
    }
    return out;
  }

  // pandas Series.ewm(alpha=..., adjust=False, min_periods=...).mean()
  function ewm(values, alpha, minPeriods) {
    const out = new Array(values.length).fill(null);
    let avg = null;
    let count = 0;
    for (let i = 0; i < values.length; i++) {
      const v = values[i];
      if (typeof v !== "number" || !isFinite(v)) {
        out[i] = null;
        continue;
      }
      avg = avg === null ? v : alpha * v + (1 - alpha) * avg;
      count++;
      if (count >= minPeriods) out[i] = avg;
    }
    return out;
  }

  function ema(values, span) {
    return ewm(values, 2 / (span + 1), span);
  }

  function rsi(close, window) {
    window = window || 14;
    const n = close.length;
    const gains = new Array(n).fill(null);
    const losses = new Array(n).fill(null);
    for (let i = 1; i < n; i++) {
      const delta = close[i] - close[i - 1];
      gains[i] = Math.max(delta, 0);
      losses[i] = Math.max(-delta, 0);
    }
    const avgGain = ewm(gains, 1 / window, window);
    const avgLoss = ewm(losses, 1 / window, window);
    const out = new Array(n).fill(null);
    for (let i = 0; i < n; i++) {
      const g = avgGain[i];
      const l = avgLoss[i];
      if (g === null || l === null) continue;
      if (l === 0) out[i] = g === 0 ? 50 : 100;
      else out[i] = 100 - 100 / (1 + g / l);
    }
    return out;
  }

  function macd(close, fast, slow, signal) {
    fast = fast || 12;
    slow = slow || 26;
    signal = signal || 9;
    const ef = ema(close, fast);
    const es = ema(close, slow);
    const line = close.map((_, i) => (ef[i] === null || es[i] === null ? null : ef[i] - es[i]));
    const signalLine = ema(line, signal);
    const hist = line.map((v, i) => (v === null || signalLine[i] === null ? null : v - signalLine[i]));
    return { line, signal: signalLine, hist };
  }

  function rollingStats(values, window, ddof) {
    const out = new Array(values.length).fill(null);
    for (let i = window - 1; i < values.length; i++) {
      let sum = 0;
      let ok = true;
      for (let j = i - window + 1; j <= i; j++) {
        const v = values[j];
        if (typeof v !== "number" || !isFinite(v)) { ok = false; break; }
        sum += v;
      }
      if (!ok) continue;
      const mean = sum / window;
      let sq = 0;
      for (let j = i - window + 1; j <= i; j++) {
        const d = values[j] - mean;
        sq += d * d;
      }
      const variance = sq / (window - ddof);
      out[i] = Math.sqrt(Math.max(0, variance));
    }
    return out;
  }

  function bollinger(close, window, numStd) {
    window = window || 20;
    numStd = numStd === undefined ? 2.0 : numStd;
    const mid = sma(close, window);
    const std = rollingStats(close, window, 0);
    const upper = new Array(close.length).fill(null);
    const lower = new Array(close.length).fill(null);
    const width = new Array(close.length).fill(null);
    const pctB = new Array(close.length).fill(null);
    for (let i = 0; i < close.length; i++) {
      if (mid[i] === null || std[i] === null) continue;
      upper[i] = mid[i] + numStd * std[i];
      lower[i] = mid[i] - numStd * std[i];
      width[i] = mid[i] ? (upper[i] - lower[i]) / mid[i] : null;
      const span = upper[i] - lower[i];
      pctB[i] = span ? (close[i] - lower[i]) / span : null;
    }
    return { mid, upper, lower, width, pctB };
  }

  function trueRange(high, low, close) {
    return high.map((h, i) => {
      if (i === 0) return h - low[i];
      const pc = close[i - 1];
      return Math.max(h - low[i], Math.abs(h - pc), Math.abs(low[i] - pc));
    });
  }

  function atr(high, low, close, window) {
    window = window || 14;
    return ewm(trueRange(high, low, close), 1 / window, window);
  }

  function logReturns(close) {
    return close.map((c, i) => (i === 0 || !close[i - 1] ? null : Math.log(c / close[i - 1])));
  }

  function rollingVolatility(logRet, window) {
    const sd = rollingStats(logRet, window, 1);
    const scale = Math.sqrt(TRADING_DAYS_PER_YEAR);
    return sd.map((v) => (v === null ? null : v * scale));
  }

  function momentum(close, window) {
    return close.map((c, i) => (i < window || !close[i - window] ? null : c / close[i - window] - 1));
  }

  // Same indicator bundle the views need, computed once per interval snapshot.
  function computeIndicators(bars) {
    const open = bars.map((b) => b[1]);
    const high = bars.map((b) => b[2]);
    const low = bars.map((b) => b[3]);
    const close = bars.map((b) => b[4]);
    const volume = bars.map((b) => b[5]);
    const bb = bollinger(close, 20, 2.0);
    return {
      open, high, low, close, volume,
      sma10: sma(close, 10), sma20: sma(close, 20), sma50: sma(close, 50),
      ema12: ema(close, 12), ema26: ema(close, 26),
      bb,
      rsi14: rsi(close, 14),
      macd: macd(close, 12, 26, 9),
      atr14: atr(high, low, close, 14),
      vol20: rollingVolatility(logReturns(close), 20),
      vol30: rollingVolatility(logReturns(close), 30),
      vol60: rollingVolatility(logReturns(close), 60),
      mom5: momentum(close, 5), mom10: momentum(close, 10),
      mom20: momentum(close, 20), mom60: momentum(close, 60),
    };
  }

  // Resample validated daily bars into complete Monday–Sunday weekly candles.
  function weeklyFromDaily(bars) {
    if (!bars.length) return [];
    const lastDate = isoDay(bars[bars.length - 1][0]);
    const buckets = [];
    let cur = null;
    for (const bar of bars) {
      const d = parseDate(bar[0]);
      const offset = (d.getUTCDay() + 6) % 7;
      const monday = new Date(d.getTime() - offset * DAY_MS).toISOString().slice(0, 10);
      if (!cur || cur.key !== monday) {
        cur = { key: monday, open: bar[1], high: bar[2], low: bar[3], close: bar[4], volume: bar[5] };
        buckets.push(cur);
      } else {
        cur.high = Math.max(cur.high, bar[2]);
        cur.low = Math.min(cur.low, bar[3]);
        cur.close = bar[4];
        cur.volume += bar[5];
      }
    }
    const lastMs = parseDate(lastDate).getTime();
    return buckets
      .filter((b) => parseDate(b.key).getTime() + 6 * DAY_MS <= lastMs)
      .map((b) => [b.key, b.open, b.high, b.low, b.close, Number(b.volume.toFixed(2))]);
  }

  function round(value, digits) {
    if (value === null || value === undefined || !isFinite(value)) return null;
    const f = Math.pow(10, digits === undefined ? 8 : digits);
    return Math.round((value + Number.EPSILON) * f) / f;
  }

  // ---------- Canonical JSON + SHA-256 ledger (tracker.py compatible) ----------
  const FORECAST_FIELDS = [
    "created_at", "model", "model_label", "model_version", "horizon", "origin_date",
    "target_date", "origin_price", "predicted_price", "interval_low", "interval_high",
    "interval_coverage", "interval_basis", "input_data_until", "data_source", "data_status",
  ];
  const GENESIS_HASH = "0".repeat(64);

  function canonical(value) {
    if (Array.isArray(value)) return "[" + value.map(canonical).join(",") + "]";
    if (value && typeof value === "object") {
      return "{" + Object.keys(value).sort().map((k) => JSON.stringify(k) + ":" + canonical(value[k])).join(",") + "}";
    }
    return JSON.stringify(value);
  }

  function payloadFromRow(row) {
    const payload = {};
    for (const key of FORECAST_FIELDS) payload[key] = row[key] === undefined ? null : row[key];
    return payload;
  }

  async function sha256Hex(text) {
    const data = new TextEncoder().encode(text);
    const digest = await global.crypto.subtle.digest("SHA-256", data);
    return Array.from(new Uint8Array(digest)).map((b) => b.toString(16).padStart(2, "0")).join("");
  }

  async function computeRecordHash(prevHash, row) {
    return sha256Hex(prevHash + "|" + canonical(payloadFromRow(row)));
  }

  async function verifyChain(rows) {
    let prev = GENESIS_HASH;
    const broken = [];
    for (const row of rows) {
      const expected = await computeRecordHash(prev, row);
      if (row.prev_hash !== prev || row.record_hash !== expected) broken.push(row.id);
      prev = row.record_hash;
    }
    return { ok: broken.length === 0, broken };
  }

  // Append a forecast row if (model, model_version, horizon, origin_date) is new.
  async function appendLedgerRecord(rows, data, forcedCreatedAt) {
    const existing = rows.find((r) =>
      r.model === data.model && r.model_version === data.model_version &&
      Number(r.horizon) === Number(data.horizon) && r.origin_date === data.origin_date);
    if (existing) return { row: existing, created: false };
    const row = {
      id: rows.length ? Math.max(...rows.map((r) => Number(r.id))) + 1 : 1,
      created_at: forcedCreatedAt || data.created_at || new Date().toISOString().replace(/\.\d{3}Z$/, "Z"),
      model: data.model,
      model_label: data.label || data.model_label || data.model,
      model_version: data.model_version,
      horizon: Number(data.horizon),
      origin_date: String(data.origin_date).slice(0, 10),
      target_date: String(data.target_date).slice(0, 10),
      origin_price: Number(data.origin_close !== undefined ? data.origin_close : data.origin_price),
      predicted_price: Number(data.predicted_price),
      interval_low: data.interval_low === null || data.interval_low === undefined ? null : Number(data.interval_low),
      interval_high: data.interval_high === null || data.interval_high === undefined ? null : Number(data.interval_high),
      interval_coverage: data.interval_coverage === null || data.interval_coverage === undefined ? null : Number(data.interval_coverage),
      interval_basis: data.interval_basis || null,
      input_data_until: data.input_data_until || null,
      data_source: data.data_source || null,
      data_status: data.data_status || null,
      status: "pending",
      actual_price: null, actual_date: null, resolved_at: null,
      abs_error: null, pct_error: null, directional_correct: null,
      prev_hash: rows.length ? rows[rows.length - 1].record_hash : GENESIS_HASH,
    };
    row.record_hash = await computeRecordHash(row.prev_hash, row);
    rows.push(row);
    return { row, created: true };
  }

  // Mirrors resolve_predictions(): exact target-date close, else first later bar.
  function resolveLedger(rows, dailyBars, nowIso) {
    const closes = new Map(dailyBars.map((b) => [isoDay(b[0]), Number(b[4])]));
    const dates = Array.from(closes.keys()).sort();
    let resolved = 0;
    let waiting = 0;
    for (const row of rows) {
      if (row.status !== "pending") continue;
      const actualDate = dates.find((d) => d >= row.target_date);
      if (!actualDate) { waiting++; continue; }
      const actual = closes.get(actualDate);
      const absError = Math.abs(row.predicted_price - actual);
      const dir = ((row.predicted_price - row.origin_price) >= 0) === ((actual - row.origin_price) >= 0);
      row.status = "resolved";
      row.actual_price = actual;
      row.actual_date = actualDate;
      row.resolved_at = nowIso;
      row.abs_error = absError;
      row.pct_error = actual ? (100 * absError) / actual : null;
      row.directional_correct = dir ? 1 : 0;
      resolved++;
    }
    return { resolved, waiting };
  }

  function ledgerSummary(rows) {
    const res = rows.filter((r) => r.status === "resolved");
    const mean = (arr) => (arr.length ? arr.reduce((a, b) => a + b, 0) / arr.length : null);
    return {
      total: rows.length,
      pending: rows.filter((r) => r.status === "pending").length,
      resolved: res.length,
      mae: mean(res.map((r) => r.abs_error)),
      mape: mean(res.map((r) => r.pct_error)),
      directional_accuracy: mean(res.map((r) => r.directional_correct)),
    };
  }

  function csvCell(value) {
    if (value === null || value === undefined) return "";
    const s = String(value);
    return /[",\n\r]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s;
  }

  function ledgerToCsv(rows) {
    const columns = ["id", ...FORECAST_FIELDS, "status", "actual_price", "actual_date", "resolved_at", "abs_error", "pct_error", "directional_correct", "prev_hash", "record_hash"];
    return [columns.join(","), ...rows.map((r) => columns.map((c) => csvCell(r[c])).join(","))].join("\n") + "\n";
  }

  global.BitcoinDemoCore = {
    DAY_MS, FORECAST_FIELDS, GENESIS_HASH,
    parseDate, isoDay, num, round,
    sma, ema, ewm, rsi, macd, bollinger, atr, logReturns, rollingVolatility, momentum,
    computeIndicators, weeklyFromDaily,
    canonical, payloadFromRow, sha256Hex, computeRecordHash, verifyChain, appendLedgerRecord,
    resolveLedger, ledgerSummary, ledgerToCsv,
  };
})(window);
