/* Bitcoin AI static demo — views: Overview, Market Analysis, Prediction Center. */
(function (global) {
  "use strict";
  const V = global.BitcoinDemoViews = global.BitcoinDemoViews || {};

  function pctClass(v) { return v > 0 ? "up" : (v < 0 ? "down" : "muted"); }

  V.overview = function (app) {
    const F = app.fmt, esc = app.esc;
    const snap = app.snapshot;
    const daily = app.series["1d"].bars;
    const ind = app.getIndicators("1d");
    const last = daily[daily.length - 1], prev = daily[daily.length - 2];
    const close = last[4];
    const ch24 = (close / prev[4] - 1) * 100;
    const ch7 = (close / daily[daily.length - 8][4] - 1) * 100;
    const ch30 = (close / daily[daily.length - 31][4] - 1) * 100;
    const i = daily.length - 1;
    const rsi = ind.rsi14[i], vol30 = ind.vol30[i], sma50 = ind.sma50[i], sma200 = app.sma200[i];
    const win30 = daily.slice(-30).map((b) => b[4]);
    const lo30 = Math.min.apply(null, win30), hi30 = Math.max.apply(null, win30);
    const win365 = daily.slice(-365).map((b) => b[4]);
    const hi365 = Math.max.apply(null, win365);
    const drawdown = (close / hi365 - 1) * 100;
    const f1 = app.forecastsFor(1);
    const consensus1 = f1.reduce((a, f) => a + f.predicted_price, 0) / f1.length;
    const consMin = Math.min.apply(null, f1.map((f) => f.predicted_price));
    const consMax = Math.max.apply(null, f1.map((f) => f.predicted_price));
    const rsiZone = rsi >= 70 ? "overbought zone" : (rsi <= 30 ? "oversold zone" : (rsi >= 55 ? "mildly strong" : (rsi <= 45 ? "mildly weak" : "neutral")));

    // Price chart for chosen window
    const range = app.state.ovRange;
    const start = range ? Math.max(0, daily.length - range) : 0;
    const labels = daily.slice(start).map((b) => b[0]);
    const closes = daily.slice(start).map((b) => b[4]);
    const sma50s = ind.sma50.slice(start);
    const priceChart = app.charts.create("line", {
      labels, height: (w) => (w < 540 ? 250 : 310), ariaLabel: "BTC/USD daily close price",
      series: [
        { name: "Close", values: closes, color: "#26d4ee", width: 2, area: true },
        { name: "SMA 50", values: sma50s, color: "#f7931a", width: 1.5, opacity: 0.92 },
      ],
      yFormat: F.compactUsd, xFormat: (s) => F.axisDate(s, "1d"), yTicks: 4,
      tip: (idx) => {
        const gi = start + idx;
        const chg = gi > 0 ? (daily[gi][4] / daily[gi - 1][4] - 1) * 100 : null;
        return "<b>" + esc(F.dateLong(daily[gi][0])) + "</b>" +
          '<div class="trow"><span>Close</span><span>' + esc(F.usd(daily[gi][4])) + "</span></div>" +
          '<div class="trow"><span>Daily change</span><span class="' + pctClass(chg) + '">' + (chg === null ? "—" : esc(F.pct(chg, 2, true))) + "</span></div>" +
          (F.num(sma50s[idx]) !== null ? '<div class="trow"><span>SMA 50</span><span>' + esc(F.usd(sma50s[idx])) + "</span></div>" : "") +
          '<div class="trow"><span>Volume</span><span>' + esc(F.compactNum(daily[gi][5])) + "</span></div>";
      },
    });

    const h = app.state.ovHorizon;
    const rows = app.forecastsFor(h).map((f) => ({ f, m: app.modelBy(f.model, h) }));
    const forecastRows = rows.map(({ f, m }) => {
      const test = m.metrics.test;
      return '<tr class="clickable" tabindex="0" role="button" data-action="open-forecast" data-model="' + esc(f.model) + '" data-horizon="' + h + '" aria-label="Open ' + esc(f.label) + ' +' + h + ' day forecast">' +
        '<td class="name">' + esc(f.label) + ' <span class="pill pill-' + (f.kind === "sequence" ? "violet" : "muted") + '">' + (f.kind === "sequence" ? "sequence" : "tabular") + "</span></td>" +
        '<td class="mono-cell">' + esc(f.target_date) + "</td>" +
        '<td class="num">' + esc(F.usd(f.predicted_price)) + "</td>" +
        '<td class="num ' + pctClass(f.expected_change_pct) + '">' + esc(F.pct(f.expected_change_pct, 2, true)) + "</td>" +
        '<td class="num">' + esc(F.usd(f.interval_low, 0)) + " – " + esc(F.usd(f.interval_high, 0)) + "</td>" +
        '<td class="num">' + esc(F.usd(test.rmse, 1)) + " / " + esc(F.pct(test.directional_accuracy * 100, 1)) + "</td>" +
        '<td class="nowrap"><span class="warn-text">Open →</span></td></tr>';
    }).join("");

    const html = `
      <div class="reveal">
        <div class="page-head">
          <h2>Market Overview</h2>
          <p>The daily tape, market structure and the latest model forecasts at a glance. Everything below is computed from the bundled reference snapshot — no account, API key or installation required.</p>
          <div class="demo-status">
            <span class="pill pill-snapshot"><span class="pdot"></span> Reference snapshot · through 25 Dec 2026</span>
            <span class="pill pill-violet">24 real trained artifacts</span>
            <span class="pill pill-muted">Research &amp; education only</span>
          </div>
        </div>

        <section class="use-cases" id="use-cases" aria-label="Use cases">
          <div class="use-cases-head">
            <h3>Use cases — try one</h3>
            <span>Click a card to jump straight to a ready-made view</span>
          </div>
          <div class="use-grid">
            <button type="button" class="use-card" data-action="scenario" data-scenario="market">
              <span class="use-top"><span class="use-num">01</span><span class="use-go">Market →</span></span>
              <b>Read the daily tape</b>
              <small>180 daily candles with SMA 50 and Bollinger Bands, computed live in your browser.</small>
            </button>
            <button type="button" class="use-card" data-action="scenario" data-scenario="models">
              <span class="use-top"><span class="use-num">02</span><span class="use-go">Models →</span></span>
              <b>Stress-test the models</b>
              <small>Rank all eight models on +30-day RMSE and inspect N-BEATS, the sequence model.</small>
            </button>
            <button type="button" class="use-card" data-action="scenario" data-scenario="backtest">
              <span class="use-top"><span class="use-num">03</span><span class="use-go">Backtest →</span></span>
              <b>Check the honest scoreboard</b>
              <small>See the +1-day walk-forward RMSE of every model against the naive last-price baseline.</small>
            </button>
            <button type="button" class="use-card" data-action="scenario" data-scenario="ledger">
              <span class="use-top"><span class="use-num">04</span><span class="use-go">Ledger →</span></span>
              <b>Watch a forecast settle</b>
              <small>Resolve pending +1-day forecasts with the bundled 26 Dec sample bar and verify the hash chain.</small>
            </button>
          </div>
        </section>

        <div class="kpi-grid five">
          <div class="kpi">
            <div class="label">BTC/USD · snapshot close</div>
            <div class="value">${esc(F.usd(close))}</div>
            <div class="delta ${pctClass(ch24)}">${esc(F.pct(ch24, 2, true))} <span class="muted">24h</span></div>
            <span class="sub">25 Dec 2026 close · previous ${esc(F.usd(prev[4], 0))}</span>
          </div>
          <div class="kpi tone-violet">
            <div class="label">30-day realized volatility</div>
            <div class="value">${esc(F.pct(vol30 * 100, 1))}</div>
            <span class="sub">Annualized from daily log returns (×√365)</span>
          </div>
          <div class="kpi tone-cyan">
            <div class="label">RSI (14)</div>
            <div class="value">${esc(F.num(rsi, 1))}</div>
            <span class="sub">${esc(rsiZone)} · 30 / 70 guides</span>
          </div>
          <div class="kpi tone-green">
            <div class="label">30-day range</div>
            <div class="value small">${esc(F.usd(lo30, 0))} – ${esc(F.usd(hi30, 0))}</div>
            <span class="sub">30d momentum ${esc(F.pct(ch30, 1, true))} · 7d ${esc(F.pct(ch7, 1, true))}</span>
          </div>
          <div class="kpi">
            <div class="label">8-model mean · +1 day</div>
            <div class="value">${esc(F.usd(consensus1))}</div>
            <div class="delta ${pctClass(consensus1 - close)}">${esc(F.pct((consensus1 / close - 1) * 100, 2, true))} <span class="muted">vs spot</span></div>
            <span class="sub">Simple mean, not a trained ensemble · ${esc(F.usd(consMin, 0))}–${esc(F.usd(consMax, 0))}</span>
          </div>
        </div>

        <div class="section-head">
          <h3>Price history</h3>
          <span class="hint">Daily close · <span id="ov-range-label">${range ? "last " + range + " days" : "all " + daily.length + " bars"}</span> · hover or tap to inspect</span>
        </div>
        <div class="grid-2">
          <div class="panel">
            <div class="panel-head">
              <div><div class="panel-title">BTC/USD daily close</div><div class="panel-sub">${esc(F.dateLong(daily[start][0]))} → ${esc(F.dateLong(last[0]))} · ${daily.length - start} bars</div></div>
              <div class="seg" role="group" aria-label="Chart range">
                ${[90, 180, 365, 0].map((r) => '<button type="button" data-action="ov-range" data-range="' + r + '" aria-pressed="' + (range === r) + '">' + (r === 0 ? "All" : r === 365 ? "1Y" : r + "D") + "</button>").join("")}
              </div>
            </div>
            <div class="chart-legend" style="margin-bottom:6px"><span class="key"><i class="swatch" style="background:#26d4ee"></i>Close</span><span class="key"><i class="swatch" style="background:#f7931a"></i>SMA 50</span></div>
            ${priceChart}
          </div>

          <div class="panel">
            <div class="panel-head"><div class="panel-title">Market structure</div><span class="panel-sub">as of 25 Dec 2026</span></div>
            <div class="meta-grid">
              <div class="meta-item"><div class="k">Close vs SMA 50</div><div class="v ${pctClass(close - sma50)}">${esc(F.pct((close / sma50 - 1) * 100, 2, true))} <span class="muted">· ${esc(F.usd(sma50, 0))}</span></div></div>
              <div class="meta-item"><div class="k">Close vs SMA 200</div><div class="v ${sma200 === null ? "muted" : pctClass(close - sma200)}">${sma200 === null ? "—" : esc(F.pct((close / sma200 - 1) * 100, 2, true)) + " · " + esc(F.usd(sma200, 0))}</div></div>
              <div class="meta-item"><div class="k">Drawdown from 1Y high</div><div class="v down">${esc(F.pct(drawdown, 2))} <span class="muted">· high ${esc(F.usd(hi365, 0))}</span></div></div>
              <div class="meta-item"><div class="k">Momentum · 30d / 60d</div><div class="v"><span class="${pctClass(ch30)}">${esc(F.pct(ch30, 1, true))}</span> / <span class="${pctClass(ind.mom60[i] || 0)}">${ind.mom60[i] === null ? "—" : esc(F.pct(ind.mom60[i] * 100, 1, true))}</span></div></div>
              <div class="meta-item"><div class="k">Bollinger %B (20, 2)</div><div class="v">${ind.bb.pctB[i] === null ? "—" : esc(F.num(ind.bb.pctB[i] * 100, 1) + "%")} <span class="muted">· width ${ind.bb.width[i] === null ? "—" : esc(F.pct(ind.bb.width[i] * 100, 1))}</span></div></div>
              <div class="meta-item"><div class="k">ATR (14)</div><div class="v">${ind.atr14[i] === null ? "—" : esc(F.usd(ind.atr14[i], 0))} <span class="muted">· ${ind.atr14[i] === null ? "" : esc(F.pct((ind.atr14[i] / close) * 100, 2)) + " of price"}</span></div></div>
            </div>
            <div class="note info" style="margin-top:12px"><b>Computed in your browser.</b> RSI, MACD, Bollinger Bands, ATR, realized volatility and momentum are ported from <code>features/indicators.py</code> using only past data. The model forecasts are not produced here — they are the frozen outputs of the real Python pipeline for the 25 Dec snapshot.</div>
          </div>
        </div>

        <div class="section-head">
          <h3>Latest forecasts · +<span id="ov-h-label">${h}</span> day</h3>
          <span class="hint">Origin 25 Dec 2026 · close ${esc(F.usd(close))} · click a row to inspect it in the Prediction Center</span>
        </div>
        <div class="panel flush">
          <div class="toolbar" style="padding:13px 14px 0;margin-bottom:10px">
            <div class="seg" role="group" aria-label="Overview forecast horizon">
              ${[1, 7, 30].map((x) => '<button type="button" data-action="ov-horizon" data-horizon="' + x + '" aria-pressed="' + (h === x) + '">+' + x + "d</button>").join("")}
            </div>
            <div class="spacer"></div>
            <span class="panel-sub">Target dates: ${h === 1 ? "26 Dec 2026" : h === 7 ? "1 Jan 2027" : "24 Jan 2027"} · 80% prediction intervals from validation residuals</span>
          </div>
          <div class="table-wrap" style="border-left:0;border-right:0;border-bottom:0;border-radius:0 0 12px 12px">
            <table>
              <thead><tr><th>Model</th><th>Target date</th><th class="num">Predicted price</th><th class="num">Expected change</th><th class="num">80% interval</th><th class="num">Test RMSE / hit rate</th><th></th></tr></thead>
              <tbody>${forecastRows}</tbody>
            </table>
          </div>
        </div>
        <div class="note warn"><b>Read this honestly.</b> The “mean” is just an average of eight separate model outputs — there is no trained ensemble. In the reference walk-forward backtest no model meaningfully beat the naive baseline (price in h days = today’s close), so treat every forecast as a research artifact with wide uncertainty, not a trading signal or financial advice.</div>

        <div class="section-head"><h3>Run provenance</h3><span class="hint">frozen reference snapshot</span></div>
        <div class="panel">
          <div class="meta-grid" style="grid-template-columns:repeat(auto-fit,minmax(210px,1fr))">
            <div class="meta-item"><div class="k">Data</div><div class="v">${esc(snap.data.provider_label)} · ${esc(snap.data.rows.toLocaleString("en-US"))} daily bars</div></div>
            <div class="meta-item"><div class="k">Coverage</div><div class="v">${esc(snap.data.first_bar)} → ${esc(snap.data.last_bar)}</div></div>
            <div class="meta-item"><div class="k">Training run</div><div class="v">${esc(snap.run_id)} · ${esc(snap.code_version)}</div></div>
            <div class="meta-item"><div class="k">Artifacts generated</div><div class="v">${esc(snap.run_created_at || snap.generated_at)}</div></div>
            <div class="meta-item"><div class="k">Walk-forward backtest</div><div class="v">README reference run · ${esc(app.backtest.created_at)}</div></div>
            <div class="meta-item"><div class="k">Ledger seed</div><div class="v">${snap.ledger.length} hash-chained records · chain intact in Python</div></div>
          </div>
          <div class="note plain" style="margin-top:12px">Static demo architecture: real Python-trained artifacts and forecasts are bundled as JSON; charts, indicators and ledger hashing run locally in your browser. Refreshing market data, retraining models and writing to a shared ledger are <b>not live</b> in this demo — the ledger is stored only in your browser’s <code>localStorage</code>.</div>
        </div>
        <div style="margin-top:14px;display:flex;flex-wrap:wrap;gap:8px">
          <a class="btn btn-primary" href="https://github.com/Sidtyagi001/Bitcoin-Price-Prediction#quick-start" target="_blank" rel="noopener">Install &amp; run the full platform ↗</a>
          <a class="btn" href="https://github.com/Sidtyagi001/Bitcoin-Price-Prediction/tree/main/docs" target="_blank" rel="noopener">Docs &amp; usage guide ↗</a>
          <a class="btn btn-ghost" href="https://github.com/Sidtyagi001/Bitcoin-Price-Prediction" target="_blank" rel="noopener">Source on GitHub ↗</a>
        </div>
      </div>`;
    return { html };
  };

  V.market = function (app) {
    const F = app.fmt, esc = app.esc;
    const st = app.state;
    const interval = st.marketInterval, lookback = st.marketLookback;
    const full = app.getSeriesBars(interval);
    const ind = app.getIndicators(interval);
    const n = full.length, start = Math.max(0, n - lookback);
    const bars = full.slice(start);
    const sl = (arr) => arr.slice(start);
    const ov = st.marketOverlays;
    const i = n - 1;
    const overlays = [];
    if (ov.sma20) overlays.push({ key: "sma20", values: sl(ind.sma20), color: "#26d4ee" });
    if (ov.sma50) overlays.push({ key: "sma50", values: sl(ind.sma50), color: "#f7931a" });
    if (ov.ema12) overlays.push({ key: "ema12", values: sl(ind.ema12), color: "#ad95ff" });
    if (ov.ema26) overlays.push({ key: "ema26", values: sl(ind.ema26), color: "#1cc98a" });
    const band = ov.bb ? { upper: sl(ind.bb.upper), lower: sl(ind.bb.lower), color: "#26d4ee" } : null;
    const sma20s = sl(ind.sma20), sma50s = sl(ind.sma50), rsiS = sl(ind.rsi14), macdLine = sl(ind.macd.line), macdSig = sl(ind.macd.signal), macdHist = sl(ind.macd.hist);
    const labels = bars.map((b) => b[0]);
    const xFmt = (s) => F.axisDate(s, interval), fullDate = (s) => interval === "1h" || interval === "4h" ? String(s) : F.dateLong(s);
    const mainChart = app.charts.create("candle", {
      bars, overlays, band, showVolume: ov.volume,
      height: (w) => (w < 560 ? 330 : (w < 900 ? 380 : 430)),
      yFormat: F.compactUsd, xFormat: xFmt, volumeFormat: F.compactNum,
      ariaLabel: "BTC/USD " + interval + " candlestick chart",
      tip: (idx) => {
        const b = bars[idx], gi = start + idx, chg = (b[4] / b[1] - 1) * 100;
        let rows = "<b>" + esc(fullDate(b[0])) + " · " + esc(interval) + "</b>" +
          '<div class="trow"><span>Open</span><span>' + esc(F.usd(b[1])) + "</span></div>" +
          '<div class="trow"><span>High</span><span>' + esc(F.usd(b[2])) + "</span></div>" +
          '<div class="trow"><span>Low</span><span>' + esc(F.usd(b[3])) + "</span></div>" +
          '<div class="trow"><span>Close</span><span>' + esc(F.usd(b[4])) + "</span></div>" +
          '<div class="trow"><span>Change</span><span class="' + pctClass(chg) + '">' + esc(F.pct(chg, 2, true)) + "</span></div>" +
          '<div class="trow"><span>Volume</span><span>' + esc(F.compactNum(b[5])) + "</span></div>";
        if (F.num(sma50s[idx]) !== null) rows += '<div class="trow"><span>SMA 50</span><span>' + esc(F.usd(sma50s[idx])) + "</span></div>";
        if (F.num(sma20s[idx]) !== null && ov.bb) rows += '<div class="trow"><span>BB upper / lower</span><span>' + esc(F.usd(ind.bb.upper[gi], 0)) + " / " + esc(F.usd(ind.bb.lower[gi], 0)) + "</span></div>";
        return rows;
      },
    });
    const rsiChart = app.charts.create("line", {
      labels, height: (w) => (w < 560 ? 128 : 145), ariaLabel: "RSI 14",
      series: [{ name: "RSI14", values: rsiS, color: "#ad95ff", width: 1.7 }],
      yDomain: [0, 100], yTicks: 2, yFormat: (v) => String(Math.round(v)),
      refLines: [{ value: 70, label: "70 overbought", color: "#f65d73" }, { value: 30, label: "30 oversold", color: "#1cc98a" }],
      hideX: true, left: 32,
      tip: (idx) => { const gi = start + idx; return "<b>" + esc(fullDate(full[gi][0])) + "</b>" + '<div class="trow"><span>RSI (14)</span><span>' + (F.num(rsiS[idx]) === null ? "—" : esc(F.num(rsiS[idx], 2))) + "</span></div>"; },
    });
    const macdChart = app.charts.create("line", {
      labels, height: (w) => (w < 560 ? 128 : 145), ariaLabel: "MACD 12 26 9",
      series: [
        { name: "hist", values: macdHist, bars: true },
        { name: "macd", values: macdLine, color: "#26d4ee", width: 1.6 },
        { name: "signal", values: macdSig, color: "#f7931a", width: 1.4 },
      ],
      zeroLine: true, yTicks: 2, yFormat: (v) => F.compactSigned(v, 0), hideX: true, left: 40,
      tip: (idx) => {
        const gi = start + idx, val = (v) => F.num(v) === null ? "—" : F.num(v, 1);
        return "<b>" + esc(fullDate(full[gi][0])) + "</b>" +
          '<div class="trow"><span>MACD</span><span>' + esc(val(macdLine[idx])) + "</span></div>" +
          '<div class="trow"><span>Signal</span><span>' + esc(val(macdSig[idx])) + "</span></div>" +
          '<div class="trow"><span>Histogram</span><span class="' + pctClass(macdHist[idx]) + '">' + esc(val(macdHist[idx])) + "</span></div>";
      },
    });
    const chip = (k, v, cls) => '<div class="indicator-chip"><div class="k">' + k + '</div><div class="v ' + (cls || "") + '">' + v + "</div></div>";
    const lastBar = full[i], prevBar = full[i - 1] || lastBar;
    const weekChg = (lastBar[4] / prevBar[4] - 1) * 100;
    const coverageNote = interval === "1w"
      ? "Weekly candles are resampled in your browser from complete Monday–Sunday weeks of the daily snapshot (partial current week excluded)."
      : interval === "1d"
        ? "Daily candles come from the full 3,418-bar bundled snapshot (17 Aug 2017 → 25 Dec 2026)."
        : "The bundled " + interval + " sample covers the most recent 730 bars only; the full platform downloads deeper intraday history when installed.";
    const ivLabel = { "1h": "1-hour", "4h": "4-hour", "1d": "daily", "1w": "weekly" }[interval];
    const overlayDefs = [["sma20", "SMA 20", "#26d4ee"], ["sma50", "SMA 50", "#f7931a"], ["ema12", "EMA 12", "#ad95ff"], ["ema26", "EMA 26", "#1cc98a"], ["bb", "Bollinger (20, 2)", "#26d4ee"], ["volume", "Volume", "#8494ab"]];

    const html = `
      <div class="reveal">
        <div class="page-head">
          <h2>Market Analysis</h2>
          <p>${esc(ivLabel)} OHLCV candles with toggleable overlays and browser-computed indicators. The indicator math is the same causal logic the Python platform uses for features; nothing here peeks at future bars.</p>
        </div>
        <div class="toolbar">
          <div class="field auto"><span class="field-label">Interval</span><div class="seg" role="group" aria-label="Candle interval">${["1h", "4h", "1d", "1w"].map((x) => '<button type="button" data-action="market-interval" data-interval="' + x + '" aria-pressed="' + (interval === x) + '">' + x + "</button>").join("")}</div></div>
          <div class="field auto"><span class="field-label">Lookback (bars)</span><div class="seg" role="group" aria-label="Lookback bars">${[90, 180, 365, 730].map((x) => '<button type="button" data-action="market-lookback" data-lookback="' + x + '" aria-pressed="' + (lookback === x) + '">' + x + "</button>").join("")}</div></div>
          <div class="spacer"></div>
          <span class="pill pill-snapshot"><span class="pdot"></span> ${n - start} of ${n} bars shown</span>
        </div>

        <div class="panel">
          <div class="panel-head">
            <div><div class="panel-title">BTC/USD · ${esc(interval)} candles</div><div class="panel-sub">${esc(fullDate(bars[0][0]))} → ${esc(fullDate(bars[bars.length - 1][0]))} · last close <b class="${pctClass(weekChg)}">${esc(F.usd(lastBar[4]))}</b> (${esc(F.pct(weekChg, 2, true))} vs prior bar)</div></div>
            <div class="checks" role="group" aria-label="Chart overlays">
              ${overlayDefs.map(([key, label, color]) => '<label class="check"><input type="checkbox" data-action="market-overlay" data-overlay="' + key + '"' + (ov[key] ? " checked" : "") + '><i class="swatch" style="width:12px;height:3px;border-radius:2px;background:' + color + ';display:inline-block"></i>' + label + "</label>").join("")}
            </div>
          </div>
          ${mainChart}
          <div class="indicator-strip">
            ${chip("RSI (14)", F.num(rsiS[rsiS.length - 1]) === null ? "—" : F.num(rsiS[rsiS.length - 1], 1))}
            ${chip("MACD hist", macdHist[macdHist.length - 1] === null ? "—" : F.compactSigned(macdHist[macdHist.length - 1], 1), pctClass(macdHist[macdHist.length - 1]))}
            ${chip("ATR (14)", ind.atr14[i] === null ? "—" : F.usd(ind.atr14[i], 0))}
            ${chip("BB %B", ind.bb.pctB[i] === null ? "—" : F.num(ind.bb.pctB[i] * 100, 1) + "%")}
            ${chip("BB width", ind.bb.width[i] === null ? "—" : F.pct(ind.bb.width[i] * 100, 1))}
            ${chip("Volatility 20", ind.vol20[i] === null ? "—" : F.pct(ind.vol20[i] * 100, 1))}
            ${chip("Volatility 60", ind.vol60[i] === null ? "—" : F.pct(ind.vol60[i] * 100, 1))}
            ${chip("Momentum 20", ind.mom20[i] === null ? "—" : F.pct(ind.mom20[i] * 100, 1, true), pctClass(ind.mom20[i]))}
            ${chip("Momentum 60", ind.mom60[i] === null ? "—" : F.pct(ind.mom60[i] * 100, 1, true), pctClass(ind.mom60[i]))}
          </div>
        </div>

        <div class="mini-charts">
          <div class="mini-chart">
            <h4>RSI (14) <span>${rsiS[rsiS.length - 1] === null ? "—" : esc(F.num(rsiS[rsiS.length - 1], 1))}</span></h4>
            <div class="chart-legend" style="margin-bottom:2px"><span class="key"><i class="swatch" style="background:#ad95ff"></i>RSI</span><span class="key"><i class="swatch dash" style="color:#f65d73"></i>70</span><span class="key"><i class="swatch dash" style="color:#1cc98a"></i>30</span></div>
            ${rsiChart}
          </div>
          <div class="mini-chart">
            <h4>MACD (12, 26, 9) <span>${macdLine[macdLine.length - 1] === null ? "—" : esc(F.num(macdLine[macdLine.length - 1], 1))}</span></h4>
            <div class="chart-legend" style="margin-bottom:2px"><span class="key"><i class="swatch" style="background:#26d4ee"></i>MACD</span><span class="key"><i class="swatch" style="background:#f7931a"></i>Signal</span><span class="key"><i class="swatch box" style="background:#1cc98a"></i>Histogram</span></div>
            ${macdChart}
          </div>
        </div>
        <div class="note info"><b>About this data.</b> ${esc(coverageNote)} Intraday and weekly candles are used for inspection and indicator practice in this demo; the bundled model forecasts and backtests were trained and evaluated on daily bars only. Source: ${esc(app.series[interval] ? app.series[interval].source : "resampled from Binance daily bars")}.</div>
      </div>`;
    return { html };
  };

  V.forecast = function (app) {
    const F = app.fmt, esc = app.esc;
    const st = app.state;
    const h = st.forecastHorizon, modelKey = st.forecastModel;
    const all = app.snapshot.forecasts;
    const selected = all.find((f) => f.model === modelKey && f.horizon === h) || all.find((f) => f.horizon === h);
    const m = app.modelBy(selected.model, h);
    const modelForecasts = all.filter((f) => f.model === selected.model).sort((a, b) => a.horizon - b.horizon);
    const daily = app.series["1d"].bars;
    const hist = daily.slice(-90);
    const fcForChart = modelForecasts.map((f) => ({ horizon: f.horizon, label: f.label, target_date: f.target_date, predicted_price: f.predicted_price, interval_low: f.interval_low, interval_high: f.interval_high }));
    const fcChart = app.charts.create("forecast", {
      history: hist, forecasts: fcForChart, height: (w) => (w < 540 ? 270 : 340),
      xFormat: (s, kind) => kind === "forecast" ? F.monthDay(s) : F.monthDay(s) + (String(s).slice(0, 4) === String(hist[0][0]).slice(0, 4) && s === hist[0][0] ? " ’" + String(s).slice(2, 4) : ""),
      yFormat: F.compactUsd, ariaLabel: selected.label + " forecast path against recent BTC daily closes",
      tip: (idx) => {
        // rebuild points order identical to chart drawForecast
        const pts = [];
        for (const b of hist) pts.push({ kind: "history", date: b[0], close: b[4] });
        for (const f of fcForChart) pts.push({ kind: "forecast", date: f.target_date, value: f.predicted_price, low: f.interval_low, high: f.interval_high, horizon: f.horizon, label: f.label });
        pts.sort((a, b) => String(a.date).localeCompare(String(b.date)));
        const p = pts[idx];
        if (!p) return "";
        if (p.kind === "history") return "<b>" + esc(F.dateLong(p.date)) + "</b>" + '<div class="trow"><span>Close</span><span>' + esc(F.usd(p.close)) + "</span></div>";
        return "<b>" + esc(p.label) + " · +" + p.horizon + "d forecast</b>" +
          '<div class="trow"><span>Target</span><span>' + esc(F.dateLong(p.date)) + "</span></div>" +
          '<div class="trow"><span>Predicted</span><span>' + esc(F.usd(p.value)) + "</span></div>" +
          '<div class="trow"><span>80% interval</span><span>' + esc(F.usd(p.low, 0)) + "–" + esc(F.usd(p.high, 0)) + "</span></div>";
      },
    });
    const cards = modelForecasts.map((f) => {
      const active = f.horizon === h;
      const tone = f.expected_change_pct > 0 ? "positive" : (f.expected_change_pct < 0 ? "negative" : "");
      return '<button type="button" class="forecast-card ' + tone + (active ? " active" : "") + '" data-action="select-forecast-horizon" data-horizon="' + f.horizon + '" aria-pressed="' + active + '" style="text-align:left;cursor:pointer;color:inherit;font:inherit">' +
        '<div class="fc-top"><span class="fc-label">' + esc(f.label) + '</span><span class="fc-h">+' + f.horizon + 'd</span></div>' +
        '<div class="fc-price">' + esc(F.usd(f.predicted_price)) + "</div>" +
        '<div class="fc-change ' + pctClass(f.expected_change_pct) + '">' + esc(F.pct(f.expected_change_pct, 2, true)) + ' <span class="muted">vs ' + esc(F.usd(f.origin_close)) + "</span></div>" +
        '<div class="fc-range">Target <b>' + esc(F.dateLong(f.target_date)) + "</b><br>80% interval <b>" + esc(F.usd(f.interval_low, 0)) + " – " + esc(F.usd(f.interval_high, 0)) + "</b></div></button>";
    }).join("");
    const change = selected.expected_change_pct;
    const ledgerCount = app.snapshotLedgerFor(h).filter((f) => app.state.ledger.some((r) => r.model === f.model && Number(r.horizon) === h && r.origin_date === f.origin_date)).length;
    const ledgerTotal = all.filter((f) => f.horizon === h).length;
    const alreadyAll = ledgerCount >= ledgerTotal;
    const version = selected.model_version;
    const test = m.metrics.test;
    const rows = all.filter((f) => f.horizon === h).map((f) => {
      const isSel = f.model === selected.model;
      return '<tr class="clickable' + (isSel ? " selected" : "") + '" tabindex="0" role="button" data-action="select-forecast-model" data-model="' + esc(f.model) + '" aria-label="Select ' + esc(f.label) + '">' +
        '<td class="name">' + esc(f.label) + '</td><td class="num">' + esc(F.usd(f.predicted_price)) + "</td>" +
        '<td class="num ' + pctClass(f.expected_change_pct) + '">' + esc(F.pct(f.expected_change_pct, 2, true)) + "</td>" +
        '<td class="num">' + esc(F.usd(f.interval_low, 0)) + " – " + esc(F.usd(f.interval_high, 0)) + "</td>" +
        '<td class="num">' + esc(F.usd(f.interval_high, 0)) + " / " + esc(F.usd(f.interval_low, 0)) + "</td>" +
        '<td class="num">' + esc(f.kind === "sequence" ? F.pct(test.mape, 2) + " MAPE" : F.usd(test.rmse, 1) + " RMSE") + "</td>" +
        '<td class="nowrap">' + (isSel ? '<span class="warn-text">● Selected</span>' : '<span class="muted">Select</span>') + "</td></tr>";
    }).join("");
    const html = `
      <div class="reveal">
        <div class="page-head">
          <h2>AI Prediction Center</h2>
          <p>Real forecasts produced by the Python training pipeline for the 25 Dec 2026 snapshot: eight models, three horizons, 80% empirical prediction intervals. Pick a model and horizon to inspect its numbers.</p>
          <div class="demo-status"><span class="pill pill-violet">Real pipeline outputs</span><span class="pill pill-snapshot">Origin 25 Dec 2026 · close ${esc(F.usd(selected.origin_close))}</span><span class="pill pill-muted">Run ${esc(version)}</span></div>
        </div>
        <div class="toolbar">
          <div class="field" style="max-width:300px"><label for="forecast-model-select">Model</label>
            <select id="forecast-model-select" data-action="forecast-model">${all.filter((f) => f.horizon === h).map((f) => '<option value="' + esc(f.model) + '"' + (f.model === selected.model ? " selected" : "") + ">" + esc(f.label) + "</option>").join("")}</select>
          </div>
          <div class="field auto"><span class="field-label">Horizon</span><div class="seg" role="group" aria-label="Forecast horizon">${[1, 7, 30].map((x) => '<button type="button" data-action="select-forecast-horizon" data-horizon="' + x + '" aria-pressed="' + (h === x) + '">+' + x + "d</button>").join("")}</div></div>
          <div class="spacer"></div>
          <button type="button" class="btn btn-primary" data-action="record-forecasts"${alreadyAll ? ' disabled' : ""}>${alreadyAll ? "All " + ledgerTotal + " +" + h + "d forecasts recorded" : "Record " + (ledgerTotal - ledgerCount) + " new +" + h + "d forecasts in demo ledger"}</button>
        </div>

        <div class="forecast-cards">${cards}</div>
        <div class="grid-2">
          <div class="panel">
            <div class="panel-head"><div><div class="panel-title">${esc(selected.label)} · forecast path</div><div class="panel-sub">Last 90 daily closes (cyan) and the model’s +1d / +7d / +30d predictions with 80% intervals</div></div></div>
            <div class="chart-legend" style="margin-bottom:6px"><span class="key"><i class="swatch" style="background:#26d4ee"></i>Actual close</span><span class="key"><i class="swatch" style="background:#26d4ee"></i>+1d</span><span class="key"><i class="swatch" style="background:#ad95ff"></i>+7d</span><span class="key"><i class="swatch" style="background:#f7931a"></i>+30d</span></div>
            ${fcChart}
          </div>
          <div class="panel">
            <div class="panel-head"><div class="panel-title">Selected forecast</div><span class="pill pill-${selected.kind === "sequence" ? "violet" : "muted"}">${selected.kind === "sequence" ? "sequence model" : "tabular model"}</span></div>
            <div class="meta-grid">
              <div class="meta-item"><div class="k">Model</div><div class="v">${esc(selected.label)}</div></div>
              <div class="meta-item"><div class="k">Horizon</div><div class="v">+${h} day${h > 1 ? "s" : ""}</div></div>
              <div class="meta-item"><div class="k">Origin</div><div class="v">${esc(selected.origin_date)} · ${esc(F.usd(selected.origin_close))}</div></div>
              <div class="meta-item"><div class="k">Target date</div><div class="v">${esc(selected.target_date)}</div></div>
              <div class="meta-item"><div class="k">Predicted price</div><div class="v">${esc(F.usd(selected.predicted_price))}</div></div>
              <div class="meta-item"><div class="k">Expected change</div><div class="v ${pctClass(change)}">${esc(F.pct(change, 2, true))} · log return ${esc(F.num(selected.pred_log_return, 5))}</div></div>
              <div class="meta-item"><div class="k">80% prediction interval</div><div class="v">${esc(F.usd(selected.interval_low))} – ${esc(F.usd(selected.interval_high))}</div></div>
              <div class="meta-item"><div class="k">Model version</div><div class="v">${esc(version)} · seed ${esc(String(m.seed))}</div></div>
              <div class="meta-item"><div class="k">Input data until</div><div class="v">${esc(selected.input_data_until)} · ${esc(selected.data_status)}</div></div>
              <div class="meta-item"><div class="k">Data source</div><div class="v">${esc(selected.data_source)}</div></div>
            </div>
            <div class="note info" style="margin-top:10px"><b>Interval basis.</b> ${esc(selected.interval_basis)}. Backtest test slice: RMSE ${esc(F.usd(test.rmse, 1))}, MAE ${esc(F.usd(test.mae, 1))}, directional accuracy ${esc(F.pct(test.directional_accuracy * 100, 1))}.</div>
            <div class="note ${alreadyAll ? "success" : "warn"}" style="margin-top:8px"><b>Demo ledger:</b> ${ledgerCount} of ${ledgerTotal} +${h}d forecasts are currently in your browser ledger.${alreadyAll ? " Use “Reset to sample ledger” in section 07 to start over." : " Recording appends only missing rows, hashed with SHA-256 like <code>forecasting/tracker.py</code>, and saves only in this browser."}</div>
          </div>
        </div>

        <div class="section-head"><h3>All eight models · +${h} day</h3><span class="hint">Click a row to load it above · error column shows test RMSE for tabular models and test MAPE for sequence models</span></div>
        <div class="panel flush">
          <div class="table-wrap" style="border:0;border-radius:12px">
            <table>
              <thead><tr><th>Model</th><th class="num">Predicted</th><th class="num">Change vs spot</th><th class="num">80% interval</th><th class="num">80% band high / low</th><th class="num">Test error</th><th></th></tr></thead>
              <tbody>${rows}</tbody>
            </table>
          </div>
        </div>
        <div class="note warn"><b>What this is not.</b> The three horizons are independent models, not a single compounding path, and the interval is a validation-residual band, not a guarantee. No model meaningfully beat the naive baseline in the reference walk-forward backtest. Research and education only — not financial advice.</div>
      </div>`;
    return { html };
  };
})(window);
