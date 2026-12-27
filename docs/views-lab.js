/* Bitcoin AI static demo — views: Model Lab, Backtesting, Data Center, Ledger. */
(function (global) {
  "use strict";
  const V = global.BitcoinDemoViews = global.BitcoinDemoViews || {};

  function pctClass(v) { return v > 0 ? "up" : (v < 0 ? "down" : "muted"); }
  function rangeText(r) { return Array.isArray(r) ? r[0] + " → " + r[1] : (r || "—"); }

  /* ------------------------------ Model Laboratory ------------------------------ */
  V.models = function (app) {
    const F = app.fmt, esc = app.esc, st = app.state;
    const h = st.labHorizon, metricKey = st.labMetric;
    const models = app.snapshot.models.filter((m) => Number(m.horizon) === h);
    const defs = {
      rmse: { label: "RMSE", unit: "USD", lower: true, get: (t) => t.rmse, fmt: (v) => F.usd(v, 1) },
      mae: { label: "MAE", unit: "USD", lower: true, get: (t) => t.mae, fmt: (v) => F.usd(v, 1) },
      mape: { label: "MAPE %", unit: "%", lower: true, get: (t) => t.mape, fmt: (v) => F.pct(v, 2) },
      r2: { label: "R²", unit: "", lower: false, get: (t) => t.r2, fmt: (v) => F.num(v, 4) },
      dir: { label: "Directional accuracy", unit: "", lower: false, get: (t) => t.directional_accuracy * 100, fmt: (v) => F.pct(v, 1) },
    };
    const D = defs[metricKey] || defs.rmse;
    const val = (m) => D.get(m.metrics.test);
    const sorted = models.slice().sort((a, b) => D.lower ? val(a) - val(b) : val(b) - val(a));
    const best = sorted[0];
    let selected = models.find((m) => m.model === st.labModel);
    if (!selected) { selected = models.find((m) => m.model === "linear_regression") || models[0]; st.labModel = selected.model; }
    const vals = models.map(val);
    const maxAbs = Math.max.apply(null, vals.map(Math.abs).concat([1e-9]));
    const spread = Math.max.apply(null, vals) - Math.min.apply(null, vals);
    const naive = app.backtest.horizons[String(h)].results.find((r) => r.model === "naive");
    const bars = sorted.map((m) => {
      const v = val(m), w = Math.max(2, (Math.abs(v) / maxAbs) * 100);
      const isBest = m.model === best.model;
      return '<div class="hbar-row' + (isBest ? " best" : "") + '"><div class="hbar-label" title="' + esc(m.label) + '">' + esc(m.label) + '</div><div class="hbar-track"><div class="hbar-fill" style="width:' + w.toFixed(1) + '%"></div></div><div class="hbar-val">' + esc(D.fmt(v)) + "</div></div>";
    }).join("");
    const tableRows = sorted.map((m, idx) => {
      const t = m.metrics.test, isSel = m.model === selected.model, isBest = m.model === best.model;
      return '<tr class="clickable' + (isSel ? " selected" : "") + (isBest ? " best" : "") + '" tabindex="0" role="button" data-action="lab-select-model" data-model="' + esc(m.model) + '" aria-label="Inspect ' + esc(m.label) + '">' +
        '<td class="rank">' + (idx + 1) + '</td><td class="name">' + esc(m.label) + (isBest ? ' <span class="pill pill-warn">best ' + esc(D.label) + "</span>" : "") + "</td>" +
        '<td><span class="pill pill-' + (m.kind === "sequence" ? "violet" : "muted") + '">' + esc(m.kind) + "</span></td>" +
        '<td class="num">' + esc(F.usd(t.rmse, 1)) + '</td><td class="num">' + esc(F.usd(t.mae, 1)) + '</td><td class="num">' + esc(F.pct(t.mape, 2)) + "</td>" +
        '<td class="num">' + esc(F.num(t.r2, 4)) + '</td><td class="num">' + esc(F.pct(t.directional_accuracy * 100, 1)) + '</td><td class="num">' + esc(String(t.n)) + "</td>" +
        '<td class="nowrap">' + (isSel ? '<span class="warn-text">● Inspecting</span>' : '<span class="muted">Inspect</span>') + "</td></tr>";
    }).join("");
    const pEntries = Object.entries(selected.params || {});
    const paramsHtml = pEntries.length
      ? pEntries.map(([k, v]) => '<div class="meta-item"><div class="k">' + esc(k.replace(/_/g, " ")) + '</div><div class="v">' + esc(typeof v === "number" ? F.paramNum(v) : String(v)) + "</div></div>").join("")
      : '<div class="meta-item" style="grid-column:1/-1"><div class="k">Hyperparameters</div><div class="v">None — ordinary least squares on the standardized feature matrix, fitted inside each refit window.</div></div>';
    const fi = selected.feature_importance ? Object.entries(selected.feature_importance).map(([k, v]) => [k, Math.abs(Number(v))]).filter((x) => isFinite(x[1])).sort((a, b) => b[1] - a[1]).slice(0, 12) : [];
    const fiMax = fi.length ? fi[0][1] : 1;
    const fiHtml = selected.feature_importance_available && fi.length
      ? '<div class="attr-list">' + fi.map(([k, v]) => '<div class="attr-row"><div class="attr-name" title="' + esc(k) + '">' + esc(k) + '</div><div class="attr-track"><div class="attr-fill" style="width:' + Math.max(2, (v / fiMax) * 100).toFixed(1) + '%"></div></div><div class="attr-val">' + esc(F.paramNum(v)) + "</div></div>").join("") + "</div>"
      : '<div class="note plain" style="margin-top:0"><b>No stored feature importance for ' + esc(selected.label) + '.</b> The training pipeline records importances for tree ensembles, linear regression and boosting models. ' + (selected.kind === "sequence" ? "This is a PyTorch sequence model whose behavior is better read from its architecture, training window and test metrics." : "This model is inspected through its hyperparameters and test metrics.") + "</div>";
    const iv = selected.interval || {};
    const intervalMeta = iv.low_q !== undefined
      ? '<div class="meta-item"><div class="k">Interval residual quantiles</div><div class="v">low ' + esc(F.paramNum(iv.low_q)) + " · high " + esc(F.paramNum(iv.high_q)) + (iv.residual_std !== undefined ? " · σ " + esc(F.paramNum(iv.residual_std)) : "") + "</div></div>"
      : "";
    const paramNote = selected.kind === "sequence" ? "Sequence models consume the last " + app.snapshot.preprocessing.sequence_length + " bars as a 30-feature window and predict the forward log return." : "Tabular models consume one row of the 30 causal features built from the latest bar.";
    const fps = selected.feature_importance_available && fi.length ? fi[0][1] : fiMax;
    const metricOptions = [["rmse", "RMSE (lower is better)"], ["mae", "MAE (lower is better)"], ["mape", "MAPE % (lower is better)"], ["r2", "R² (higher is better)"], ["dir", "Directional accuracy (higher is better)"]];
    const html = `
      <div class="reveal">
        <div class="page-head">
          <h2>AI Model Laboratory</h2>
          <p>Compare the eight trained models on the held-out test slice (last 15% of each model’s supervised sample), then inspect one model’s hyperparameters, splits, timing and stored feature importances.</p>
          <div class="demo-status"><span class="pill pill-violet">Real holdout metrics</span><span class="pill pill-snapshot">24 trained artifacts · run ${esc(app.snapshot.run_id)}</span><span class="pill pill-muted">No retraining in this static demo</span></div>
        </div>
        <div class="toolbar">
          <div class="field auto"><span class="field-label">Horizon</span><div class="seg" role="group" aria-label="Lab horizon">${[1, 7, 30].map((x) => '<button type="button" data-action="lab-horizon" data-horizon="' + x + '" aria-pressed="' + (h === x) + '">+' + x + "d</button>").join("")}</div></div>
          <div class="field" style="max-width:280px"><label for="lab-metric">Ranking metric</label><select id="lab-metric" data-action="lab-metric">${metricOptions.map(([k, label]) => '<option value="' + k + '"' + (metricKey === k ? " selected" : "") + ">" + label + "</option>").join("")}</select></div>
          <div class="spacer"></div>
          <span class="pill pill-muted">${D.lower ? "Shortest bar wins" : "Longest bar wins"} · 8 models</span>
        </div>

        <div class="kpi-grid four">
          <div class="kpi"><div class="label">Top model · ${esc(D.label)} · +${h}d</div><div class="value small">${esc(best.label)}</div><div class="delta warn-text">${esc(D.fmt(val(best)))}</div><span class="sub">Holdout test slice · n = ${best.metrics.test.n}</span></div>
          <div class="kpi tone-cyan"><div class="label">Spread across 8 models</div><div class="value small">${esc(D.fmt(spread))}</div><span class="sub">${D.fmt(Math.min.apply(null, vals))} → ${D.fmt(Math.max.apply(null, vals))}</span></div>
          <div class="kpi tone-violet"><div class="label">Holdout test window</div><div class="value small">${esc(rangeText(best.test_range))}</div><span class="sub">Train ${rangeText(best.train_range)} · validation ${rangeText(best.validation_range)}</span></div>
          <div class="kpi tone-green"><div class="label">Naive walk-forward RMSE · +${h}d</div><div class="value small">${esc(F.usd(naive.rmse, 1))}</div><span class="sub">Context only — from the backtest, not the holdout test slice</span></div>
        </div>

        <div class="grid-2" style="margin-top:16px">
          <div class="panel">
            <div class="panel-head"><div><div class="panel-title">Leaderboard · ${esc(D.label)}</div><div class="panel-sub">+${h} day${h > 1 ? "s" : ""} · holdout test slice · ${D.lower ? "shorter is better" : "longer is better"}</div></div><span class="pill pill-warn">Best: ${esc(best.label)}</span></div>
            <div class="hbars">${bars}</div>
            <div class="note info" style="margin-top:12px"><b>Holdout test slice ≠ walk-forward backtest.</b> These numbers score the final saved models on the most recent 15% of their samples. The separate Backtesting Laboratory re-fits models repeatedly through time and compares them with the naive baseline; in that test no model meaningfully beat “price in h days = today’s close”.</div>
          </div>

          <div class="panel">
            <div class="panel-head"><div><div class="panel-title">${esc(selected.label)} · +${h}d inspector</div><div class="panel-sub">${esc(paramNote)}</div></div><span class="pill pill-${selected.kind === "sequence" ? "violet" : "muted"}">${esc(selected.kind)}</span></div>
            <div class="meta-grid">
              <div class="meta-item"><div class="k">Model key</div><div class="v">${esc(selected.model)}</div></div>
              <div class="meta-item"><div class="k">Artifact</div><div class="v">${esc(selected.artifact)} · ${esc(selected.artifact_format)}</div></div>
              <div class="meta-item"><div class="k">Samples · train / val / test</div><div class="v">${selected.n_train} / ${selected.n_validation} / ${selected.n_test}</div></div>
              <div class="meta-item"><div class="k">Seed</div><div class="v">${esc(String(selected.seed))}</div></div>
              <div class="meta-item"><div class="k">Fit time · train / full</div><div class="v">${selected.timing ? esc(F.paramNum(selected.timing.fit_train_s)) + " s / " + esc(F.paramNum(selected.timing.fit_full_s)) + " s" : "—"}</div></div>
              <div class="meta-item"><div class="k">Prediction time</div><div class="v">${selected.timing && selected.timing.predict_ms_per_row !== undefined ? esc(F.paramNum(selected.timing.predict_ms_per_row)) + " ms / row" : "—"}</div></div>
              <div class="meta-item"><div class="k">Interval coverage</div><div class="v">${esc(F.pct((iv.coverage || 0.8) * 100, 0))} · validation residuals</div></div>
              <div class="meta-item"><div class="k">Test directional accuracy</div><div class="v">${esc(F.pct(selected.metrics.test.directional_accuracy * 100, 1))} · MAPE ${esc(F.pct(selected.metrics.test.mape, 2))}</div></div>
              ${intervalMeta}
            </div>
          </div>
        </div>

        <div class="section-head"><h3>Hyperparameters &amp; stored importances</h3><span class="hint">from the saved artifact manifest</span></div>
        <div class="grid-2 even">
          <div class="panel">
            <div class="panel-title" style="margin-bottom:10px">Hyperparameters</div>
            <div class="param-grid">${paramsHtml}</div>
            <div class="note plain" style="margin-top:12px"><b>Artifact generated:</b> ${esc(selected.saved_at || "—")} · latest forecast target ${esc(selected.latest ? selected.latest.target_date : "—")} at ${esc(selected.latest ? F.usd(selected.latest.predicted_price) : "—")}.</div>
          </div>
          <div class="panel">
            <div class="panel-title" style="margin-bottom:3px">Top stored feature importances</div>
            <div class="panel-sub" style="margin-bottom:11px">${selected.feature_importance_available ? "Top 12 of " + Object.keys(selected.feature_importance || {}).length + " stored values" : "Not available for this model type"}</div>
            ${fiHtml}
          </div>
        </div>

        <div class="section-head"><h3>All models · +${h} day · holdout test metrics</h3><span class="hint">Click a row to inspect that model</span></div>
        <div class="panel flush">
          <div class="table-wrap" style="border:0;border-radius:12px">
            <table>
              <thead><tr><th>#</th><th>Model</th><th>Type</th><th class="num">RMSE</th><th class="num">MAE</th><th class="num">MAPE</th><th class="num">R²</th><th class="num">Dir. acc.</th><th class="num">n</th><th></th></tr></thead>
              <tbody>${tableRows}</tbody>
            </table>
          </div>
        </div>

        <div class="section-head"><h3>Feature schema · ${app.snapshot.preprocessing.feature_names.length} causal features</h3><span class="hint">computed only from data available at each origin bar</span></div>
        <div class="panel">
          <div class="checks">${app.snapshot.preprocessing.feature_names.map((f, i) => '<span class="pill pill-muted" title="Feature ' + (i + 1) + '">' + esc(f) + "</span>").join("")}</div>
          <div class="note info" style="margin-top:12px"><b>Target &amp; prediction rule.</b> Target: <code>${esc(app.snapshot.preprocessing.target)}</code>. Prediction: <code>${esc(app.snapshot.preprocessing.prediction_rule)}</code>. ${esc(app.snapshot.preprocessing.tabular_scaling)}. Sequence scaling: ${esc(app.snapshot.preprocessing.sequence_scaling)}.</div>
        </div>
      </div>`;
    return { html };
  };

  /* ------------------------------ Backtesting Laboratory ------------------------------ */
  V.backtest = function (app) {
    const F = app.fmt, esc = app.esc, st = app.state;
    const h = st.btHorizon, metricKey = st.btMetric;
    const H = app.backtest.horizons[String(h)];
    const defs = {
      rmse: { label: "RMSE", lower: true, get: (r) => r.rmse, fmt: (v) => F.usd(v, 1), desc: "Root mean squared error in USD — lower is better." },
      mae: { label: "MAE", lower: true, get: (r) => r.mae, fmt: (v) => F.usd(v, 1), desc: "Mean absolute error in USD — lower is better." },
      mape: { label: "MAPE", lower: true, get: (r) => r.mape_pct, fmt: (v) => F.pct(v, 2), desc: "Mean absolute percentage error — lower is better." },
      dir: { label: "Directional accuracy", lower: false, get: (r) => r.directional_accuracy * 100, fmt: (v) => F.pct(v, 1), desc: "Share of origins where predicted and actual moves had the same sign — higher is better; 50% is a coin flip." },
      vs: { label: "RMSE vs naive", lower: true, get: (r) => r.vs_naive_rmse_pct, fmt: (v) => F.pct(v, 1, true), desc: "RMSE relative to the naive baseline — negative beats naive; lower is better." },
    };
    const D = defs[metricKey] || defs.rmse;
    const results = H.results.slice();
    const sorted = results.slice().sort((a, b) => D.lower ? D.get(a) - D.get(b) : D.get(b) - D.get(a));
    const best = sorted[0];
    const modelSorted = sorted.filter((r) => r.type === "model");
    const bestModel = modelSorted[0];
    const naive = results.find((r) => r.model === "naive");
    const maxAbs = Math.max.apply(null, results.map((r) => Math.abs(D.get(r))).concat([1e-9]));
    const bars = sorted.map((r) => {
      const v = D.get(r), isBest = r.model === best.model, base = r.type === "baseline";
      return '<div class="hbar-row' + (isBest ? " best" : "") + (base && !isBest ? " baseline" : "") + '"><div class="hbar-label" title="' + esc(r.label) + '">' + esc(r.label) + (base ? " · base" : "") + '</div><div class="hbar-track"><div class="hbar-fill" style="width:' + Math.max(2, (Math.abs(v) / maxAbs) * 100).toFixed(1) + '%"></div></div><div class="hbar-val">' + esc(D.fmt(v)) + "</div></div>";
    }).join("");
    const tableRows = sorted.map((r, idx) => {
      const isBest = r.model === best.model, base = r.type === "baseline";
      return '<tr class="' + (isBest ? "best " : "") + (base ? "baseline" : "") + '"><td class="rank">' + (idx + 1) + '</td><td class="name">' + esc(r.label) + (isBest ? ' <span class="pill pill-warn">best</span>' : "") + '</td><td><span class="pill pill-' + (base ? "muted" : "violet") + '">' + esc(r.type) + "</span></td>" +
        '<td class="num">' + esc(F.usd(r.rmse, 1)) + '</td><td class="num">' + esc(F.usd(r.mae, 1)) + '</td><td class="num">' + esc(F.pct(r.mape_pct, 2)) + '</td><td class="num">' + esc(F.pct(r.directional_accuracy * 100, 1)) + '</td><td class="num ' + (r.vs_naive_rmse_pct < 0 ? "up" : (r.vs_naive_rmse_pct > 0 ? "down" : "muted")) + '">' + esc(F.pct(r.vs_naive_rmse_pct, 1, true)) + "</td></tr>";
    }).join("");
    const delta = (bestModel.rmse / naive.rmse - 1) * 100;
    const metricOptions = [["rmse", "RMSE"], ["mae", "MAE"], ["mape", "MAPE %"], ["dir", "Directional accuracy"], ["vs", "RMSE vs naive %"]];
    const refits = (H.tabular_refits || 0) + " tabular + " + (H.deep_refits || 0) + " deep refits";
    const verdict = delta <= -0.05 ? "slightly better than naive on RMSE" : (delta < 0 ? "essentially tied with naive (within 0.05%)" : "worse than naive on RMSE");
    const html = `
      <div class="reveal">
        <div class="page-head">
          <h2>Backtesting Laboratory</h2>
          <p>Leak-free walk-forward evaluation: at each origin the models are re-fitted using only past data, then asked to predict h days ahead. The naive baseline simply predicts today’s close, and beating it consistently is hard.</p>
          <div class="demo-status"><span class="pill pill-snapshot">README reference run · ${esc(app.backtest.created_at)}</span><span class="pill pill-muted">${esc(refits)} · ${esc(app.backtest.duration_s ? (app.backtest.duration_s / 60).toFixed(1) + " min" : "reference run")}</span></div>
        </div>
        <div class="toolbar">
          <div class="field auto"><span class="field-label">Horizon</span><div class="seg" role="group" aria-label="Backtest horizon">${[1, 7, 30].map((x) => '<button type="button" data-action="bt-horizon" data-horizon="' + x + '" aria-pressed="' + (h === x) + '">+' + x + "d</button>").join("")}</div></div>
          <div class="field" style="max-width:290px"><label for="bt-metric">Rank by</label><select id="bt-metric" data-action="bt-metric">${metricOptions.map(([k, label]) => '<option value="' + k + '"' + (metricKey === k ? " selected" : "") + ">" + label + "</option>").join("")}</select></div>
          <div class="spacer"></div>
          <span class="pill pill-muted">${D.lower ? "Lower is better" : "Higher is better"} · ${results.length} series</span>
        </div>

        <div class="kpi-grid four">
          <div class="kpi"><div class="label">Best · ${esc(D.label)} · +${h}d</div><div class="value small">${esc(best.label)}</div><div class="delta warn-text">${esc(D.fmt(D.get(best)))}</div><span class="sub">Across all ${results.length} models and baselines</span></div>
          <div class="kpi tone-violet"><div class="label">Best ML model · ${esc(D.label)}</div><div class="value small">${esc(bestModel.label)}</div><div class="delta muted">${esc(D.fmt(D.get(bestModel)))}</div><span class="sub">${esc(F.usd(bestModel.rmse, 1))} RMSE · ${esc(F.pct(bestModel.vs_naive_rmse_pct, 1, true))} vs naive RMSE</span></div>
          <div class="kpi tone-cyan"><div class="label">Naive baseline RMSE</div><div class="value">${esc(F.usd(naive.rmse, 1))}</div><span class="sub">MAE ${esc(F.usd(naive.mae, 1))} · MAPE ${esc(F.pct(naive.mape_pct, 2))} · dir. ${esc(F.pct(naive.directional_accuracy * 100, 1))}</span></div>
          <div class="kpi tone-green"><div class="label">Origins evaluated · +${h}d</div><div class="value">${Number(H.origins).toLocaleString("en-US")}</div><span class="sub">${esc(rangeText(H.origin_range))}</span></div>
        </div>

        <div class="grid-2" style="margin-top:16px">
          <div class="panel">
            <div class="panel-head"><div><div class="panel-title">${esc(D.label)} by series · +${h} day${h > 1 ? "s" : ""}</div><div class="panel-sub">${esc(D.desc)}</div></div><span class="pill pill-warn">Best: ${esc(best.label)}</span></div>
            <div class="hbars">${bars}</div>
            <div class="chart-legend" style="margin-top:11px"><span class="key"><i class="swatch box" style="background:#f7931a"></i>Best on this metric</span><span class="key"><i class="swatch box" style="background:#4d6079"></i>Baseline</span><span class="key"><i class="swatch box" style="background:#26d4ee"></i>ML model</span></div>
          </div>
          <div class="panel">
            <div class="panel-head"><div class="panel-title">How to read this</div><span class="panel-sub">+${h} day results</span></div>
            <div class="meta-grid">
              <div class="meta-item"><div class="k">Origin window</div><div class="v">${esc(rangeText(H.origin_range))}</div></div>
              <div class="meta-item"><div class="k">Origins</div><div class="v">${Number(H.origins).toLocaleString("en-US")} overlapping target dates</div></div>
              <div class="meta-item"><div class="k">Re-fits</div><div class="v">${esc(refits)}</div></div>
              <div class="meta-item"><div class="k">Baselines</div><div class="v">Naive (last price) · drift · linear trend (log price)</div></div>
            </div>
            <div class="note ${delta < 0 ? "info" : "warn"}" style="margin-top:12px"><b>Headline for +${h}d:</b> the best ML model on this run is <b>${esc(bestModel.label)}</b>, ${esc(verdict)}: ${esc(F.usd(bestModel.rmse, 1))} vs ${esc(F.usd(naive.rmse, 1))} (${esc(F.pct(bestModel.vs_naive_rmse_pct, 1, true))} RMSE). Its directional accuracy is ${esc(F.pct(bestModel.directional_accuracy * 100, 1))} and MAPE is ${esc(F.pct(bestModel.mape_pct, 2))}.</div>
            <div class="note plain"><b>Why overlapping origins?</b> Each daily origin is scored against the close h days later, so neighbouring forecasts share outcome windows. That gives more test points from limited history but makes the errors correlated — read the ranking as descriptive, not statistically decisive.</div>
            <div class="note plain"><b>Honest conclusion.</b> Across +1, +7 and +30 days no model meaningfully beats the naive baseline. Any apparent edge is small and not consistent across horizons or error measures. This is an evaluation platform, not a profitable trading strategy.</div>
          </div>
        </div>

        <div class="section-head"><h3>Full scoreboard · +${h} day</h3><span class="hint">Sorted by ${esc(D.label)} · 8 ML models + 3 baselines</span></div>
        <div class="panel flush">
          <div class="table-wrap" style="border:0;border-radius:12px">
            <table>
              <thead><tr><th>#</th><th>Series</th><th>Type</th><th class="num">RMSE</th><th class="num">MAE</th><th class="num">MAPE</th><th class="num">Dir. accuracy</th><th class="num">RMSE vs naive</th></tr></thead>
              <tbody>${tableRows}</tbody>
            </table>
          </div>
        </div>
        <div class="note info"><b>Source.</b> These walk-forward results are the project’s README reference run (created ${esc(app.backtest.created_at)}, duration ${esc(app.backtest.duration_s ? (app.backtest.duration_s / 60).toFixed(1) + " min" : "—")}). They are not recomputed in your browser; the demo could not train thousands of origins client-side. The bundled model artifacts used in sections 03–04 come from a separate local training run on the 25 Dec 2026 snapshot.</div>
      </div>`;
    return { html };
  };

  /* ------------------------------ Data Center ------------------------------ */
  V.data = function (app) {
    const F = app.fmt, esc = app.esc;
    const snap = app.snapshot;
    const d = snap.data;
    const daily = app.series["1d"].bars;
    let envViol = 0, posViol = 0, sortedOk = true, dup = 0;
    for (let i = 0; i < daily.length; i++) {
      const b = daily[i];
      if (b[2] < Math.max(b[1], b[4]) || b[3] > Math.min(b[1], b[4]) || b[2] < b[3]) envViol++;
      if (!(b[1] > 0 && b[2] > 0 && b[3] > 0 && b[4] > 0 && b[5] >= 0)) posViol++;
      if (i > 0) { if (daily[i - 1][0] >= b[0]) { sortedOk = false; if (daily[i - 1][0] === b[0]) dup++; } }
    }
    const expectedDays = Math.round((Date.parse(daily[daily.length - 1][0] + "T00:00:00Z") - Date.parse(daily[0][0] + "T00:00:00Z")) / 86400000) + 1;
    const gaps = expectedDays - daily.length;
    const weekly = app.getSeriesBars("1w");
    const check = (ok, text) => '<div class="file-row"><span>' + esc(text) + '</span><span class="' + (ok ? "up" : "down") + '">' + (ok ? "✓ pass" : "✗ " + "fail") + "</span></div>";
    const caches = [
      { iv: "1d", bars: daily, src: app.series["1d"].source, role: "Model inputs, overview, weekly resample" },
      { iv: "4h", bars: app.series["4h"].bars, src: app.series["4h"].source, role: "Market Analysis only" },
      { iv: "1h", bars: app.series["1h"].bars, src: app.series["1h"].source, role: "Market Analysis only" },
      { iv: "1w", bars: weekly, src: "Resampled in browser from 1d (complete Mon–Sun weeks)", role: "Market Analysis only" },
    ].map((c) => '<tr><td class="name">' + esc(c.iv) + '</td><td class="num">' + c.bars.length.toLocaleString("en-US") + '</td><td class="mono-cell">' + esc(String(c.bars[0][0])) + '</td><td class="mono-cell">' + esc(String(c.bars[c.bars.length - 1][0])) + '</td><td>' + esc(c.src) + '</td><td class="muted">' + esc(c.role) + "</td></tr>").join("");
    const tail = daily.slice(-10).map((b) => '<tr><td class="mono-cell">' + esc(b[0]) + '</td><td class="num">' + esc(F.usd(b[1])) + '</td><td class="num">' + esc(F.usd(b[2])) + '</td><td class="num">' + esc(F.usd(b[3])) + '</td><td class="num">' + esc(F.usd(b[4])) + '</td><td class="num">' + esc(F.num(b[5], 2)) + "</td></tr>").join("");
    const files = [
      ["sample/demo_snapshot.json", "Model manifest, 24 forecasts, 24 ledger records, config and preprocessing"],
      ["sample/btc_1d.json", "Daily OHLCV · 3,418 bars · 17 Aug 2017 → 25 Dec 2026"],
      ["sample/btc_4h.json", "4-hour OHLCV sample · 730 bars"],
      ["sample/btc_1h.json", "1-hour OHLCV sample · 730 bars"],
      ["sample/followup_daily.json", "Sample resolution bar · complete 26 Dec close (49,345.75) + partial 27 Dec bar"],
      ["sample/backtest.json", "README reference walk-forward results · 33 series across 3 horizons"],
    ].map(([name, desc]) => '<div class="file-row"><span>' + esc(name) + ' <span class="dim">— ' + esc(desc) + '</span></span><span><a href="' + esc(name) + '" target="_blank" rel="noopener">open ↗</a></span></div>').join("");
    const legacy = { rows: 2906, columns: 25, first: "2010-02-17", last: "2018-01-31", missing: 115, zeroRows: 181, firstNonZero: "2010-08-17", shaPrefix: "5fcd3a52e7ef" };
    const html = `
      <div class="reveal">
        <div class="page-head">
          <h2>Data Center</h2>
          <p>Where the demo’s numbers come from: the bundled OHLCV snapshot, integrity checks computed in your browser, the 30-feature preprocessing schema and the saved training-run provenance.</p>
          <div class="demo-status"><span class="pill pill-snapshot">Static bundle · no live network calls</span><span class="pill pill-muted">Snapshot end ${esc(snap.snapshot_end)}</span></div>
        </div>

        <div class="kpi-grid four">
          <div class="kpi"><div class="label">Active daily dataset</div><div class="value">${d.rows.toLocaleString("en-US")}</div><span class="sub">${esc(d.symbol)} · ${esc(d.interval)} · ${esc(d.provider_label)}</span></div>
          <div class="kpi tone-cyan"><div class="label">Coverage</div><div class="value small">${esc(d.first_bar)} → ${esc(d.last_bar)}</div><span class="sub">${((Date.parse(d.last_bar) - Date.parse(d.first_bar)) / 86400000 / 365.25).toFixed(1)} years · no missing daily bars</span></div>
          <div class="kpi tone-violet"><div class="label">Causal feature schema</div><div class="value">${snap.preprocessing.feature_names.length}</div><span class="sub">sequence length ${snap.preprocessing.sequence_length} · target forward log return</span></div>
          <div class="kpi tone-green"><div class="label">Trained artifacts</div><div class="value">${snap.models.length}</div><span class="sub">8 models × 3 horizons · no retraining in the static demo</span></div>
        </div>

        <div class="section-head"><h3>Bundled OHLCV snapshots</h3><span class="hint">daily drives everything; intraday and weekly are for Market Analysis</span></div>
        <div class="timeline-wrap panel flush">
          <div class="table-wrap" style="border:0;border-radius:12px">
            <table style="min-width:900px">
              <thead><tr><th>Interval</th><th class="num">Bars</th><th>First bar</th><th>Last bar</th><th>Source</th><th>Used for</th></tr></thead>
              <tbody>${caches}</tbody>
            </table>
          </div>
        </div>

        <div class="grid-2" style="margin-top:16px">
          <div class="panel">
            <div class="panel-head"><div class="panel-title">Snapshot provenance</div><span class="pill pill-cached">${esc(d.status)}</span></div>
            <div class="meta-grid">
              <div class="meta-item"><div class="k">Provider</div><div class="v">${esc(d.provider_label)}</div></div>
              <div class="meta-item"><div class="k">Symbol / pair</div><div class="v">${esc(d.symbol)} (BTCUSDT proxy)</div></div>
              <div class="meta-item"><div class="k">Fetched at</div><div class="v">${esc(d.fetched_at)}</div></div>
              <div class="meta-item"><div class="k">Snapshot cutoff</div><div class="v">${esc(app.series["1d"].snapshot_cutoff)} · captured ${esc(app.series["1d"].captured)}</div></div>
              <div class="meta-item"><div class="k">Training run</div><div class="v">${esc(snap.run_id)} · ${esc(snap.code_version)}</div></div>
              <div class="meta-item"><div class="k">Artifacts written</div><div class="v">${esc(snap.run_created_at || snap.generated_at)}</div></div>
              <div class="meta-item"><div class="k">OHLC available</div><div class="v">${d.has_ohlc ? "yes" : "no"} · missing bars ${d.missing_bars} · warnings ${(d.warnings || []).length}</div></div>
              <div class="meta-item"><div class="k">Ledger seed chain</div><div class="v">${snap.ledger_chain_ok ? "verified intact ✓" : "broken ✗"} · ${snap.ledger.length} records</div></div>
            </div>
            <div class="note info" style="margin-top:12px"><b>Intraday proxy.</b> 1h and 4h candles were downloaded from Binance Spot’s public BTCUSDT market and labelled BTC/USD as a proxy, matching the project’s data provider behavior. They are bundled only for chart inspection.</div>
          </div>
          <div class="panel">
            <div class="panel-head"><div class="panel-title">Integrity checks</div><span class="panel-sub">computed in your browser on all ${daily.length.toLocaleString("en-US")} daily bars</span></div>
            <div class="file-list">
              ${check(sortedOk, "Timestamps strictly increasing · " + dup + " duplicates")}
              ${check(envViol === 0, "OHLC envelope valid (high ≥ open/close ≥ low, high ≥ low) · " + envViol + " violations")}
              ${check(posViol === 0, "Positive OHLC prices and non-negative volume · " + posViol + " violations")}
              ${check(gaps === 0, "No calendar gaps between first and last daily bar · " + gaps + " missing")}
              ${check(weekly.length > 0, "Weekly resample produces " + weekly.length + " complete weeks")}
              ${check(snap.models.length === 24 && snap.forecasts.length === 24, "24 model artifacts and 24 matching forecasts present")}
            </div>
            <div class="note plain" style="margin-top:12px"><b>Preprocessing.</b> Target: <code>${esc(snap.preprocessing.target)}</code>. ${esc(snap.preprocessing.tabular_scaling)}. ${esc(snap.preprocessing.sequence_scaling)}. Splits: train ${snap.config.splits.train * 100}% / validation ${snap.config.splits.validation * 100}% / test ${snap.config.splits.test * 100}%, chronological and non-overlapping.</div>
          </div>
        </div>

        <div class="section-head"><h3>Feature schema</h3><span class="hint">exact order used by the trained models</span></div>
        <div class="panel">
          <div class="checks">${snap.preprocessing.feature_names.map((f, i) => '<span class="pill pill-muted"><span class="dim">' + String(i + 1).padStart(2, "0") + '</span> ' + esc(f) + "</span>").join("")}</div>
        </div>

        <div class="grid-2 even" style="margin-top:16px">
          <div class="panel">
            <div class="panel-head"><div class="panel-title">Raw daily bars · latest 10</div><span class="panel-sub">tail of sample/btc_1d.json</span></div>
            <div class="table-wrap">
              <table style="min-width:520px">
                <thead><tr><th>Date</th><th class="num">Open</th><th class="num">High</th><th class="num">Low</th><th class="num">Close</th><th class="num">Volume (BTC)</th></tr></thead>
                <tbody>${tail}</tbody>
              </table>
            </div>
            <div class="note plain" style="margin-top:11px"><b>Resolution sample.</b> <code>followup_daily.json</code> adds 26 Dec 2026 as a complete bar (O 49,907.11 · H 50,143.45 · L 48,688.00 · C 49,345.75) and 27 Dec as a clearly labelled partial bar. Only the complete bar is eligible for the demo resolution.</div>
          </div>
          <div class="panel">
            <div class="panel-head"><div class="panel-title">Bundled files</div><span class="panel-sub">all loaded relatively from <code>docs/</code></span></div>
            <div class="file-list">${files}</div>
          </div>
        </div>

        <div class="section-head"><h3>Legacy dataset · compatibility only</h3><span class="hint">never used for training, forecasts or backtests</span></div>
        <div class="panel">
          <div class="meta-grid" style="grid-template-columns:repeat(auto-fit,minmax(175px,1fr))">
            <div class="meta-item"><div class="k">Rows</div><div class="v">${legacy.rows.toLocaleString("en-US")} · ${legacy.columns} columns</div></div>
            <div class="meta-item"><div class="k">Date range</div><div class="v">${legacy.first} → ${legacy.last}</div></div>
            <div class="meta-item"><div class="k">Missing cells</div><div class="v">${legacy.missing}</div></div>
            <div class="meta-item"><div class="k">Zero-price rows</div><div class="v">${legacy.zeroRows} · first non-zero ${legacy.firstNonZero}</div></div>
            <div class="meta-item"><div class="k">SHA-256 prefix</div><div class="v">${legacy.shaPrefix}…</div></div>
          </div>
          <div class="note plain" style="margin-top:12px"><b>Why it is not used.</b> The project ships a separate older historical dataset with zero-price rows and a different column layout. The loader can still read it for comparison, but all active training, forecasts and backtests use the validated Binance daily snapshot shown above. Figures in this panel are the loader summary observed during the demo build.</div>
        </div>

        <div class="note warn"><b>What the static demo does not do.</b> It does not call Binance, retrain models, write a server-side database or place trades. Those belong to the installed Python platform. In this demo, “recording” and “resolving” forecasts update a SHA-256 hash-chained ledger held only in your browser’s <code>localStorage</code>; clearing site data resets it.</div>
      </div>`;
    return { html };
  };

  /* ------------------------------ Prediction vs Reality / Ledger ------------------------------ */
  V.ledger = function (app) {
    const F = app.fmt, esc = app.esc, st = app.state;
    const rows = st.ledger;
    const sum = app.core.ledgerSummary(rows);
    const chain = st.chain || { ok: null, broken: [] };
    const fu = app.followup;
    const completeBar = fu.bars.find((b) => b[0] === fu.complete_through) || fu.bars[0];
    const resolvable = rows.filter((r) => r.status === "pending" && r.target_date <= fu.complete_through).length;
    const filters = [["all", "All statuses"], ["pending", "Pending only"], ["resolved", "Resolved only"]];
    const shown = rows
      .filter((r) => st.ledgerFilter === "all" || r.status === st.ledgerFilter)
      .filter((r) => st.ledgerHorizon === "all" || Number(r.horizon) === Number(st.ledgerHorizon))
      .filter((r) => {
        const q = st.ledgerSearch.trim().toLowerCase();
        if (!q) return true;
        return [r.model_label, r.model, r.origin_date, r.target_date, r.status, String(r.id)].some((x) => String(x).toLowerCase().includes(q));
      })
      .sort((a, b) => Number(b.id) - Number(a.id));
    const trs = shown.map((r) => {
      const pending = r.status === "pending";
      const statusPill = '<span class="pill pill-' + (pending ? "pending" : "intact") + '">' + (pending ? "pending" : "resolved") + "</span>";
      const actual = pending ? '<span class="muted">—</span>' : esc(F.usd(r.actual_price)) + '<br><span class="dim" style="font-size:0.68rem">' + esc(r.actual_date) + "</span>";
      const err = pending ? '<span class="muted">—</span>' : esc(F.usd(r.abs_error, 1)) + '<br><span class="dim" style="font-size:0.68rem">' + esc(F.pct(r.pct_error, 2)) + "</span>";
      const dir = pending ? '<span class="muted">—</span>' : (r.directional_correct ? '<span class="up">correct ✓</span>' : '<span class="down">missed ✗</span>');
      return '<tr><td class="rank">#' + r.id + '</td><td class="name">' + esc(r.model_label) + '</td><td class="mono-cell">+' + r.horizon + 'd</td><td class="mono-cell">' + esc(r.origin_date) + '</td><td class="mono-cell">' + esc(r.target_date) + '</td><td class="num">' + esc(F.usd(r.origin_price)) + '</td><td class="num">' + esc(F.usd(r.predicted_price)) + '</td><td class="num">' + actual + '</td><td class="num">' + err + '</td><td>' + dir + '</td><td>' + statusPill + '</td><td class="hash" title="' + esc(r.record_hash) + '">' + esc(String(r.record_hash).slice(0, 10)) + '…</td></tr>';
    }).join("");
    const chainPill = chain.ok === true ? '<span class="pill pill-intact"><span class="pdot"></span> hash chain intact</span>' : (chain.ok === false ? '<span class="pill pill-broken"><span class="pdot"></span> chain broken at ' + esc(chain.broken.join(", ")) + "</span>" : '<span class="pill pill-muted">checking chain…</span>');
    const chainNote = chain.ok === true
      ? '<div class="note success"><b>Chain verified.</b> All ' + rows.length + ' records hash-link from the genesis hash. Any edit to a forecast field, insertion, deletion or reorder would break <code>prev_hash</code> / <code>record_hash</code> linkage. The hash covers the immutable forecast fields only, so resolving a pending row updates its actuals without invalidating the chain — exactly like <code>forecasting/tracker.py</code>.</div>'
      : (chain.ok === false ? '<div class="note danger"><b>Chain broken.</b> Records ' + esc(chain.broken.join(", ")) + ' do not match their expected hash. Use “Reset to sample ledger” to restore the seed ledger.</div>' : '<div class="note plain">Verifying the SHA-256 chain in your browser…</div>');
    const empty = '<div class="ledger-empty"><b>' + (rows.length === 0 ? "Your demo ledger is empty." : "No records match these filters.") + '</b>' + (rows.length === 0 ? "Record forecasts from the Prediction Center (section 03) or reset to the 24-record sample ledger." : "Adjust the status, horizon or search filters above.") + "</div>";
    const first = rows[0], last = rows[rows.length - 1];
    const html = `
      <div class="reveal">
        <div class="page-head">
          <h2>Prediction vs Reality</h2>
          <p>Every forecast is written to a tamper-evident ledger before the outcome is known. The 24 seed records are the real pipeline forecasts for 25 Dec 2026; new records and resolutions happen only in your browser, hashed with the same SHA-256 chain rule as the installed platform.</p>
          <div class="demo-status"><span class="pill pill-snapshot">Demo ledger · browser localStorage</span>${chainPill}<span class="pill pill-muted">Seed: ${app.snapshot.ledger.length} pending records</span></div>
        </div>

        <div class="kpi-grid five">
          <div class="kpi"><div class="label">Total records</div><div class="value">${sum.total}</div><span class="sub">${first ? "oldest #" + first.id + " → newest #" + last.id : "no records"}</span></div>
          <div class="kpi tone-violet"><div class="label">Pending</div><div class="value">${sum.pending}</div><span class="sub">target date not yet reached by a complete bar</span></div>
          <div class="kpi tone-green"><div class="label">Resolved</div><div class="value">${sum.resolved}</div><span class="sub">scored against the actual close</span></div>
          <div class="kpi tone-cyan"><div class="label">Mean absolute error</div><div class="value small">${sum.mae === null ? "—" : esc(F.usd(sum.mae))}</div><span class="sub">${sum.mape === null ? "resolve a forecast to populate" : "mean APE " + esc(F.pct(sum.mape, 2))}</span></div>
          <div class="kpi"><div class="label">Directional accuracy</div><div class="value small">${sum.directional_accuracy === null ? "—" : esc(F.pct(sum.directional_accuracy * 100, 1))}</div><span class="sub">resolved records whose direction was right</span></div>
        </div>

        <div class="section-head"><h3>Ledger actions</h3><span class="hint">sample bar: 26 Dec 2026 close ${esc(F.usd(completeBar[4]))}</span></div>
        <div class="panel">
          <div class="ledger-actions">
            <button type="button" class="btn btn-primary" data-action="ledger-resolve"${resolvable === 0 ? " disabled" : ""}>${resolvable === 0 ? "Sample bar already applied" : "Resolve " + resolvable + " pending +1d forecast" + (resolvable === 1 ? "" : "s") + " with sample bar"}</button>
            <button type="button" class="btn" data-action="ledger-verify">Verify hash chain</button>
            <button type="button" class="btn" data-action="ledger-export"${rows.length === 0 ? " disabled" : ""}>Export CSV</button>
            <button type="button" class="btn btn-ghost" data-action="ledger-reset">Reset to sample ledger</button>
            <button type="button" class="btn btn-ghost" data-action="ledger-clear"${rows.length === 0 ? " disabled" : ""}>Clear demo ledger</button>
          </div>
          <div class="note info"><b>How resolution works.</b> A pending forecast is resolved against the actual close on its target date, or the first later complete bar if that date has no bar yet. In this static demo the only extra complete bar is <b>${esc(fu.complete_through)}</b> (close <b>${esc(F.usd(completeBar[4]))}</b>, ${esc(F.pct((completeBar[4] / completeBar[1] - 1) * 100, 2, true))} on the day), so applying the sample bar resolves only the eight +1d forecasts. A partial 27 Dec bar is bundled but intentionally excluded. In the installed platform, resolving runs against freshly fetched daily closes on a schedule.</div>
          ${chainNote}
        </div>

        <div class="section-head"><h3>Records</h3><span class="hint">showing ${shown.length} of ${rows.length} · newest first</span></div>
        <div class="panel flush" style="padding:14px">
          <div class="filter-row">
            <div class="field" style="max-width:220px"><label for="ledger-status">Status</label><select id="ledger-status" data-action="ledger-filter">${filters.map(([v, label]) => '<option value="' + v + '"' + (st.ledgerFilter === v ? " selected" : "") + ">" + label + "</option>").join("")}</select></div>
            <div class="field" style="max-width:170px"><label for="ledger-horizon">Horizon</label><select id="ledger-horizon" data-action="ledger-horizon">${[["all", "All horizons"], ["1", "+1 day"], ["7", "+7 days"], ["30", "+30 days"]].map(([v, label]) => '<option value="' + v + '"' + (st.ledgerHorizon === v ? " selected" : "") + ">" + label + "</option>").join("")}</select></div>
            <div class="field" style="flex:1 1 190px;max-width:320px"><label for="ledger-search">Search</label><input id="ledger-search" data-action="ledger-search" type="search" value="${esc(st.ledgerSearch)}" placeholder="Model, date, id…" autocomplete="off" style="width:100%;min-height:40px;padding:8px 12px;color:#e1ebf8;border:1px solid var(--line);border-radius:10px;background:#0a1525;font-size:0.87rem"></div>
            <div class="spacer"></div>
            <span class="muted" style="font-size:0.74rem;padding-bottom:10px">${sum.resolved} resolved · ${sum.pending} pending</span>
          </div>
          ${shown.length ? '<div class="table-wrap"><table style="min-width:1020px"><thead><tr><th>ID</th><th>Model</th><th>Horizon</th><th>Origin</th><th>Target</th><th class="num">Origin price</th><th class="num">Predicted</th><th class="num">Actual</th><th class="num">Abs / % error</th><th>Direction</th><th>Status</th><th>Record hash</th></tr></thead><tbody>' + trs + "</tbody></table></div>" : empty}
        </div>
        <div class="note plain"><b>Demo boundary.</b> Seed records come from the real training run and verify against the real chain rule. Clicking “Record … forecasts” in the Prediction Center appends to this browser ledger only; there is no server, account or shared database, and other visitors never see your local changes. The CSV export mirrors the columns of the Python tracker’s ledger export.</div>
      </div>`;
    return {
      html,
      after: function (root) {
        const search = root.querySelector("#ledger-search");
        if (search && st.ledgerFocus && document.activeElement !== search) {
          search.focus();
          const v = search.value;
          try { search.setSelectionRange(v.length, v.length); } catch (e) { /* search inputs may not support setSelectionRange in some browsers */ }
          st.ledgerFocus = false;
        }
      },
    };
  };
})(window);
