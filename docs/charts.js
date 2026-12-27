/* Bitcoin AI static demo — self-contained responsive SVG charts. */
(function (global) {
  "use strict";

  let registry = {};
  let nextId = 0;
  let resizeObserver = null;
  const lastWidths = new WeakMap();
  const pendingFrames = new WeakMap();
  const FONT = 'ui-monospace, SFMono-Regular, Menlo, Consolas, monospace';

  const esc = (s) => String(s === null || s === undefined ? "" : s)
    .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;").replace(/'/g, "&#39;");
  const finite = (v) => typeof v === "number" && isFinite(v);
  const f1 = (v) => (Math.round(v * 10) / 10).toString();

  function create(kind, config, extraClass) {
    const id = "chart" + (nextId++);
    registry[id] = { kind, config };
    return '<div class="chart-box' + (extraClass ? " " + extraClass : "") + '" data-chart-id="' + id + '"></div>';
  }

  function reset() { registry = {}; nextId = 0; }

  function draw(el) {
    const entry = registry[el.dataset.chartId];
    if (!entry || !el.isConnected) return;
    const width = Math.max(220, Math.round(el.clientWidth || 640));
    const height = typeof entry.config.height === "function" ? entry.config.height(width) : (entry.config.height || 280);
    const res = entry.kind === "candle" ? drawCandle(entry.config, width, height)
      : entry.kind === "forecast" ? drawForecast(entry.config, width, height)
      : drawLine(entry.config, width, height);
    el.innerHTML = res.html + '<div class="chart-tip" aria-hidden="true"></div>';
    el._chartMeta = res.meta;
    bindHover(el, el.querySelector("svg"));
  }

  function mount(root) {
    if (!root) return;
    if (resizeObserver) resizeObserver.disconnect();
    const els = Array.from(root.querySelectorAll("[data-chart-id]"));
    els.forEach((el) => { lastWidths.set(el, Math.round(el.clientWidth || 0)); draw(el); });
    if (typeof ResizeObserver !== "undefined") {
      resizeObserver = new ResizeObserver((entries) => {
        for (const entry of entries) {
          const el = entry.target;
          const w = Math.round(entry.contentRect.width);
          if (w > 0 && lastWidths.get(el) !== w) {
            lastWidths.set(el, w);
            if (pendingFrames.get(el)) cancelAnimationFrame(pendingFrames.get(el));
            pendingFrames.set(el, requestAnimationFrame(() => { pendingFrames.delete(el); draw(el); }));
          }
        }
      });
      els.forEach((el) => resizeObserver.observe(el));
    }
  }

  function bindHover(el, svg) {
    const hit = svg && svg.querySelector(".chart-hit");
    if (!hit) return;
    const tip = el.querySelector(".chart-tip");
    const move = (evt) => {
      const meta = el._chartMeta;
      if (!meta || !tip) return;
      const rect = svg.getBoundingClientRect();
      const vbW = svg.viewBox.baseVal.width || rect.width;
      const px = (evt.clientX - rect.left) * (vbW / rect.width);
      const ratio = Math.max(0, Math.min(1, (px - meta.left) / Math.max(1, meta.plotW)));
      const index = meta.indexAt(ratio);
      if (index === null || index === undefined || index < 0 || index >= meta.count) { tip.classList.remove("show"); return; }
      tip.innerHTML = meta.tip(index);
      tip.classList.add("show");
      const boxRect = el.getBoundingClientRect();
      const tipW = tip.offsetWidth || 160, tipH = tip.offsetHeight || 60;
      let left = evt.clientX - boxRect.left + 14;
      if (left + tipW > boxRect.width - 4) left = evt.clientX - boxRect.left - tipW - 14;
      left = Math.max(4, Math.min(boxRect.width - tipW - 4, left));
      let top = evt.clientY - boxRect.top - tipH - 10;
      if (top < 4) top = evt.clientY - boxRect.top + 16;
      top = Math.max(4, Math.min(boxRect.height - tipH - 4, top));
      tip.style.left = left + "px"; tip.style.top = top + "px";
      const cross = svg.querySelector(".chart-crosshair");
      if (cross) {
        const x = meta.xForIndex ? meta.xForIndex(index) : meta.left + ratio * meta.plotW;
        cross.setAttribute("x1", f1(x)); cross.setAttribute("x2", f1(x)); cross.style.opacity = "1";
        const dot = svg.querySelector(".chart-cross-dot");
        if (dot && meta.yForIndex) {
          const y = meta.yForIndex(index);
          if (finite(y)) { dot.setAttribute("cx", f1(x)); dot.setAttribute("cy", f1(y)); dot.style.opacity = "1"; }
          else dot.style.opacity = "0";
        }
      }
    };
    const leave = () => {
      if (tip) tip.classList.remove("show");
      const cross = svg.querySelector(".chart-crosshair"); if (cross) cross.style.opacity = "0";
      const dot = svg.querySelector(".chart-cross-dot"); if (dot) dot.style.opacity = "0";
    };
    hit.addEventListener("pointermove", move);
    hit.addEventListener("pointerdown", move);
    hit.addEventListener("pointerleave", leave);
    hit.addEventListener("pointercancel", leave);
  }

  function pickIndices(count, maxTicks) {
    if (count <= 1) return [0];
    const out = [];
    const n = Math.min(maxTicks, count);
    for (let k = 0; k < n; k++) out.push(Math.round((k * (count - 1)) / (n - 1)));
    return Array.from(new Set(out));
  }

  function gridSvg(o) {
    let out = "";
    for (let t = 0; t <= o.yTicks; t++) {
      const v = o.yMin + ((o.yMax - o.yMin) * t) / o.yTicks;
      const y = o.bottom - (o.plotH * t) / o.yTicks;
      out += '<line x1="' + o.left + '" x2="' + (o.left + o.plotW) + '" y1="' + f1(y) + '" y2="' + f1(y) + '" stroke="#1a2c44" stroke-width="1"' + (t === 0 ? '' : ' stroke-dasharray="2 5" stroke-opacity="0.75"') + '/>';
      out += '<text x="' + (o.left - 7) + '" y="' + f1(y + 3.5) + '" text-anchor="end" font-size="' + o.font + '" fill="#72849c" font-family="' + FONT + '">' + esc(o.yFormat(v)) + '</text>';
    }
    const labelY = (o.labelBottom === undefined ? o.bottom : o.labelBottom) + 18;
    if (o.xLabels) for (const xl of o.xLabels) {
      out += '<text x="' + f1(xl.x) + '" y="' + f1(labelY) + '" text-anchor="' + (xl.anchor || "middle") + '" font-size="' + o.font + '" fill="#72849c" font-family="' + FONT + '">' + esc(xl.label) + '</text>';
    }
    return out;
  }

  function xLabelsFor(labels, left, plotW, count, width, fmt) {
    const maxTicks = width < 480 ? 3 : (width < 760 ? 4 : 6);
    const idxs = pickIndices(count, maxTicks);
    return idxs.map((i, k) => ({
      x: left + (count <= 1 ? plotW / 2 : (plotW * i) / (count - 1)),
      label: fmt ? fmt(labels[i], i) : String(labels[i]),
      anchor: k === 0 && idxs.length > 1 ? "start" : (k === idxs.length - 1 && idxs.length > 1 ? "end" : "middle"),
    }));
  }

  function drawLine(config, width, height) {
    const labels = config.labels || [];
    const series = (config.series || []).filter((s) => s && s.values);
    const n = labels.length;
    if (!n) return { html: '<div class="chart-empty">No data in this range.</div>', meta: null };
    const compact = width < 520;
    const m = { left: config.left !== undefined ? config.left : (compact ? 46 : 58), right: 12, top: config.top || 14, bottom: config.hideX ? 10 : 25 };
    const plotW = width - m.left - m.right, plotH = height - m.top - m.bottom;
    let vals = [];
    for (const s of series) for (const v of s.values) if (finite(v)) vals.push(v);
    if (config.refLines) for (const r of config.refLines) vals.push(r.value);
    if (config.zeroLine || series.some((s) => s.bars)) vals.push(0);
    if (config.yDomain) vals = config.yDomain.slice();
    if (!vals.length) return { html: '<div class="chart-empty">No data in this range.</div>', meta: null };
    let yMin = Math.min.apply(null, vals), yMax = Math.max.apply(null, vals);
    if (config.yDomain) { yMin = config.yDomain[0]; yMax = config.yDomain[1]; }
    else {
      if (yMin === yMax) { const e = Math.abs(yMin) * 0.02 || 1; yMin -= e; yMax += e; }
      const pad = (yMax - yMin) * (config.pad === undefined ? 0.08 : config.pad);
      yMin -= pad; yMax += pad;
      if (config.includeZero && yMin > 0) yMin = 0;
    }
    const yScale = (v) => m.top + plotH - ((v - yMin) / (yMax - yMin)) * plotH;
    const xScale = (i) => m.left + (n <= 1 ? plotW / 2 : (plotW * i) / (n - 1));
    const yFormat = config.yFormat || ((v) => String(Math.round(v * 100) / 100));
    const xLabels = config.hideX ? null : (config.xLabels
      ? config.xLabels.map((l, k) => ({ x: m.left + (plotW * k) / Math.max(1, config.xLabels.length - 1), label: l, anchor: k === 0 ? "start" : (k === config.xLabels.length - 1 ? "end" : "middle") }))
      : xLabelsFor(labels, m.left, plotW, n, width, config.xFormat));
    const font = compact ? 10.5 : 11;
    let svg = '<svg viewBox="0 0 ' + width + ' ' + height + '" width="100%" height="' + height + '" role="img" aria-label="' + esc(config.ariaLabel || "Line chart") + '">';
    svg += '<defs>';
    series.forEach((s) => { if (s.area) svg += '<linearGradient id="ln' + nextId + '-' + s.name.replace(/[^a-z0-9]/gi, "") + '" x1="0" x2="0" y1="0" y2="1"><stop offset="0%" stop-color="' + s.color + '" stop-opacity="0.3"/><stop offset="100%" stop-color="' + s.color + '" stop-opacity="0"/></linearGradient>'; });
    svg += '</defs>';
    svg += gridSvg({ left: m.left, bottom: m.top + plotH, plotW, plotH, yMin, yMax, yTicks: config.yTicks || 4, xLabels, yFormat, font });
    if (config.refLines) for (const r of config.refLines) {
      const y = yScale(r.value);
      svg += '<line x1="' + m.left + '" x2="' + (m.left + plotW) + '" y1="' + f1(y) + '" y2="' + f1(y) + '" stroke="' + (r.color || "#5d6e86") + '" stroke-width="1" stroke-dasharray="4 4" opacity="0.8"/>';
      if (r.label && width > 440) svg += '<text x="' + (m.left + plotW - 3) + '" y="' + f1(y - 4) + '" text-anchor="end" font-size="9.5" fill="' + (r.color || "#7d8fa8") + '" font-family="' + FONT + '">' + esc(r.label) + '</text>';
    }
    if (config.zeroLine || series.some((s) => s.bars)) {
      const y = yScale(0);
      svg += '<line x1="' + m.left + '" x2="' + (m.left + plotW) + '" y1="' + f1(y) + '" y2="' + f1(y) + '" stroke="#3a506e" stroke-width="1"/>';
    }
    series.forEach((s) => {
      if (s.bars) {
        const bw = Math.max(1.2, Math.min(9, (plotW / Math.max(1, n)) * 0.68));
        const zeroY = yScale(0);
        for (let i = 0; i < n; i++) {
          const v = s.values[i]; if (!finite(v)) continue;
          const y = yScale(v), top = Math.min(y, zeroY), hgt = Math.max(1, Math.abs(y - zeroY));
          const col = typeof s.color === "function" ? s.color(v, i) : (v >= 0 ? "#1cc98a" : "#f65d73");
          svg += '<rect x="' + f1(xScale(i) - bw / 2) + '" y="' + f1(top) + '" width="' + f1(bw) + '" height="' + f1(hgt) + '" fill="' + col + '" opacity="0.78"/>';
        }
        return;
      }
      let d = "", areaD = "", seg = [];
      const baseY = m.top + plotH;
      const flush = () => {
        if (!seg.length) return;
        if (s.area) areaD += "M" + f1(seg[0][0]) + "," + f1(baseY) + " " + seg.map((p) => "L" + f1(p[0]) + "," + f1(p[1])).join(" ") + " L" + f1(seg[seg.length - 1][0]) + "," + f1(baseY) + " Z ";
        seg = [];
      };
      for (let i = 0; i < n; i++) {
        const v = s.values[i];
        if (!finite(v)) { flush(); continue; }
        const x = xScale(i), y = yScale(v);
        d += (seg.length ? " L" : "M") + f1(x) + "," + f1(y);
        seg.push([x, y]);
      }
      flush();
      if (s.area && areaD) svg += '<path d="' + areaD.trim() + '" fill="url(#ln' + nextId + '-' + s.name.replace(/[^a-z0-9]/gi, "") + ')"/>';
      if (d) svg += '<path d="' + d + '" fill="none" stroke="' + s.color + '" stroke-width="' + (s.width || 2) + '" stroke-linejoin="round" stroke-linecap="round"' + (s.dash ? ' stroke-dasharray="' + s.dash + '"' : '') + ' opacity="' + (s.opacity === undefined ? 1 : s.opacity) + '"/>';
      if (s.points) for (let i = 0; i < n; i++) {
        const v = s.values[i]; if (!finite(v)) continue;
        svg += '<circle cx="' + f1(xScale(i)) + '" cy="' + f1(yScale(v)) + '" r="' + (s.pointRadius || 3.2) + '" fill="' + (s.pointFill || "#07101d") + '" stroke="' + s.color + '" stroke-width="2"/>';
      }
    });
    svg += '<line class="chart-crosshair" x1="0" x2="0" y1="' + m.top + '" y2="' + (m.top + plotH) + '" stroke="#9db2cc" stroke-width="1" stroke-dasharray="3 4" opacity="0" pointer-events="none"/>';
    svg += '<rect class="chart-hit" x="' + m.left + '" y="' + m.top + '" width="' + plotW + '" height="' + plotH + '" fill="transparent" style="cursor:crosshair"/>';
    svg += '</svg>';
    return { html: svg, meta: { left: m.left, plotW, count: n, tip: config.tip, indexAt: (ratio) => Math.round(ratio * (n - 1)) } };
  }

  function drawCandle(config, width, height) {
    const bars = config.bars || [], n = bars.length;
    if (!n) return { html: '<div class="chart-empty">No data in this range.</div>', meta: null };
    const compact = width < 520;
    const m = { left: compact ? 46 : 58, right: 10, top: 14, bottom: 25 };
    const plotW = width - m.left - m.right, totalH = height - m.top - m.bottom;
    const volH = config.showVolume ? Math.max(34, Math.round(totalH * 0.16)) : 0;
    const gap = config.showVolume ? 10 : 0;
    const priceH = totalH - volH - gap;
    let lows = [], highs = [];
    for (let i = 0; i < n; i++) { lows.push(bars[i][3]); highs.push(bars[i][2]); }
    for (const ov of (config.overlays || [])) for (const v of ov.values) if (finite(v)) { lows.push(v); highs.push(v); }
    if (config.band) {
      for (const k of ["upper", "lower"]) for (const v of config.band[k]) if (finite(v)) { lows.push(v); highs.push(v); }
    }
    let yMin = Math.min.apply(null, lows), yMax = Math.max.apply(null, highs);
    const pad = (yMax - yMin) * 0.06 || 1; yMin -= pad; yMax += pad;
    const priceBottom = m.top + priceH, volTop = priceBottom + gap;
    const y = (v) => priceBottom - ((v - yMin) / (yMax - yMin)) * priceH;
    const step = plotW / n, cw = Math.max(0.7, Math.min(11, step * 0.62));
    const xc = (i) => m.left + (i + 0.5) * step;
    const yFormat = config.yFormat || ((v) => "$" + Math.round(v).toLocaleString("en-US"));
    const maxTicks = width < 480 ? 3 : (width < 760 ? 4 : 6);
    const idxs = pickIndices(n, maxTicks);
    const xLabels = idxs.map((i, k) => ({ x: xc(i), anchor: k === 0 ? "start" : (k === idxs.length - 1 ? "end" : "middle"), label: config.xFormat ? config.xFormat(bars[i][0], i) : String(bars[i][0]) }));
    const font = compact ? 10.5 : 11;
    let svg = '<svg viewBox="0 0 ' + width + ' ' + height + '" width="100%" height="' + height + '" role="img" aria-label="' + esc(config.ariaLabel || "Candlestick chart") + '">';
    svg += gridSvg({ left: m.left, bottom: priceBottom, labelBottom: config.showVolume ? m.top + totalH : priceBottom, plotW, plotH: priceH, yMin, yMax, yTicks: compact ? 4 : 5, xLabels, yFormat, font });
    // Bollinger band
    if (config.band) {
      const up = config.band.upper, lo = config.band.lower;
      let polyTop = [], polyBot = [];
      for (let i = 0; i < n; i++) { if (finite(up[i]) && finite(lo[i])) { polyTop.push(f1(xc(i)) + "," + f1(y(up[i]))); polyBot.push(f1(xc(i)) + "," + f1(y(lo[i]))); } }
      if (polyTop.length) {
        svg += '<polygon points="' + polyTop.join(" ") + " " + polyBot.reverse().join(" ") + '" fill="rgba(38,212,238,0.065)" stroke="none"/>';
        for (const arr of [up, lo]) {
          let d = "";
          for (let i = 0; i < n; i++) if (finite(arr[i])) d += (d && finite(arr[i - 1]) ? " L" : "M") + f1(xc(i)) + "," + f1(y(arr[i]));
          svg += '<path d="' + d + '" fill="none" stroke="' + (config.band.color || "#26d4ee") + '" stroke-width="1.2" stroke-dasharray="4 4" opacity="0.7"/>';
        }
      }
    }
    // candles
    const thin = step < 1.4;
    for (let i = 0; i < n; i++) {
      const b = bars[i], o = b[1], h = b[2], l = b[3], c = b[4];
      const up = c >= o, col = up ? "#1cc98a" : "#f65d73";
      const x = xc(i), yo = y(o), yc = y(c), top = Math.min(yo, yc), bh = Math.max(thin ? 0.8 : 1, Math.abs(yc - yo));
      svg += '<line x1="' + f1(x) + '" x2="' + f1(x) + '" y1="' + f1(y(h)) + '" y2="' + f1(y(l)) + '" stroke="' + col + '" stroke-width="' + (thin ? 0.7 : 1) + '" opacity="0.82"/>';
      svg += '<rect x="' + f1(x - cw / 2) + '" y="' + f1(top) + '" width="' + f1(cw) + '" height="' + f1(bh) + '" fill="' + (up && !thin ? "#0b1a2a" : col) + '" stroke="' + col + '" stroke-width="' + (thin ? 0.5 : 1) + '"/>';
    }
    // overlays
    for (const ov of (config.overlays || [])) {
      let d = "";
      for (let i = 0; i < n; i++) if (finite(ov.values[i])) d += (d && finite(ov.values[i - 1]) ? " L" : "M") + f1(xc(i)) + "," + f1(y(ov.values[i]));
      if (d) svg += '<path d="' + d + '" fill="none" stroke="' + ov.color + '" stroke-width="' + (ov.width || 1.5) + '" stroke-linejoin="round" stroke-linecap="round" opacity="' + (ov.opacity === undefined ? 0.95 : ov.opacity) + '"' + (ov.dash ? ' stroke-dasharray="' + ov.dash + '"' : '') + '/>';
    }
    // volume
    let volMax = 0;
    if (config.showVolume) {
      for (let i = 0; i < n; i++) volMax = Math.max(volMax, bars[i][5]);
      svg += '<line x1="' + m.left + '" x2="' + (m.left + plotW) + '" y1="' + volTop + '" y2="' + volTop + '" stroke="#1a2c44" stroke-width="1"/>';
      const bw = Math.max(0.8, Math.min(8, step * 0.62));
      for (let i = 0; i < n; i++) {
        const b = bars[i], vh = volMax ? Math.max(0.6, (b[5] / volMax) * volH) : 0;
        svg += '<rect x="' + f1(xc(i) - bw / 2) + '" y="' + f1(volTop + volH - vh) + '" width="' + f1(bw) + '" height="' + f1(vh) + '" fill="' + (b[4] >= b[1] ? "#1cc98a" : "#f65d73") + '" opacity="0.36"/>';
      }
      svg += '<text x="' + (m.left + 3) + '" y="' + (volTop + 11) + '" font-size="9.5" fill="#60738c" font-family="' + FONT + '">VOLUME · max ' + esc(config.volumeFormat ? config.volumeFormat(volMax) : Math.round(volMax).toLocaleString("en-US")) + '</text>';
    }
    svg += '<line class="chart-crosshair" x1="0" x2="0" y1="' + m.top + '" y2="' + (m.top + totalH) + '" stroke="#9db2cc" stroke-width="1" stroke-dasharray="3 4" opacity="0" pointer-events="none"/>';
    svg += '<circle class="chart-cross-dot" cx="0" cy="0" r="3.5" fill="#fff" stroke="#07101d" stroke-width="1.5" opacity="0" pointer-events="none"/>';
    svg += '<rect class="chart-hit" x="' + m.left + '" y="' + m.top + '" width="' + plotW + '" height="' + totalH + '" fill="transparent" style="cursor:crosshair"/>';
    svg += '</svg>';
    const lastX = xc(n - 1), yClose = y(bars[n - 1][4]);
    return { html: svg, meta: {
      left: m.left, plotW, count: n, tip: config.tip,
      indexAt: (ratio) => Math.max(0, Math.min(n - 1, Math.floor(ratio * n))),
      xForIndex: (i) => xc(i), yForIndex: (i) => y(bars[i][4]),
    } };
  }

  function drawForecast(config, width, height) {
    const hist = config.history || [], fcs = config.forecasts || [];
    const points = [];
    for (const h of hist) points.push({ kind: "history", date: h[0], close: h[4] });
    for (const f of fcs) points.push({ kind: "forecast", date: f.target_date, value: f.predicted_price, low: f.interval_low, high: f.interval_high, horizon: f.horizon, label: f.label });
    points.sort((a, b) => String(a.date).localeCompare(String(b.date)));
    const n = points.length;
    if (!n) return { html: '<div class="chart-empty">No history to chart.</div>', meta: null };
    const compact = width < 520;
    const m = { left: compact ? 46 : 58, right: 14, top: 16, bottom: 25 };
    const plotW = width - m.left - m.right, plotH = height - m.top - m.bottom;
    const vals = [];
    for (const p of points) {
      if (p.kind === "history") vals.push(p.close);
      else { vals.push(p.value); if (finite(p.low)) vals.push(p.low); if (finite(p.high)) vals.push(p.high); }
    }
    let yMin = Math.min.apply(null, vals), yMax = Math.max.apply(null, vals);
    if (yMin === yMax) { yMin -= 1; yMax += 1; }
    const pad = (yMax - yMin) * 0.08; yMin -= pad; yMax += pad;
    const y = (v) => m.top + plotH - ((v - yMin) / (yMax - yMin)) * plotH;
    const x = (i) => m.left + (n <= 1 ? plotW / 2 : (plotW * i) / (n - 1));
    const yFormat = config.yFormat || ((v) => "$" + Math.round(v).toLocaleString("en-US"));
    const font = compact ? 10.5 : 11;
    const firstFc = points.findIndex((p) => p.kind === "forecast");
    const originIdx = firstFc > 0 ? firstFc - 1 : 0;
    const fmt = config.xFormat || ((s) => String(s));
    const tickIdxs = compact ? [0, originIdx, n - 1] : [0, Math.floor(originIdx / 2), originIdx, n - 1];
    const xLabels = Array.from(new Set(tickIdxs)).filter((v) => v >= 0).map((i, k, arr) => ({ x: x(i), label: fmt(points[i].date, points[i].kind), anchor: k === 0 ? "start" : (k === arr.length - 1 ? "end" : "middle") }));
    let svg = '<svg viewBox="0 0 ' + width + ' ' + height + '" width="100%" height="' + height + '" role="img" aria-label="' + esc(config.ariaLabel || "Forecast chart") + '">';
    svg += '<defs><linearGradient id="fcArea' + nextId + '" x1="0" x2="0" y1="0" y2="1"><stop offset="0%" stop-color="#26d4ee" stop-opacity="0.25"/><stop offset="100%" stop-color="#26d4ee" stop-opacity="0"/></linearGradient></defs>';
    svg += gridSvg({ left: m.left, bottom: m.top + plotH, plotW, plotH, yMin, yMax, yTicks: 4, xLabels, yFormat, font });
    // history area + line
    let d = "", areaD = "";
    for (let i = 0; i <= originIdx; i++) {
      if (points[i].kind !== "history") continue;
      const px = x(i), py = y(points[i].close);
      d += (d ? " L" : "M") + f1(px) + "," + f1(py);
      areaD += (areaD ? " L" : "M") + f1(px) + "," + f1(py);
    }
    if (areaD) {
      svg += '<path d="' + areaD + " L" + f1(x(originIdx)) + "," + f1(m.top + plotH) + " L" + f1(x(0)) + "," + f1(m.top + plotH) + ' Z" fill="url(#fcArea' + nextId + ')"/>';
      svg += '<path d="' + d + '" fill="none" stroke="#26d4ee" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>';
    }
    // origin marker line
    svg += '<line x1="' + f1(x(originIdx)) + '" x2="' + f1(x(originIdx)) + '" y1="' + m.top + '" y2="' + (m.top + plotH) + '" stroke="#f7931a" stroke-width="1.2" stroke-dasharray="4 4" opacity="0.85"/>';
    if (!compact) svg += '<text x="' + f1(x(originIdx) + 5) + '" y="' + (m.top + 11) + '" font-size="10" fill="#ffb347" font-family="' + FONT + '">origin ' + esc(String(points[originIdx].date).slice(0, 10)) + '</text>';
    // forecast connectors and error bars
    let prevX = x(originIdx), prevY = y(points[originIdx].close || 0);
    const fcColors = { 1: "#26d4ee", 7: "#ad95ff", 30: "#f7931a" };
    for (let i = originIdx + 1; i < n; i++) {
      const p = points[i]; if (p.kind !== "forecast") continue;
      const col = fcColors[p.horizon] || "#f7931a";
      const px = x(i), py = y(p.value);
      svg += '<line x1="' + f1(prevX) + '" y1="' + f1(prevY) + '" x2="' + f1(px) + '" y2="' + f1(py) + '" stroke="' + col + '" stroke-width="1.4" stroke-dasharray="4 4" opacity="0.72"/>';
      if (finite(p.low) && finite(p.high)) {
        const yl = y(p.low), yh = y(p.high), cap = 5;
        svg += '<line x1="' + f1(px) + '" y1="' + f1(yh) + '" x2="' + f1(px) + '" y2="' + f1(yl) + '" stroke="' + col + '" stroke-width="1.6" opacity="0.9"/>';
        svg += '<line x1="' + f1(px - cap) + '" y1="' + f1(yh) + '" x2="' + f1(px + cap) + '" y2="' + f1(yh) + '" stroke="' + col + '" stroke-width="1.6"/>';
        svg += '<line x1="' + f1(px - cap) + '" y1="' + f1(yl) + '" x2="' + f1(px + cap) + '" y2="' + f1(yl) + '" stroke="' + col + '" stroke-width="1.6"/>';
      }
      svg += '<circle cx="' + f1(px) + '" cy="' + f1(py) + '" r="4" fill="#07101d" stroke="' + col + '" stroke-width="2.2"/>';
      prevX = px; prevY = py;
    }
    svg += '<line class="chart-crosshair" x1="0" x2="0" y1="' + m.top + '" y2="' + (m.top + plotH) + '" stroke="#9db2cc" stroke-width="1" stroke-dasharray="3 4" opacity="0" pointer-events="none"/>';
    svg += '<rect class="chart-hit" x="' + m.left + '" y="' + m.top + '" width="' + plotW + '" height="' + plotH + '" fill="transparent" style="cursor:crosshair"/>';
    svg += '</svg>';
    return { html: svg, meta: {
      left: m.left, plotW, count: n, tip: config.tip,
      indexAt: (ratio) => Math.round(ratio * (n - 1)),
      xForIndex: (i) => x(i),
      yForIndex: (i) => y(points[i].kind === "history" ? points[i].close : points[i].value),
    } };
  }

  global.BitcoinDemoCharts = { create, reset, mount };
})(window);
