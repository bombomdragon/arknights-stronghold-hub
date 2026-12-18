/**
 * 原生高分屏 Canvas 遥测图表：
 * 1. AI 价值估值 V(s) 与资金/商店等级双轨曲线（支持点击时间点跳转）
 * 2. Sim2Real 步耗时对比（ONNX 毫秒推理 vs OCR 读屏秒数）
 * 3. 演播纯净模式右侧精简实时遥测图
 */

function setupCanvas(canvas) {
  if (!canvas) return null;
  const rect = canvas.getBoundingClientRect();
  const w = Math.max(180, Math.floor(rect.width));
  const h = Math.max(110, Math.floor(rect.height));
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  if (canvas.width !== w * dpr || canvas.height !== h * dpr) {
    canvas.width = w * dpr;
    canvas.height = h * dpr;
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  return { ctx, w, h };
}

function drawEmptyNotice(ctx, w, h, text) {
  ctx.fillStyle = "#7D8FA8";
  ctx.font = '500 12px "Microsoft YaHei UI", sans-serif';
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(text, w / 2, h / 2);
  ctx.textAlign = "left";
  ctx.textBaseline = "alphabetic";
}

/**
 * 绘制 AI 估值 V(s) + 资金曲线，并标记当前播放游标与回合分隔。
 */
export function renderValueEconomyChart(canvas, session, currentEventIdx, onSeekEvent = null) {
  const setup = setupCanvas(canvas);
  if (!setup) return;
  const { ctx, w, h } = setup;
  const series = session?.decision_series || [];
  if (series.length < 2) {
    canvas._seriesMeta = null;
    canvas.style.cursor = "default";
    drawEmptyNotice(ctx, w, h, "当前会话暂无足够采购步数序列");
    return;
  }

  const pad = { l: 42, r: 34, t: 22, b: 24 };
  const pw = w - pad.l - pad.r;
  const ph = h - pad.t - pad.b;

  const vPts = series.map((d) => (typeof d.v === "number" ? d.v : null));
  const validV = vPts.filter((x) => x !== null);
  const mPts = series.map((d) => (typeof d.money === "number" ? d.money : null));
  const validM = mPts.filter((x) => x !== null);

  const vMin = validV.length ? Math.min(...validV) : 0;
  const vMax = validV.length ? Math.max(...validV) : 10;
  const vSpan = Math.max(1, vMax - vMin);
  const mMax = validM.length ? Math.max(10, ...validM) : 10;

  const xOf = (i) => pad.l + (i / (series.length - 1)) * pw;
  const yV = (val) => pad.t + ph - ((val - vMin) / vSpan) * ph;
  const yM = (val) => pad.t + ph - (Math.max(0, val) / mMax) * ph;

  // 网格线与回合切换竖线
  ctx.strokeStyle = "rgba(255,255,255,0.06)";
  ctx.lineWidth = 1;
  for (let g = 0; g <= 3; g += 1) {
    const gy = pad.t + (ph * g) / 3;
    ctx.beginPath();
    ctx.moveTo(pad.l, gy);
    ctx.lineTo(pad.l + pw, gy);
    ctx.stroke();
  }

  let prevRound = -1;
  const roundStep = series.length > 60 ? 2 : 1;
  ctx.font = '500 10px "Cascadia Mono", Consolas, monospace';
  series.forEach((d, i) => {
    if (d.round !== prevRound) {
      prevRound = d.round;
      const rx = xOf(i);
      ctx.strokeStyle = "rgba(40,199,224,0.12)";
      ctx.beginPath();
      ctx.moveTo(rx, pad.t);
      ctx.lineTo(rx, pad.t + ph);
      ctx.stroke();
      if (d.round % roundStep === 1 || d.round === 1) {
        ctx.fillStyle = "#6F829D";
        ctx.fillText(`R${d.round}`, Math.min(rx + 2, w - pad.r - 18), h - 7);
      }
    }
  });

  // 资金柱状底层（源石金半透明）
  const barW = Math.max(2, Math.min(7, pw / series.length - 1));
  ctx.fillStyle = "rgba(242, 173, 59, 0.24)";
  series.forEach((d, i) => {
    if (typeof d.money !== "number") return;
    const x = xOf(i) - barW / 2;
    const y = yM(d.money);
    ctx.fillRect(x, y, barW, pad.t + ph - y);
  });

  // 估值 V(s) 主曲线（PRTS 青）
  if (validV.length >= 2) {
    ctx.beginPath();
    let started = false;
    series.forEach((d, i) => {
      if (typeof d.v !== "number") return;
      const x = xOf(i);
      const y = yV(d.v);
      if (!started) {
        ctx.moveTo(x, y);
        started = true;
      } else {
        ctx.lineTo(x, y);
      }
    });
    ctx.strokeStyle = "#28C7E0";
    ctx.lineWidth = 2;
    ctx.stroke();

    // 纵轴刻度（左：V值）
    ctx.fillStyle = "#28C7E0";
    ctx.font = '500 10px "Cascadia Mono", Consolas, monospace';
    ctx.fillText(vMax.toFixed(1), 4, pad.t + 8);
    ctx.fillText(vMin.toFixed(1), 4, pad.t + ph);
  }

  // 右轴刻度（资金）
  ctx.fillStyle = "#F2AD3B";
  ctx.font = '500 10px "Cascadia Mono", Consolas, monospace';
  ctx.fillText(`${Math.round(mMax)}金`, w - pad.r + 4, pad.t + 8);
  ctx.fillText("0", w - pad.r + 12, pad.t + ph);

  // 图例
  ctx.fillStyle = "#A9B8CE";
  ctx.font = '500 11px "Microsoft YaHei UI", sans-serif';
  ctx.fillText("— 估值 V(s)", pad.l, 13);
  ctx.fillStyle = "#F2AD3B";
  ctx.fillText("■ 资金余额", pad.l + 82, 13);

  // 当前播放头游标
  let activeSeriesIdx = -1;
  for (let i = 0; i < series.length; i += 1) {
    if (series[i].event_idx <= currentEventIdx) activeSeriesIdx = i;
    else break;
  }
  if (activeSeriesIdx >= 0) {
    const pt = series[activeSeriesIdx];
    const cx = xOf(activeSeriesIdx);
    ctx.strokeStyle = "#EDF2F8";
    ctx.lineWidth = 1.25;
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(cx, pad.t);
    ctx.lineTo(cx, pad.t + ph);
    ctx.stroke();
    ctx.setLineDash([]);

    if (typeof pt.v === "number") {
      const cy = yV(pt.v);
      ctx.fillStyle = "#28C7E0";
      ctx.beginPath();
      ctx.arc(cx, cy, 4.2, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = "#0B0E13";
      ctx.lineWidth = 1.5;
      ctx.stroke();
    }
  }

  // 绑定点击跳转（单次绑定防重复）
  canvas._seriesMeta = { series, pad, pw, onSeekEvent };
  canvas.style.cursor = "pointer";
  if (!canvas._seekBound) {
    canvas._seekBound = true;
    canvas.addEventListener("click", (ev) => {
      const m = canvas._seriesMeta;
      if (!m || !m.onSeekEvent || m.series.length < 2) return;
      const rect = canvas.getBoundingClientRect();
      const relX = ev.clientX - rect.left - m.pad.l;
      const ratio = Math.max(0, Math.min(1, relX / Math.max(1, m.pw)));
      const idx = Math.round(ratio * (m.series.length - 1));
      const target = m.series[idx];
      if (target && typeof target.event_idx === "number") {
        m.onSeekEvent(target.event_idx);
      }
    });
  }
}

/**
 * 绘制 Sim2Real 步耗时对比：OCR 读屏（秒） vs ONNX 策略推理（毫秒）。
 */
export function renderLatencyChart(canvas, session, currentEventIdx, onSeekEvent = null) {
  const setup = setupCanvas(canvas);
  if (!setup) return;
  const { ctx, w, h } = setup;
  const rawSeries = (session?.decision_series || []).filter(
    (d) => typeof d.ocr_s === "number" || typeof d.infer_ms === "number"
  );
  if (rawSeries.length < 2) {
    canvas._latMeta = null;
    canvas.style.cursor = "default";
    drawEmptyNotice(ctx, w, h, "本场日志未记录 [决策耗时] 字段（较早版本日志）");
    return;
  }

  const pad = { l: 42, r: 42, t: 22, b: 22 };
  const pw = w - pad.l - pad.r;
  const ph = h - pad.t - pad.b;

  const maxOcr = Math.max(2.0, ...rawSeries.map((d) => Number(d.ocr_s || 0)));
  const maxInfer = Math.max(20.0, ...rawSeries.map((d) => Number(d.infer_ms || 0)));
  const xOf = (i) => pad.l + (i / (rawSeries.length - 1)) * pw;
  const yOcr = (v) => pad.t + ph - (v / maxOcr) * ph;
  const yInf = (v) => pad.t + ph - (v / maxInfer) * ph;

  ctx.strokeStyle = "rgba(255,255,255,0.06)";
  ctx.lineWidth = 1;
  for (let g = 0; g <= 3; g += 1) {
    const gy = pad.t + (ph * g) / 3;
    ctx.beginPath();
    ctx.moveTo(pad.l, gy);
    ctx.lineTo(pad.l + pw, gy);
    ctx.stroke();
  }

  // OCR 柱状（暖橙）
  const bw = Math.max(2, Math.min(8, pw / rawSeries.length - 1));
  ctx.fillStyle = "rgba(232, 150, 56, 0.38)";
  rawSeries.forEach((d, i) => {
    const val = Number(d.ocr_s || 0);
    const x = xOf(i) - bw / 2;
    const y = yOcr(val);
    ctx.fillRect(x, y, bw, pad.t + ph - y);
  });

  // ONNX 推理曲线（翡翠绿）
  ctx.beginPath();
  rawSeries.forEach((d, i) => {
    const x = xOf(i);
    const y = yInf(Number(d.infer_ms || 0));
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.strokeStyle = "#2EC486";
  ctx.lineWidth = 2;
  ctx.stroke();

  // 坐标与图例
  ctx.font = '500 10px "Cascadia Mono", Consolas, monospace';
  ctx.fillStyle = "#E89638";
  ctx.fillText(`${maxOcr.toFixed(1)}s`, 4, pad.t + 8);
  ctx.fillText("0s", 14, pad.t + ph);
  ctx.fillStyle = "#2EC486";
  ctx.fillText(`${Math.round(maxInfer)}ms`, w - pad.r + 4, pad.t + 8);
  ctx.fillText("0ms", w - pad.r + 4, pad.t + ph);

  ctx.font = '500 11px "Microsoft YaHei UI", sans-serif';
  ctx.fillStyle = "#E89638";
  ctx.fillText("■ OCR 读屏(秒)", pad.l, 13);
  ctx.fillStyle = "#2EC486";
  ctx.fillText("— ONNX 推理(毫秒)", pad.l + 106, 13);

  // 当前游标
  let activeIdx = -1;
  for (let i = 0; i < rawSeries.length; i += 1) {
    if (rawSeries[i].event_idx <= currentEventIdx) activeIdx = i;
    else break;
  }
  if (activeIdx >= 0) {
    const cx = xOf(activeIdx);
    ctx.strokeStyle = "#EDF2F8";
    ctx.lineWidth = 1.25;
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(cx, pad.t);
    ctx.lineTo(cx, pad.t + ph);
    ctx.stroke();
    ctx.setLineDash([]);
  }

  canvas._latMeta = { rawSeries, pad, pw, onSeekEvent };
  canvas.style.cursor = "pointer";
  if (!canvas._seekBound) {
    canvas._seekBound = true;
    canvas.addEventListener("click", (ev) => {
      const m = canvas._latMeta;
      if (!m || !m.onSeekEvent || m.rawSeries.length < 2) return;
      const rect = canvas.getBoundingClientRect();
      const relX = ev.clientX - rect.left - m.pad.l;
      const ratio = Math.max(0, Math.min(1, relX / Math.max(1, m.pw)));
      const idx = Math.round(ratio * (m.rawSeries.length - 1));
      const target = m.rawSeries[idx];
      if (target && typeof target.event_idx === "number") {
        m.onSeekEvent(target.event_idx);
      }
    });
  }
}
