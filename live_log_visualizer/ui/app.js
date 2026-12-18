/**
 * PRTS 实机日志可视化演示台 — 主控编排脚本
 * 负责加载会话、驱动 7×4 战术舞台与 Canvas 遥测图表、实时尾随（Live Tail）、
 * 实机截图帧同步、演播纯净模式（H 键）、拖拽导入与 PNG/Markdown 导出。
 */

import { exportStageSnapshotPng, renderTacticalStage } from "./board_stage.js";
import { renderLatencyChart, renderValueEconomyChart } from "./charts.js";
import {
  CATEGORY_META,
  buildRoundIndex,
  computeEventDelayMs,
  createSessionSyncController,
  escapeHtml,
  filterEvents,
  findNextHighlightIndex,
  findNextPlayableIndex,
  formatDuration,
  formatTimeShort,
  generateMarkdownReport,
  resolvePlaybackStartIndex,
} from "./playback.js";

const appState = {
  meta: null,
  sessionsList: [],
  session: null,
  currentIdx: 0,
  playing: false,
  playTimer: null,
  speed: 1,
  skipWait: true,
  slowHighlight: true,
  activeTab: "events",
  eventFilter: "all",
  eventQuery: "",
  rawQuery: "",
  rawLevel: "all",
  selectedCellKey: null,
  liveTail: false,
  liveTimer: null,
  liveFrameKey: null,
  liveFrameTs: 0,
  forceShowLastCheck: false,
  cinemaMode: false,
};

const $ = (id) => document.getElementById(id);

const dom = {
  sessionSelect: $("sessionSelect"),
  btnOverview: $("btnOverview"),
  btnLiveTail: $("btnLiveTail"),
  liveTailLabel: $("liveTailLabel"),
  btnUpload: $("btnUpload"),
  btnExportPng: $("btnExportPng"),
  btnExportMd: $("btnExportMd"),
  btnCinema: $("btnCinema"),

  chipMap: $("chipMap"),
  chipStrategy: $("chipStrategy"),
  chipModel: $("chipModel"),
  chipPosture: $("chipPosture"),
  kpiRound: $("kpiRound"),
  kpiMoney: $("kpiMoney"),
  kpiLevel: $("kpiLevel"),
  kpiHp: $("kpiHp"),
  kpiInfer: $("kpiInfer"),
  kpiOcr: $("kpiOcr"),
  kpiVal: $("kpiVal"),

  leftGates: $("leftGates"),
  rightGates: $("rightGates"),
  routeSvg: $("routeSvg"),
  boardGrid: $("boardGrid"),
  shopStrip: $("shopStrip"),
  shopRowLabel: $("shopRowLabel"),
  boardCountLabel: $("boardCountLabel"),
  benchStrip: $("benchStrip"),
  covenantStrip: $("covenantStrip"),

  spotlight: $("spotlightBar"),
  spotlightCat: $("spotlightCat"),
  spotlightTitle: $("spotlightTitle"),
  spotlightDetail: $("spotlightDetail"),
  spotlightTime: $("spotlightTime"),
  unitInspector: $("unitInspector"),

  tabEventsCount: $("tabEventsCount"),
  tabFrameBadge: $("tabFrameBadge"),
  filterPills: $("filterPills"),
  eventSearch: $("eventSearch"),
  eventFeed: $("eventFeed"),
  cinemaBottomTitle: $("cinemaBottomTitle"),
  cinemaChart: $("cinemaChart"),
  cinemaFrameImg: $("cinemaFrameImg"),
  cinemaLatSummary: $("cinemaLatSummary"),
  chartValue: $("chartValue"),
  chartLatency: $("chartLatency"),
  kpiGrid: $("kpiGrid"),

  frameEmpty: $("frameEmpty"),
  frameImg: $("frameImg"),
  frameCaptionText: $("frameCaptionText"),
  frameTsBadge: $("frameTsBadge"),
  frameMetaBox: $("frameMetaBox"),
  btnJumpTrace: $("btnJumpTrace"),
  btnShowLastCheck: $("btnShowLastCheck"),

  rawSearch: $("rawSearch"),
  rawLevelFilter: $("rawLevelFilter"),
  rawLogView: $("rawLogView"),

  btnPrev: $("btnPrev"),
  btnPlay: $("btnPlay"),
  btnNext: $("btnNext"),
  btnNextHighlight: $("btnNextHighlight"),
  roundPills: $("roundPills"),
  timelineRange: $("timelineRange"),
  scrubberCounter: $("scrubberCounter"),
  speedSelect: $("speedSelect"),
  chkSkipWait: $("chkSkipWait"),
  chkSlowHl: $("chkSlowHl"),

  dlgUpload: $("dlgUpload"),
  dropZone: $("dropZone"),
  fileInput: $("fileInput"),
  pasteLogInput: $("pasteLogInput"),
  btnParsePaste: $("btnParsePaste"),

  dlgOverview: $("dlgOverview"),
  overviewSummary: $("overviewSummary"),
  overviewTableBody: $("overviewTableBody"),
  toastBanner: $("toastBanner"),
};

let toastTimer = null;
function showToast(msg) {
  dom.toastBanner.textContent = msg;
  dom.toastBanner.classList.add("is-visible");
  if (toastTimer) clearTimeout(toastTimer);
  toastTimer = setTimeout(() => dom.toastBanner.classList.remove("is-visible"), 2600);
}

async function fetchJson(url, opts) {
  const resp = await fetch(url, opts);
  const data = await resp.json();
  if (!resp.ok) {
    throw new Error(data?.error || `请求失败（HTTP ${resp.status}）`);
  }
  return data;
}

function populateSessionSelect(sessions, currentId) {
  const featured = sessions.filter((s) => s.is_featured);
  const minor = sessions.filter((s) => !s.is_featured);
  const buildOpt = (s) => {
    const tag = s.has_frames ? "[实机图] " : s.source_id.startsWith("upload::") ? "[导入] " : "";
    const meta = `R${s.max_round} / ${s.total_steps}步` + (s.avg_infer_ms != null ? ` / ${s.avg_infer_ms}ms` : "");
    return `<option value="${escapeHtml(s.session_id)}">${escapeHtml(tag + s.title)}（${meta}）</option>`;
  };
  let html = "";
  if (featured.length) {
    html += `<optgroup label="精选完整实机对局与截图轨迹（${featured.length}）">${featured.map(buildOpt).join("")}</optgroup>`;
  }
  if (minor.length) {
    html += `<optgroup label="短时调试与自检记录（${minor.length}）">${minor.map(buildOpt).join("")}</optgroup>`;
  }
  dom.sessionSelect.innerHTML = html || `<option value="">未发现实机日志</option>`;
  if (currentId) {
    dom.sessionSelect.value = currentId;
  }
}

function renderOverviewTable() {
  const list = appState.sessionsList || [];
  const featuredCnt = list.filter((s) => s.is_featured).length;
  const frameCnt = list.filter((s) => s.has_frames).length;
  dom.overviewSummary.textContent = `共发现 ${list.length} 场实机记录（精选完整对局 ${featuredCnt} 场，含同步实机截图轨迹 ${frameCnt} 场）。点击任意一行即可立即载入演示。`;

  const curId = appState.session?.session_id;
  dom.overviewTableBody.innerHTML = list
    .map((s) => {
      const cls = s.session_id === curId ? "is-current" : "";
      const mapText = s.map_id ? `${s.map_id.toUpperCase()} ${s.map_name || ""}` : "未锁定";
      const verText = s.verify_accuracy_pct != null ? `${s.verify_accuracy_pct}%` : "-";
      const latText =
        s.avg_infer_ms != null || s.avg_ocr_s != null
          ? `${s.avg_infer_ms ?? "-"}ms / ${s.avg_ocr_s ?? "-"}s`
          : "-";
      const badge = s.has_frames ? `<span class="tab-badge" style="color:#9beeff;margin-left:4px;">${s.frame_count}图</span>` : "";
      return (
        `<tr class="${cls}" data-sid="${escapeHtml(s.session_id)}">` +
        `<td><strong>${escapeHtml(s.title)}</strong>${badge}<div style="font-size:11px;color:var(--ink-dim);">${escapeHtml(s.start_ts || s.source_name)}</div></td>` +
        `<td>${escapeHtml(mapText)}<div style="font-size:11px;color:var(--ink-dim);">${escapeHtml(s.strategy_name || s.strategy_id || "-")}</div></td>` +
        `<td class="tnum">R${s.max_round} / ${s.total_steps}步</td>` +
        `<td class="tnum">★${s.total_elites} / 装${s.total_equips}</td>` +
        `<td class="tnum">${verText}</td>` +
        `<td class="tnum">${latText}</td>` +
        `<td class="tnum">${formatDuration(s.duration_s)}</td>` +
        `</tr>`
      );
    })
    .join("");

  dom.overviewTableBody.querySelectorAll("tr[data-sid]").forEach((tr) => {
    tr.addEventListener("click", async () => {
      const sid = tr.dataset.sid;
      dom.dlgOverview.close();
      await loadSession(sid);
    });
  });
}

function renderRoundPills() {
  const events = appState.session?.events || [];
  const rounds = buildRoundIndex(events);
  const activeRound = events[appState.currentIdx]?.round || 0;
  dom.roundPills.innerHTML = rounds
    .map((r) => {
      const cls = ["round-pill", r.round === activeRound ? "is-active" : "", r.round >= 14 ? "is-boss" : ""].filter(Boolean).join(" ");
      return `<button type="button" class="${cls}" data-idx="${r.firstIdx}">R${r.round}</button>`;
    })
    .join("");
  dom.roundPills.querySelectorAll(".round-pill").forEach((btn) => {
    btn.addEventListener("click", () => seekTo(Number(btn.dataset.idx), true));
  });
}

function renderEventFeed() {
  const events = appState.session?.events || [];
  const filtered = filterEvents(events, { filter: appState.eventFilter, query: appState.eventQuery });
  dom.tabEventsCount.textContent = String(events.length);

  if (!filtered.length) {
    dom.eventFeed.innerHTML = `<div style="padding:18px;text-align:center;color:var(--ink-dim);">当前筛选条件下无匹配事件</div>`;
    return;
  }

  dom.eventFeed.innerHTML = filtered
    .map((ev) => {
      const cm = CATEGORY_META[ev.category] || CATEGORY_META.system;
      const cls = ["ev-item", ev.idx === appState.currentIdx ? "is-current" : "", ev.is_highlight ? "is-highlight" : ""]
        .filter(Boolean)
        .join(" ");
      return (
        `<button type="button" class="${cls}" data-idx="${ev.idx}" style="--cat-color:${cm.color}">` +
        `<div class="ev-head"><span class="ev-title">${escapeHtml(ev.title)}</span><span class="ev-ts">${escapeHtml(formatTimeShort(ev.ts))}</span></div>` +
        (ev.detail ? `<div class="ev-detail">${escapeHtml(ev.detail)}</div>` : "") +
        `</button>`
      );
    })
    .join("");

  dom.eventFeed.querySelectorAll(".ev-item").forEach((btn) => {
    btn.addEventListener("click", () => seekTo(Number(btn.dataset.idx), true));
  });
  highlightActiveEventInFeed();
}

function highlightActiveEventInFeed() {
  const prev = dom.eventFeed.querySelector(".ev-item.is-current");
  if (prev) prev.classList.remove("is-current");
  const cur = dom.eventFeed.querySelector(`.ev-item[data-idx="${appState.currentIdx}"]`);
  if (cur) {
    cur.classList.add("is-current");
    cur.scrollIntoView({ block: "nearest", behavior: "auto" });
  }
}

function renderKpiGrid() {
  const k = appState.session?.kpis || {};
  const cards = [
    { lbl: "最高到达回合", val: `R${k.max_round || 0}`, sub: k.outcome || "-" },
    { lbl: "采购决策总步数", val: `${k.total_steps || 0} 步`, sub: `买 ${k.total_buys || 0} · 刷 ${k.total_refreshes || 0} · 升 ${k.total_upgrades || 0}` },
    { lbl: "ONNX 策略推理耗时", val: k.avg_infer_ms != null ? `${k.avg_infer_ms} ms` : "未记录", sub: k.p95_infer_ms != null ? `P95 ${k.p95_infer_ms} ms` : "本地 CPU 推理" },
    { lbl: "OCR 读屏平均耗时", val: k.avg_ocr_s != null ? `${k.avg_ocr_s} s` : "未记录", sub: "实机最大延迟瓶颈" },
    { lbl: "摆阵闭环回核准确度", val: k.verify_accuracy_pct != null ? `${k.verify_accuracy_pct}%` : "无数据", sub: `一致 ${k.verify_consistent || 0} · 纠偏 ${k.verify_corrected || 0}` },
    { lbl: "战力成长与部署", val: `★${k.total_elites || 0} · 装${k.total_equips || 0}`, sub: `部署 ${k.total_deploys || 0} 次 · 换人 ${k.total_swaps || 0} 次` },
    { lbl: "容错自愈与守卫", val: `${k.total_recoveries || 0} 次自愈`, sub: `安全暂停 ${k.total_safety_pauses || 0} 次` },
    { lbl: "本场记录总时长", val: formatDuration(k.duration_s), sub: `高光节点 ${k.highlight_count || 0} 处` },
  ];
  dom.kpiGrid.innerHTML = cards
    .map(
      (c) =>
        `<div class="stat-cell"><span class="stat-cell-lbl">${escapeHtml(c.lbl)}</span><span class="stat-cell-val tnum">${escapeHtml(
          c.val
        )}</span><span class="stat-cell-sub">${escapeHtml(c.sub)}</span></div>`
    )
    .join("");
}

function renderRawLog() {
  const lines = appState.session?.raw_lines || [];
  const q = appState.rawQuery.trim().toLowerCase();
  const lvl = appState.rawLevel;
  const ev = appState.session?.events?.[appState.currentIdx];
  const ls = ev?.line_start ?? -1;
  const le = ev?.line_end ?? -1;

  const matched = lines.filter((r) => {
    if (lvl !== "all" && r.level !== lvl) return false;
    if (q && !`${r.ts} ${r.msg}`.toLowerCase().includes(q)) return false;
    return true;
  });

  // 上限保护，确保超长日志渲染丝滑
  const slice = matched.length > 1500 ? matched.slice(0, 1500) : matched;
  dom.rawLogView.innerHTML = slice
    .map((r) => {
      const isAct = r.line_no >= ls && r.line_no <= le;
      return `<div class="raw-line lvl-${escapeHtml(r.level)}${isAct ? " is-active" : ""}" data-ln="${r.line_no}"><span class="raw-ln-no tnum">${r.line_no}</span><span>${escapeHtml(
        (r.ts ? `[${formatTimeShort(r.ts)}] ` : "") + r.msg
      )}</span></div>`;
    })
    .join("");

  const activeEl = dom.rawLogView.querySelector(".raw-line.is-active");
  if (activeEl) {
    activeEl.scrollIntoView({ block: "center", behavior: "auto" });
  }
}

function formatModelShortName(raw) {
  const s = String(raw || "").trim();
  if (!s) return "ONNX";
  const m = s.match(/ONNX\(\s*([^,)\s]+)/i);
  if (m) return m[1].replace(/\.onnx$/i, "");
  return s.split("(")[0].trim() || s;
}

function getLatestCriticValue(session, currentIdx) {
  const series = session?.decision_series || [];
  let latest = null;
  for (let i = 0; i < series.length; i += 1) {
    if (series[i].event_idx > currentIdx) break;
    if (typeof series[i].v === "number") latest = series[i].v;
  }
  return latest;
}

function renderFrameSync(ev) {
  const hasTraceFrame = Boolean(ev?.frame_key);
  const useLiveFrame = !hasTraceFrame && (appState.liveTail || appState.forceShowLastCheck) && appState.liveFrameKey;

  if (hasTraceFrame) {
    dom.frameEmpty.hidden = true;
    dom.frameImg.hidden = false;
    dom.frameImg.src = `/api/frame?key=${encodeURIComponent(ev.frame_key)}`;
    dom.frameCaptionText.textContent = ev.frame_exact ? "当前事件实机原画精确对齐" : "已自动匹配最近时刻实机原画";
    dom.frameTsBadge.textContent = formatTimeShort(ev.ts);
  } else if (useLiveFrame) {
    dom.frameEmpty.hidden = true;
    dom.frameImg.hidden = false;
    dom.frameImg.src = `/api/frame?key=${encodeURIComponent(appState.liveFrameKey)}&t=${appState.liveFrameTs}`;
    dom.frameCaptionText.textContent = "本地最新实机自检画面（last_self_check.png）";
    dom.frameTsBadge.textContent = appState.liveFrameTs ? new Date(appState.liveFrameTs).toLocaleTimeString("zh-CN") : "";
  } else {
    dom.frameEmpty.hidden = false;
    dom.frameImg.hidden = true;
    dom.frameCaptionText.textContent = "该纯文本日志会话无逐帧截屏";
    dom.frameTsBadge.textContent = "";
  }

  const st = ev?.state || {};
  const boardNames = (st.board || []).map((u) => `${u.name}${u.elite ? "★" : ""}@(${u.col},${u.row})`).join("、") || "空场";
  const benchNames = (st.bench || []).map((b) => `#${b.slot}${b.name}`).join("、") || "无";
  dom.frameMetaBox.innerHTML =
    `<div style="font-size:12px;font-weight:700;color:var(--ink);">当前帧状态对照</div>` +
    `<div class="frame-meta-grid">` +
    `<div class="frame-meta-row"><span>回合 / 阶段</span><strong class="tnum">R${st.round || ev?.round || 1} ${escapeHtml(st.phase || "")}</strong></div>` +
    `<div class="frame-meta-row"><span>资金 / 商店</span><strong class="tnum">${st.money ?? "-"} 金 / ${st.level ?? "-"} 本</strong></div>` +
    `<div class="frame-meta-row"><span>剩余生命</span><strong class="tnum">${st.hp ?? "-"}</strong></div>` +
    `<div class="frame-meta-row"><span>剩余可部署</span><strong class="tnum">${st.remaining_deploy ?? "-"}</strong></div>` +
    `</div>` +
    `<div style="font-size:11px;color:var(--ink-sub);line-height:1.5;"><strong>场上识别：</strong>${escapeHtml(boardNames)}</div>` +
    `<div style="font-size:11px;color:var(--ink-sub);line-height:1.5;"><strong>整备槽位：</strong>${escapeHtml(benchNames)}</div>`;
}

function syncUnitInspector(state) {
  if (!appState.selectedCellKey) {
    dom.unitInspector.hidden = true;
    return;
  }
  const unit = (state?.board || []).find((u) => `${u.col},${u.row}` === appState.selectedCellKey) || null;
  if (!unit) {
    appState.selectedCellKey = null;
    dom.unitInspector.hidden = true;
    return;
  }
  const covs = (unit.core_covenants || []).join("/") || "通用";
  const eqs = unit.equips?.length ? ` · 装：${unit.equips.join("、")}` : "";
  dom.unitInspector.textContent = `(${unit.col},${unit.row}) ${unit.name}${unit.elite ? "★" : ""} · ${unit.profession || unit.role || "干员"} · ${covs}${eqs}`;
  dom.unitInspector.hidden = false;
}

function renderCurrentStep() {
  const sess = appState.session;
  if (!sess) return;
  const events = sess.events || [];
  const total = events.length;
  const idx = Math.max(0, Math.min(appState.currentIdx, Math.max(0, total - 1)));
  appState.currentIdx = idx;
  const ev = events[idx] || null;
  const state = ev?.state || {};
  const m = ev?.metrics || {};
  const k = sess.kpis || {};

  // 更新顶部 HUD 芯片与等宽遥测数字
  const mapText = state.map_id ? `${state.map_id.toUpperCase()} ${state.map_name || ""}` : "等待识图锁定";
  dom.chipMap.innerHTML = `地图 <strong>${escapeHtml(mapText)}</strong>`;
  const stratName = state.strategy_name || state.strategy_id || "默认策略";
  const stratDesc = appState.meta?.strategies?.[state.strategy_id]?.description || "";
  dom.chipStrategy.innerHTML = `策略 <strong>${escapeHtml(stratName)}</strong>`;
  dom.chipStrategy.title = stratDesc;
  const shortModel = formatModelShortName(sess.ai_label || sess.engine_label);
  dom.chipModel.innerHTML = `大脑 <strong>${escapeHtml(shortModel)}</strong>`;
  const isBoss = state.posture === "boss_push" || (state.round && state.round >= 14);
  dom.chipPosture.textContent = isBoss ? "首领前压阵型" : "蓝门稳守阵型";
  dom.chipPosture.className = `hud-chip ${isBoss ? "is-boss" : ""}`;

  dom.kpiRound.textContent = `R${state.round || ev?.round || 1}`;
  dom.kpiMoney.textContent = state.money != null ? `${state.money} 金` : "-";
  dom.kpiLevel.textContent = state.level != null ? `${state.level} 本` : "-";
  dom.kpiHp.textContent = state.hp != null ? `${state.hp}` : "-";

  const inferMs = m.infer_ms ?? k.avg_infer_ms;
  const ocrS = m.ocr_s ?? k.avg_ocr_s;
  const displayV = typeof m.v === "number" ? m.v : getLatestCriticValue(sess, idx);
  dom.kpiInfer.textContent = inferMs != null ? `${inferMs}ms` : "-";
  dom.kpiOcr.textContent = ocrS != null ? `${ocrS}s` : "-";
  dom.kpiVal.textContent = typeof displayV === "number" ? `${displayV >= 0 ? "+" : ""}${displayV.toFixed(2)}` : "-";

  dom.shopRowLabel.textContent = state.promo_active
    ? "晋升免费三选一货架（0 金直拿）"
    : state.frozen
    ? "商店货架（6 槽 · 已冻结）"
    : "商店货架（6 槽）";
  dom.boardCountLabel.textContent = `场上 ${(state.board || []).length} 人 ｜ 整备 ${(state.bench || []).length} 人`;

  // 先按当前帧棋盘同步选中格详情，再渲染 7×4 战术主舞台 + 商店 + 整备 + 盟约
  syncUnitInspector(state);
  renderTacticalStage({
    dom,
    event: ev,
    meta: appState.meta,
    selectedCellKey: appState.selectedCellKey,
    onSelectUnit: (xy, unit) => {
      appState.selectedCellKey = appState.selectedCellKey === xy ? null : xy;
      if (!unit) {
        appState.selectedCellKey = null;
      }
      renderCurrentStep();
    },
  });

  // 更新进度条与回合激活态
  dom.timelineRange.max = String(Math.max(0, total - 1));
  dom.timelineRange.value = String(idx);
  dom.scrubberCounter.textContent = `${total ? idx + 1 : 0} / ${total}`;

  const activeRound = ev?.round || 0;
  dom.roundPills.querySelectorAll(".round-pill").forEach((pill) => {
    pill.classList.toggle("is-active", pill.textContent === `R${activeRound}`);
  });

  highlightActiveEventInFeed();

  // 按当前可见面板按需重绘 Canvas，避免离屏浪费
  if (appState.activeTab === "charts") {
    renderValueEconomyChart(dom.chartValue, sess, idx, (targetIdx) => seekTo(targetIdx, true));
    renderLatencyChart(dom.chartLatency, sess, idx, (targetIdx) => seekTo(targetIdx, true));
  } else if (appState.activeTab === "frame") {
    renderFrameSync(ev);
  } else if (appState.activeTab === "raw") {
    renderRawLog();
  }

  if (appState.cinemaMode) {
    if (sess.has_frames && ev?.frame_key) {
      dom.cinemaBottomTitle.textContent = "同步实机画面原画";
      dom.cinemaLatSummary.textContent = formatTimeShort(ev.ts);
      dom.cinemaChart.hidden = true;
      dom.cinemaFrameImg.hidden = false;
      dom.cinemaFrameImg.src = `/api/frame?key=${encodeURIComponent(ev.frame_key)}`;
    } else {
      dom.cinemaBottomTitle.textContent = "实时 AI 估值 V(s) 与资金演进";
      dom.cinemaLatSummary.textContent =
        k.avg_infer_ms != null ? `ONNX ${k.avg_infer_ms}ms / OCR ${k.avg_ocr_s ?? "-"}s` : `共 ${k.total_steps || 0} 步`;
      dom.cinemaFrameImg.hidden = true;
      dom.cinemaChart.hidden = false;
      renderValueEconomyChart(dom.cinemaChart, sess, idx, (targetIdx) => seekTo(targetIdx, true));
    }
  }
}

function stopPlayback() {
  appState.playing = false;
  if (appState.playTimer) {
    clearTimeout(appState.playTimer);
    appState.playTimer = null;
  }
  dom.btnPlay.textContent = "播放";
  dom.btnPlay.classList.add("is-primary");
}

function scheduleNextTick() {
  if (!appState.playing || !appState.session) return;
  const events = appState.session.events || [];
  const curEv = events[appState.currentIdx];
  const delay = computeEventDelayMs(curEv, {
    speed: appState.speed,
    slowHighlight: appState.slowHighlight,
  });
  appState.playTimer = setTimeout(() => {
    if (!appState.playing) return;
    const nextIdx = findNextPlayableIndex(events, appState.currentIdx, { skipWait: appState.skipWait });
    if (nextIdx < 0) {
      stopPlayback();
      showToast("本场实机日志演播完成");
      return;
    }
    appState.currentIdx = nextIdx;
    renderCurrentStep();
    scheduleNextTick();
  }, delay);
}

function togglePlayback() {
  const queued = syncCtrl.togglePlayOnLoad();
  if (queued !== null) {
    dom.btnPlay.textContent = queued ? "取消播放" : "播放";
    return;
  }
  if (!appState.session || !(appState.session.events || []).length) return;
  if (appState.playing) {
    stopPlayback();
    return;
  }
  if (appState.liveTail) {
    syncCtrl.setLiveTail(false, { reason: "playback_started" });
  }
  const events = appState.session.events || [];
  const startIdx = resolvePlaybackStartIndex(events, appState.currentIdx, { skipWait: appState.skipWait });
  if (startIdx >= 0) {
    appState.currentIdx = startIdx;
  }
  appState.playing = true;
  dom.btnPlay.textContent = "暂停";
  renderCurrentStep();
  scheduleNextTick();
}

function seekTo(idx, userTriggered = false) {
  if (!appState.session || !Number.isFinite(idx)) return;
  const total = (appState.session.events || []).length;
  if (!total) return;
  const clamped = Math.max(0, Math.min(total - 1, Math.trunc(idx)));
  if (userTriggered && appState.liveTail && clamped < total - 1) {
    syncCtrl.setLiveTail(false, { reason: "manual_seek" });
  }
  appState.currentIdx = clamped;
  renderCurrentStep();
  if (userTriggered && appState.playing) {
    if (appState.playTimer) clearTimeout(appState.playTimer);
    scheduleNextTick();
  }
}

function switchTab(tabName) {
  appState.activeTab = tabName;
  document.querySelectorAll(".rail-tab").forEach((btn) => {
    const active = btn.dataset.tab === tabName;
    btn.classList.toggle("is-active", active);
    btn.setAttribute("aria-selected", String(active));
  });
  const paneMap = { events: "paneEvents", charts: "paneCharts", frame: "paneFrame", raw: "paneRaw" };
  Object.entries(paneMap).forEach(([k, id]) => {
    $(id).classList.toggle("is-active", k === tabName);
  });
  renderCurrentStep();
}

function toggleCinemaMode(force = null) {
  appState.cinemaMode = force === null ? !appState.cinemaMode : Boolean(force);
  document.body.classList.toggle("cinema-mode", appState.cinemaMode);
  requestAnimationFrame(() => renderCurrentStep());
  showToast(appState.cinemaMode ? "已进入纯净演播模式（按 H 恢复控制栏）" : "已恢复完整复盘工作台");
}

async function refreshSessionsList(current) {
  const listing = await fetchJson("/api/sessions");
  if (!current()) return;
  appState.sessionsList = listing.sessions || [];
  populateSessionSelect(appState.sessionsList, appState.session?.session_id || listing.default_session_id);
}

function applyLoadedSession(sess, { jumpToEnd = false, playWhenLoaded = false } = {}) {
  stopPlayback();
  appState.session = sess;
  appState.selectedCellKey = null;
  appState.forceShowLastCheck = false;
  dom.unitInspector.hidden = true;
  dom.sessionSelect.value = sess.session_id;
  dom.tabFrameBadge.hidden = !sess.has_frames;

  const total = (sess.events || []).length;
  if (jumpToEnd) {
    appState.currentIdx = Math.max(0, total - 1);
  } else {
    // 初始定位到首个有意义的决策或部署事件，让开屏第一眼就能看到棋盘与商店
    const firstRich = (sess.events || []).findIndex((e) => e.category === "deploy" || e.kind === "elite_merge" || e.category === "decision");
    appState.currentIdx = firstRich >= 0 ? firstRich : 0;
  }

  renderRoundPills();
  renderEventFeed();
  renderKpiGrid();
  renderCurrentStep();

  if (playWhenLoaded) togglePlayback();
  if (sess.has_frames && appState.activeTab === "events") {
    showToast(`已载入含 ${sess.frame_count || 0} 张实机截图的轨迹，可切至「实机画面」同屏对照`);
  }
}

const syncCtrl = createSessionSyncController({
  fetchSession: (sessionId) => fetchJson(`/api/session?id=${encodeURIComponent(sessionId)}`),
  fetchLive: () => fetchJson("/api/live"),
  refreshSessions: refreshSessionsList,
  onBeforeManualLoad: stopPlayback,
  onSessionLoaded: applyLoadedSession,
  onLiveMeta: (live) => {
    const prevTs = appState.liveFrameTs;
    appState.liveFrameKey = live?.live_frame_key || null;
    appState.liveFrameTs = live?.frame_mtime_ms || 0;
    const ev = appState.session?.events?.[appState.currentIdx];
    if (
      appState.activeTab === "frame" &&
      !ev?.frame_key &&
      (appState.liveTail || appState.forceShowLastCheck) &&
      appState.liveFrameTs !== prevTs
    ) {
      renderFrameSync(ev);
    }
  },
  onLiveSynced: () => {
    showToast("实机日志已实时同步至最新步");
  },
  onLiveStateChange: (enabled, reason) => {
    appState.liveTail = enabled;
    dom.btnLiveTail.classList.toggle("is-live-on", enabled);
    dom.btnLiveTail.setAttribute("aria-pressed", String(enabled));
    dom.liveTailLabel.textContent = enabled ? "实时跟随中" : "实时跟随";
    if (appState.liveTimer !== null) {
      clearInterval(appState.liveTimer);
      appState.liveTimer = null;
    }
    if (enabled) {
      stopPlayback();
      pollLiveStatus();
      const timer = setInterval(() => {
        if (appState.liveTimer === timer) return pollLiveStatus();
      }, 1500);
      appState.liveTimer = timer;
      showToast("已开启实机实时跟随（1.5s 增量同步）");
    } else if (reason === "manual_seek") {
      showToast("已暂停实时跟随，当前为手动回看模式");
    } else if (reason === "source_switched") {
      showToast("已切换对局来源，自动暂停实时跟随");
    } else if (reason === "playback_started") {
      showToast("已启动历史回放，自动暂停实时跟随");
    } else {
      showToast("已暂停实机实时跟随");
    }
  },
});

async function loadSession(sessionId, { jumpToEnd = false } = {}) {
  try {
    return await syncCtrl.loadSession(sessionId, { jumpToEnd });
  } catch (err) {
    stopPlayback();
    dom.sessionSelect.value = appState.session?.session_id || "";
    showToast(`载入对局失败：${err.message}`);
    return false;
  }
}

async function pollLiveStatus({ forceMetaOnly = false } = {}) {
  try {
    return await syncCtrl.pollLive({ forceMetaOnly });
  } catch {
    // 实时轮询偶发失败时静默等待下次周期
    return null;
  }
}

function toggleLiveTail() {
  syncCtrl.setLiveTail(!appState.liveTail, { reason: "user_toggle" });
}

async function uploadTextContent(filename, content) {
  if (!content || !content.trim()) {
    showToast("内容为空，无法解析");
    return;
  }
  const current = syncCtrl.beginManualLoad();
  try {
    const res = await fetchJson("/api/upload", {
      method: "POST",
      headers: { "Content-Type": "application/json; charset=utf-8" },
      body: JSON.stringify({ filename, content }),
    });
    if (!current()) return;
    await refreshSessionsList(current);
    if (!current()) return;
    const first = res.sessions?.[0];
    if (first && await loadSession(first.session_id)) {
      dom.dlgUpload.close();
      showToast(`已成功导入「${filename}」，解析出 ${res.sessions.length} 场对局`);
    }
  } catch (err) {
    if (current()) showToast(`导入失败：${err.message}`);
  }
}

function bindEvents() {
  dom.sessionSelect.addEventListener("change", () => loadSession(dom.sessionSelect.value));
  dom.btnLiveTail.addEventListener("click", toggleLiveTail);
  dom.btnCinema.addEventListener("click", () => toggleCinemaMode());

  dom.btnOverview.addEventListener("click", () => {
    renderOverviewTable();
    dom.dlgOverview.showModal();
  });

  dom.btnUpload.addEventListener("click", () => dom.dlgUpload.showModal());

  // 原生 <dialog> 轻点遮罩关闭与关闭按钮
  document.querySelectorAll("[data-close-dialog]").forEach((btn) => {
    btn.addEventListener("click", () => $(btn.dataset.closeDialog)?.close());
  });
  [dom.dlgUpload, dom.dlgOverview].forEach((dlg) => {
    dlg.addEventListener("click", (ev) => {
      if (ev.target === dlg) dlg.close();
    });
  });

  // 拖拽与文件上传
  dom.dropZone.addEventListener("click", () => dom.fileInput.click());
  dom.dropZone.addEventListener("keydown", (ev) => {
    if (ev.key === "Enter" || ev.key === " ") {
      ev.preventDefault();
      dom.fileInput.click();
    }
  });
  dom.fileInput.addEventListener("change", async () => {
    const file = dom.fileInput.files?.[0];
    if (!file) return;
    const text = await file.text();
    await uploadTextContent(file.name, text);
    dom.fileInput.value = "";
  });
  ["dragover", "dragenter"].forEach((t) => {
    dom.dropZone.addEventListener(t, (ev) => {
      ev.preventDefault();
      dom.dropZone.classList.add("is-dragover");
    });
  });
  ["dragleave", "drop"].forEach((t) => {
    dom.dropZone.addEventListener(t, (ev) => {
      ev.preventDefault();
      dom.dropZone.classList.remove("is-dragover");
    });
  });
  dom.dropZone.addEventListener("drop", async (ev) => {
    const file = ev.dataTransfer?.files?.[0];
    if (!file) return;
    const text = await file.text();
    await uploadTextContent(file.name, text);
  });

  // 页面级全局拖拽导入支持
  window.addEventListener("dragover", (ev) => ev.preventDefault());
  window.addEventListener("drop", async (ev) => {
    if (ev.target === dom.dropZone || dom.dropZone.contains(ev.target)) return;
    ev.preventDefault();
    const file = ev.dataTransfer?.files?.[0];
    if (!file) return;
    const text = await file.text();
    await uploadTextContent(file.name, text);
  });

  dom.btnParsePaste.addEventListener("click", async () => {
    await uploadTextContent("粘贴实机日志.log", dom.pasteLogInput.value);
  });

  // 导出高清 PNG 与 Markdown 复盘战报
  dom.btnExportPng.addEventListener("click", async () => {
    if (!appState.session) return;
    const ev = appState.session.events?.[appState.currentIdx];
    const dataUrl = await exportStageSnapshotPng(appState.session, ev, appState.meta);
    const a = document.createElement("a");
    a.href = dataUrl;
    a.download = `PRTS_实机快照_R${ev?.round || 1}_step${appState.currentIdx + 1}.png`;
    a.click();
    showToast("已导出 1920×1080 高清演播画幅 PNG");
  });

  dom.btnExportMd.addEventListener("click", () => {
    if (!appState.session) return;
    const md = generateMarkdownReport(appState.session);
    const blob = new Blob([md], { type: "text/markdown; charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `PRTS_实机复盘战报_${appState.session.map_id || "match"}.md`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    showToast("已导出简体中文 Markdown 复盘战报");
  });

  // 右栏标签切换
  document.querySelectorAll(".rail-tab").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });

  // 事件筛选与搜索
  dom.filterPills.querySelectorAll(".filter-pill").forEach((btn) => {
    btn.addEventListener("click", () => {
      appState.eventFilter = btn.dataset.filter;
      dom.filterPills.querySelectorAll(".filter-pill").forEach((p) => p.classList.toggle("is-active", p === btn));
      renderEventFeed();
    });
  });
  dom.eventSearch.addEventListener("input", () => {
    appState.eventQuery = dom.eventSearch.value;
    renderEventFeed();
  });

  // 原始日志筛选
  dom.rawSearch.addEventListener("input", () => {
    appState.rawQuery = dom.rawSearch.value;
    renderRawLog();
  });
  dom.rawLevelFilter.addEventListener("change", () => {
    appState.rawLevel = dom.rawLevelFilter.value;
    renderRawLog();
  });

  // 实机画面快捷跳转
  dom.btnJumpTrace.addEventListener("click", async () => {
    const traceSess = appState.sessionsList.find((s) => s.has_frames);
    if (!traceSess) {
      showToast("未发现含实机截图的 Trace 目录");
      return;
    }
    if (await loadSession(traceSess.session_id)) switchTab("frame");
  });
  dom.btnShowLastCheck.addEventListener("click", async () => {
    const live = await pollLiveStatus({ forceMetaOnly: true });
    if (!live) return;
    if (!appState.liveFrameKey) {
      showToast("本地未发现 last_self_check.png");
      return;
    }
    appState.forceShowLastCheck = true;
    renderFrameSync(appState.session?.events?.[appState.currentIdx]);
  });

  // 播放与进度控制
  dom.btnPlay.addEventListener("click", togglePlayback);
  dom.btnPrev.addEventListener("click", () => seekTo(appState.currentIdx - 1, true));
  dom.btnNext.addEventListener("click", () => seekTo(appState.currentIdx + 1, true));
  dom.btnNextHighlight.addEventListener("click", () => {
    const events = appState.session?.events || [];
    const nextHl = findNextHighlightIndex(events, appState.currentIdx);
    if (nextHl >= 0) seekTo(nextHl, true);
    else showToast("本场暂无高光节点");
  });
  dom.timelineRange.addEventListener("input", () => seekTo(Number(dom.timelineRange.value), true));
  dom.speedSelect.addEventListener("change", () => {
    appState.speed = Number(dom.speedSelect.value) || 1;
  });
  dom.chkSkipWait.addEventListener("change", () => {
    appState.skipWait = dom.chkSkipWait.checked;
  });
  dom.chkSlowHl.addEventListener("change", () => {
    appState.slowHighlight = dom.chkSlowHl.checked;
  });

  // 键盘快捷键（不加迟滞动画，响应干脆）
  window.addEventListener("keydown", (ev) => {
    const tag = (ev.target?.tagName || "").toLowerCase();
    if (tag === "input" || tag === "textarea" || tag === "select") return;
    if (dom.dlgUpload.open || dom.dlgOverview.open) return;
    if (ev.key === " ") {
      ev.preventDefault();
      togglePlayback();
    } else if (ev.key === "ArrowLeft") {
      ev.preventDefault();
      seekTo(appState.currentIdx - 1, true);
    } else if (ev.key === "ArrowRight") {
      ev.preventDefault();
      seekTo(appState.currentIdx + 1, true);
    } else if (ev.key === "h" || ev.key === "H") {
      toggleCinemaMode();
    } else if (ev.key === "n" || ev.key === "N") {
      const nextHl = findNextHighlightIndex(appState.session?.events || [], appState.currentIdx);
      if (nextHl >= 0) seekTo(nextHl, true);
    } else if (ev.key === "1") {
      switchTab("events");
    } else if (ev.key === "2") {
      switchTab("charts");
    } else if (ev.key === "3") {
      switchTab("frame");
    } else if (ev.key === "4") {
      switchTab("raw");
    }
  });

  window.addEventListener("resize", () => renderCurrentStep());
}

async function bootstrap() {
  const current = syncCtrl.beginManualLoad();
  bindEvents();
  try {
    const [meta, listing, live] = await Promise.all([
      fetchJson("/api/meta"),
      fetchJson("/api/sessions"),
      fetchJson("/api/live"),
    ]);
    appState.meta = meta;
    if (!current()) return;
    appState.sessionsList = listing.sessions || [];
    appState.liveFrameKey = live.live_frame_key || null;
    appState.liveFrameTs = live.frame_mtime_ms || 0;

    // 支持 URL 参数自动定位（便于演示脚本、书签或自动视觉回归直达指定场景）
    const params = new URLSearchParams(window.location.search);
    const paramSid = params.get("session");
    const paramTab = params.get("tab");
    const paramStep = params.get("step");
    const paramCinema = params.get("cinema");

    const chosenSid = paramSid || listing.default_session_id;
    populateSessionSelect(appState.sessionsList, chosenSid);

    if (chosenSid) {
      const loaded = await loadSession(chosenSid);
      if (loaded && appState.session) {
        if (paramStep !== null && paramStep !== "") {
          const parsedStep = paramStep === "end" ? (appState.session.events.length - 1) : Number(paramStep);
          if (Number.isFinite(parsedStep)) {
            seekTo(parsedStep, false);
          }
        } else {
          // 默认停在第一个精彩的高光中后期节点，让演示台一打开即展现完整场上阵容与商店
          const midHl = (appState.session.events || []).findIndex(
            (e) => e.round >= 8 && (e.kind === "elite_merge" || e.kind === "full_board_swap" || e.kind === "boss_round")
          );
          if (midHl >= 0) seekTo(midHl, false);
        }
      }
    }
    if (paramTab && ["events", "charts", "frame", "raw"].includes(paramTab)) {
      switchTab(paramTab);
    }
    if (paramCinema === "1" || paramCinema === "true") {
      toggleCinemaMode(true);
    }
  } catch (err) {
    dom.spotlightTitle.textContent = "演示台初始化失败";
    dom.spotlightDetail.textContent = err.message;
  }
}

bootstrap();
