/**
 * 实机日志可视化演示台 — 纯函数播放控制、事件筛选、高光变速与战报导出模块。
 * 可在浏览器与 Node.js 测试环境中直接运行（零 DOM 依赖）。
 */

export const CATEGORY_META = {
  decision: { label: "采购决策", short: "决策", color: "#28C7E0" },
  deploy: { label: "部署换人", short: "部署", color: "#58A6FF" },
  elite: { label: "三合精锐", short: "精锐", color: "#F2AD3B" },
  equip: { label: "自动穿装", short: "穿装", color: "#C68BFA" },
  verify: { label: "闭环回核", short: "回核", color: "#2EC486" },
  safety: { label: "自愈守卫", short: "自愈", color: "#E89638" },
  vision: { label: "视觉识别", short: "视觉", color: "#5CC8B0" },
  combat: { label: "波次作战", short: "作战", color: "#8B9BB4" },
  system: { label: "系统流程", short: "系统", color: "#7B8CA4" },
};

export function escapeHtml(raw) {
  return String(raw ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

export function formatDuration(seconds) {
  const s = Number(seconds);
  if (!Number.isFinite(s) || s < 0) return "0s";
  if (s < 60) return `${Math.round(s)}s`;
  const mins = Math.floor(s / 60);
  const rem = Math.round(s % 60);
  if (mins < 60) return `${mins}m ${String(rem).padStart(2, "0")}s`;
  const hrs = Math.floor(mins / 60);
  const remM = mins % 60;
  return `${hrs}h ${String(remM).padStart(2, "0")}m`;
}

export function formatTimeShort(ts) {
  const s = String(ts || "").trim();
  if (!s) return "--:--:--";
  const parts = s.split(" ");
  return parts.length >= 2 ? parts[1] : s;
}

/**
 * 构建回合号 -> 首次出现事件索引的快速跳转表。
 */
export function buildRoundIndex(events) {
  const rounds = [];
  const seen = new Set();
  for (let i = 0; i < (events || []).length; i += 1) {
    const r = Number(events[i]?.round || 0);
    if (r > 0 && !seen.has(r)) {
      seen.add(r);
      rounds.push({ round: r, firstIdx: i });
    }
  }
  rounds.sort((a, b) => a.round - b.round);
  return rounds;
}

/**
 * 计算演播器在当前事件的停留毫秒数（支持高光自动慢放与基础倍速）。
 */
export function computeEventDelayMs(event, { speed = 1, slowHighlight = true } = {}) {
  const safeSpeed = Math.max(0.25, Number(speed) || 1);
  if (!event) return Math.round(900 / safeSpeed);
  let baseMs = 920;
  if (event.kind === "elite_merge" || event.kind === "boss_round" || event.kind === "settlement") {
    baseMs = slowHighlight ? 2200 : 1200;
  } else if (event.is_highlight) {
    baseMs = slowHighlight ? 1750 : 1050;
  } else if (event.kind === "combat_wave" || event.kind === "wait_phase" || event.kind === "manual_pause_span") {
    baseMs = 750;
  } else if (event.kind === "decision_refresh") {
    baseMs = 640;
  } else if (event.kind === "deploy" || event.kind === "swap_deploy") {
    baseMs = 1150;
  }
  return Math.max(140, Math.round(baseMs / safeSpeed));
}

/**
 * 计算下一个演播索引；若开启跳过等待，自动略过纯过场等待事件。
 */
export function findNextPlayableIndex(events, currentIndex, { skipWait = true } = {}) {
  const list = events || [];
  if (list.length === 0) return -1;
  let idx = currentIndex + 1;
  while (idx < list.length) {
    const ev = list[idx];
    const isSkippable = ev && (ev.kind === "wait_phase" || ev.kind === "manual_pause_span" || ev.kind === "trace_wait");
    if (!skipWait || !isSkippable || ev.frame_exact) {
      return idx;
    }
    idx += 1;
  }
  return -1;
}

/**
 * 计算点击“播放”时的起始索引：
 * 若当前已停在末尾，或之后已无任何可播放事件（如末尾全为可跳过等待帧），则回到首个可播放事件重播。
 */
export function resolvePlaybackStartIndex(events, currentIndex, { skipWait = true } = {}) {
  const list = events || [];
  if (!list.length) return -1;
  const clamped = Math.max(0, Math.min(list.length - 1, Number.isFinite(currentIndex) ? Math.trunc(currentIndex) : 0));
  const nextIdx = findNextPlayableIndex(list, clamped, { skipWait });
  if (nextIdx >= 0) {
    return clamped;
  }
  const firstPlayable = findNextPlayableIndex(list, -1, { skipWait });
  return firstPlayable >= 0 ? firstPlayable : 0;
}

/**
 * 构建实时日志签名（包含最新会话 ID、文件修改时间、字节数与事件数），防止切局或重写漏同步。
 */
export function buildLiveSignature(live) {
  if (!live) return "";
  return `${live.latest_session_id || ""}:${live.log_mtime_ms || 0}:${live.log_size || 0}:${live.latest_event_count || 0}`;
}

/** 手动选局、重新开启或停止跟随都会让上一次的请求失效。同一份日志只拉取一次详情。 */
export function createSessionSyncController({
  fetchSession,
  fetchLive,
  refreshSessions,
  onBeforeManualLoad,
  onSessionLoaded,
  onLiveMeta,
  onLiveSynced,
  onLiveStateChange,
}) {
  let revision = 0;
  let liveTail = false;
  let statusSeq = 0;
  let latestStatus = 0;
  let pendingSync = null;
  let manualLoad = null;
  let lastLiveSig = "";

  function setLiveTail(enabled, { reason = "" } = {}) {
    if (liveTail === enabled) return;
    liveTail = enabled;
    revision++;
    manualLoad = null;
    pendingSync = null;
    if (enabled) lastLiveSig = "";
    onLiveStateChange?.(enabled, reason);
  }

  function beginManualLoad() {
    setLiveTail(false, { reason: "source_switched" });
    manualLoad = null;
    onBeforeManualLoad?.();
    const request = ++revision;
    return () => request === revision;
  }

  async function loadSession(sessionId, { jumpToEnd = false } = {}) {
    if (!sessionId) return false;
    const current = beginManualLoad();
    const request = { playWhenLoaded: false };
    manualLoad = request;
    try {
      const sess = await fetchSession(sessionId);
      if (!current()) return false;
      manualLoad = null;
      onSessionLoaded(sess, { jumpToEnd, playWhenLoaded: request.playWhenLoaded });
      return true;
    } catch (err) {
      if (!current()) return false;
      manualLoad = null;
      throw err;
    }
  }

  // 选单已切到新局、旧棋盘还在显示时，播放意图只属于该次加载。
  function togglePlayOnLoad() {
    if (!manualLoad) return null;
    manualLoad.playWhenLoaded = !manualLoad.playWhenLoaded;
    return manualLoad.playWhenLoaded;
  }

  async function pollLive({ forceMetaOnly = false } = {}) {
    if (!liveTail && !forceMetaOnly) return null;
    const request = revision;
    const status = ++statusSeq;
    const live = await fetchLive();
    if (request !== revision || status < latestStatus) return null;
    latestStatus = status;
    onLiveMeta?.(live);
    if (forceMetaOnly) return live;

    // 不重复请求同一份详情。若已换局，应立即加载新局，不必等待旧请求超时。
    const sig = buildLiveSignature(live);
    if (pendingSync?.sig === sig) return live;
    pendingSync = null;
    if (!live?.latest_session_id || sig === lastLiveSig) return live;
    const sync = { sig };
    pendingSync = sync;
    const current = () => request === revision && sync === pendingSync;
    try {
      await refreshSessions?.(current);
      if (!current()) return null;
      const sess = await fetchSession(live.latest_session_id);
      if (!current()) return null;
      onSessionLoaded(sess, { jumpToEnd: true });
      // 详情渲染成功才提交签名，短暂失败后仍能重试同一份数据。
      lastLiveSig = sig;
      onLiveSynced?.(live);
      return live;
    } finally {
      if (current()) pendingSync = null;
    }
  }

  return {
    isLiveTail: () => liveTail,
    getLastLiveSig: () => lastLiveSig,
    setLiveTail,
    beginManualLoad,
    togglePlayOnLoad,
    loadSession,
    pollLive,
  };
}

/**
 * 寻找当前位置之后的下一个高光事件（若到末尾则循环回首个高光）。
 */
export function findNextHighlightIndex(events, currentIndex) {
  const list = events || [];
  for (let i = currentIndex + 1; i < list.length; i += 1) {
    if (list[i]?.is_highlight) return i;
  }
  for (let i = 0; i <= currentIndex && i < list.length; i += 1) {
    if (list[i]?.is_highlight) return i;
  }
  return -1;
}

/**
 * 按分类胶囊与关键词过滤时间轴事件列表。
 */
export function filterEvents(events, { filter = "all", query = "" } = {}) {
  const q = String(query || "").trim().toLowerCase();
  return (events || []).filter((ev) => {
    if (filter === "highlight") {
      if (!ev.is_highlight) return false;
    } else if (filter === "elite_equip") {
      if (ev.category !== "elite" && ev.category !== "equip") return false;
    } else if (filter === "verify_safety") {
      if (ev.category !== "verify" && ev.category !== "safety") return false;
    } else if (filter !== "all") {
      if (ev.category !== filter) return false;
    }
    if (q) {
      const hay = `${ev.title || ""} ${ev.detail || ""} R${ev.round || ""}`.toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });
}

/**
 * 生成可分享的简体中文 Markdown 实机复盘战报。
 */
export function generateMarkdownReport(session) {
  if (!session) return "# 实机日志复盘战报\n\n（未加载会话）\n";
  const k = session.kpis || {};
  const lines = [
    `# PRTS 实机对局复盘战报 — ${session.title || session.session_id}`,
    "",
    `- **来源**：\`${session.source_name || session.source_id}\``,
    `- **时间跨度**：${session.start_ts || "-"} 至 ${session.end_ts || "-"}（总时长 ${formatDuration(k.duration_s)}）`,
    `- **决策大脑**：${session.ai_label || session.engine_label || "未知"}`,
    `- **地图与策略**：${session.map_id ? `${session.map_id.toUpperCase()} ${session.map_name || ""}` : "未锁定"} ｜ ${session.strategy_name || session.strategy_id || "默认"}`,
    `- **终局状态**：${k.outcome || "未记录"}（最高回合 R${k.max_round || 0}）`,
    "",
    "## 核心遥测指标",
    "",
    "| 指标 | 数值 |",
    "| :--- | :--- |",
    `| 采购决策总步数 | ${k.total_steps ?? 0} 步（购买 ${k.total_buys ?? 0} / 刷新 ${k.total_refreshes ?? 0} / 升本 ${k.total_upgrades ?? 0}） |`,
    `| 棋盘部署与换人 | 部署 ${k.total_deploys ?? 0} 次 / 满员换人 ${k.total_swaps ?? 0} 次 |`,
    `| 战力成长里程碑 | 精锐升级 ${k.total_elites ?? 0} 次 / 自动穿装 ${k.total_equips ?? 0} 件 |`,
    `| 摆阵闭环回核 | ${k.verify_accuracy_pct != null ? `${k.verify_accuracy_pct}%` : "无数据"}（一致 ${k.verify_consistent ?? 0} / 纠正 ${k.verify_corrected ?? 0} / 共 ${k.verify_total ?? 0} 格） |`,
    `| 端侧推理与读屏耗时 | ONNX 均值 ${k.avg_infer_ms != null ? `${k.avg_infer_ms} ms` : "无"}（P95 ${k.p95_infer_ms != null ? `${k.p95_infer_ms} ms` : "无"}）｜ OCR 均值 ${k.avg_ocr_s != null ? `${k.avg_ocr_s} s` : "无"} |`,
    `| 容错自愈统计 | 托管恢复 ${k.total_recoveries ?? 0} 次 / 安全暂停 ${k.total_safety_pauses ?? 0} 次 |`,
    "",
    "## 高光里程碑摘录",
    "",
  ];
  const highlights = (session.events || []).filter((e) => e.is_highlight).slice(0, 40);
  if (!highlights.length) {
    lines.push("- 本场暂无高光事件记录。");
  } else {
    for (const h of highlights) {
      lines.push(`- \`${formatTimeShort(h.ts)}\` **[R${h.round}]** ${h.title}${h.detail ? ` — ${h.detail}` : ""}`);
    }
  }
  const lastState = session.events && session.events.length ? session.events[session.events.length - 1].state : null;
  if (lastState && Array.isArray(lastState.board) && lastState.board.length) {
    lines.push("", "## 终局场上阵容", "");
    for (const u of lastState.board) {
      const star = u.elite ? "★精锐" : "普态";
      const eq = u.equips && u.equips.length ? ` ｜ 装备：${u.equips.join("、")}` : "";
      lines.push(`- \`(${u.col},${u.row})\` **${u.name}**（${star}，朝向 ${u.facing || "right"}${eq}）`);
    }
  }
  lines.push("");
  return lines.join("\n");
}
