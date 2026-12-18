const byId = id => document.getElementById(id);
const symbols = {
  grid:"M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z",
  layers:"m2 7 10-5 10 5-10 5zM2 12l10 5 10-5M2 17l10 5 10-5",
  settings:"M3 6h9m4 0h5M3 18h3m4 0h11M14 4a2 2 0 1 0 .1 0M8 16a2 2 0 1 0 .1 0",
  screen:"M3 4h18v13H3zM8 21h8m-4-4v4", right:"m9 5 7 7-7 7", up:"m5 15 7-7 7 7",
  close:"M6 6l12 12M6 18 18 6", scan:"M3 8V4h5m8 0h5v4m0 8v4h-5M8 20H3v-4m2-4h14",
  eye:"M2 12Q12-3 22 12 12 27 2 12M9 12a3 3 0 1 0 6 0 3 3 0 1 0-6 0",
  step:"M5 4v16l12-8zM20 5v14", bolt:"M14 2 4 14h7l-1 8 10-13h-7z",
  play:"M6 4v16l14-8z",stop:"M5 5h14v14H5z",round:"M3 10a9 9 0 1 1 1 7M3 4v6h6M12 7v5l4 2",
  coin:"M3 12a9 9 0 1 0 18 0 9 9 0 0 0-18 0M12 8l4 4-4 4-4-4z",
  pulse:"M2 12h5l3-9 4 18 3-9h5",brain:"M5 5h14v14H5zM9 9h6v6H9zM9 5V2m6 3V2m4 7h3m-3 6h3m-7 4v3m-6-3v3m-4-7H2m3-6H2",
  map:"M3 5l6-2 6 3 6-2v15l-6 2-6-3-6 2zM9 3v15m6-12v15",camera:"M3 7h4l2-3h6l2 3h4v13H3zM8 13a4 4 0 1 0 8 0 4 4 0 1 0-8 0",
  pin:"M12 22Q5 14 5 9a7 7 0 1 1 14 0q0 5-7 13M9 9a3 3 0 1 0 6 0 3 3 0 1 0-6 0",
  shop:"M2 4h3l3 12h11l3-9H6M9 20h1m7 0h1", box:"m3 7 9-5 9 5v10l-9 5-9-5zM3 7l9 5 9-5m-9 5v10M8 4l9 5",
  group:"M3 20v-2a5 5 0 0 1 5-5h3a5 5 0 0 1 5 5v2M6 7a3.5 3.5 0 1 0 7 0 3.5 3.5 0 1 0-7 0M17 4q6 3 0 6m0 4q5 1 4 6",
  shield:"M12 2 3 6v6q1 6 9 10 8-4 9-10V6zM8 12l3 3 5-6",spawn:"M12 3 2 20h20zM12 10v3m0 3v.3"
};
function icon(name) {
  return '<svg aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="'+symbols[name]+'"/></svg>';
}
document.querySelectorAll("[data-icon]").forEach(el => el.innerHTML = icon(el.dataset.icon));

const modes = {
  check: ["开始自检","仅截图识别，不操作游戏"],
  dry: ["开始演练","模拟决策，不操作游戏"],
  single: ["启动单回合","自动买牌和部署，由你确认就绪"],
  auto: ["启动托管","自动买牌、部署和就绪，异常时自动恢复"]
};
let connected = false;
let pendingTask = "";
let statusEpoch = 0;
let metadataReady = false;
function syncControls() {
  const running = lastTaskStatus === "running";
  const stopping = lastTaskStatus === "stopping";
  byId("btnStart").disabled = !connected || !metadataReady || running || stopping || Boolean(pendingTask);
  byId("btnStop").disabled = !running || pendingTask === "stop";
  byId("topStop").hidden = !running || activeMainTab === "main";
  byId("topStop").disabled = byId("btnStop").disabled;
  byId("startLabel").textContent = pendingTask === "start" ? "正在启动" : running ? "任务运行中" : modes[currentMode][0];
  byId("modeHint").textContent = !connected ? "等待本地服务连接" : !metadataReady ? "正在读取配置" :
    running ? manualBadgeState(lastTaskStatus, lastTaskMode,{paused:manualPaused})[0] : modes[currentMode][1];
  byId("btnQuickPause").style.display = running && ["auto","single"].includes(lastTaskMode) ? "" : "none";
  document.querySelectorAll(".mode-opt").forEach(el => {
    el.disabled = running || stopping || !!pendingTask;
    const active = el.dataset.mode === (running ? lastTaskMode : currentMode);
    el.classList.toggle("active", active);
    el.setAttribute("aria-pressed", String(active));
  });
}
async function submitTask(kind, payload) {
  const start = kind === "start";
  if (pendingTask || byId(start ? "btnStart" : "btnStop").disabled) return;
  pendingTask = kind;
  statusEpoch++;
  syncControls();
  try {
    const res = await fetch(start ? byId("btnStart").dataset.endpoint : "/api/stop", {
      method:"POST", headers:{"Content-Type":"application/json"}, signal:AbortSignal.timeout(15000),
      body: start ? JSON.stringify(payload) : undefined
    });
    const data = await res.json();
    if (!res.ok || !data.ok) throw new Error(data.message || data.error || "操作失败");
    if (start && payload.reset_memory) clearAiMemoryView(true);
    lastTaskStatus = start ? "running" : "stopping";
    if (start) lastTaskMode = payload.mode;
    showToast(data.message || (start ? "任务已启动" : "正在停止"));
  } catch (e) {
    if (e.name === "TimeoutError") {
      connected = false;
      showToast("任务请求超时，正在重新确认状态");
    } else {
      showToast("任务请求失败 · " + e.message);
    }
  } finally {
    pendingTask = "";
    statusEpoch++;
    syncControls();
    pollStatus();
  }
}

function openSettingsPanel(id) {
  byId("settingsDialog").showModal();
  if (id) {
    byId(id).open = true;
    byId(id).querySelector("summary").focus();
  }
}
function openEquipPanel() {
  switchDockTab("manual");
  byId("btnAimEquip").focus({preventScroll:true});
}
function renderDecision(mem, metrics) {
  const preview = mem?.preview;
  const info = byId("previewInfo");
  info.hidden = !preview;
  if (preview) {
    const funds = preview.money_after_refresh ?? preview.money;
    const placement = preview.placement_note ? preview.placement_note + "  ·  " : "";
    info.textContent = "演练预览 · " + placement + ((preview.actions || []).join(" → ") || "未执行动作")
      + "  ·  预计余 " + funds + " 金  ·  " + preview.reason + "  ·  未操作游戏";
  }
  const d = preview ? preview.decision : mem?.decision;
  const valid = d?.label && !mem?.ocr?.unrecognized_check && (!mem.ocr?.round || d.round === Number(mem.ocr.round));
  const note = valid ? d.label + " · " + d.reason : "暂无本回合决策记录";
  byId("decisionNote").textContent = note;
  const display = byId("kpiAction");
  display.textContent = valid ? (preview ? "模拟 · " : "") + d.label : metrics.last_action || "等待启动";
  display.title = valid ? note : display.textContent;
}
async function loadConfiguration() {
  try {
    await loadMeta();
    metadataReady = true;
  } catch (e) {
    showToast("读取配置失败，正在重试");
    setTimeout(loadConfiguration, 4000);
  }
  syncControls();
}
async function pollStatus() {
  if (pollingInFlight || pendingTask) return;
  const epoch = statusEpoch;
  pollingInFlight = true;
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 8000);
  try {
    const res = await fetch('/api/status?since=' + lastSeq, { signal: controller.signal, cache: "no-store" });
    if (!res.ok) throw new Error(String(res.status));
    const d = await res.json();
    if (epoch !== statusEpoch) return;
    const restarted = (logSession && d.log_session && d.log_session !== logSession)
      || (Number.isFinite(d.last_seq) && d.last_seq < lastSeq);
    logSession = d.log_session || null;
    if (restarted) {
      lastSeq = 0;
      // 新服务可能已写入超过旧序号的日志，必须从头补取一次。
      if (d.last_seq && (!d.logs?.length || d.logs[0].seq > 1)) {
        const replay = await fetch("/api/status?since=0", { signal: controller.signal, cache: "no-store" });
        if (!replay.ok) throw new Error(String(replay.status));
        Object.assign(d, await replay.json());
        logSession = d.log_session || null;
      }
    }
    if (epoch !== statusEpoch) return;
    connected = true;
    if (restarted) byId("terminal").replaceChildren();
    const freshLogs = (d.logs || []).filter(item => (item.seq || 0) > lastSeq);
    lastSeq = d.last_seq ?? freshLogs.at(-1)?.seq ?? lastSeq;
    appendLogs(freshLogs);

    lastTaskStatus = String(d.status || "idle");
    lastTaskMode = String(d.config?.mode || "");
    const running = d.status === "running";
    const stopping = d.status === "stopping";
    const dot = document.getElementById("statusDot");
    if (dot) dot.className = "dot" + (running ? " running" : (stopping ? " stopping" : ""));
    const stTxt = document.getElementById("statusText");
    if (stTxt) stTxt.textContent = running ? "运行中" : (stopping ? "停止中…" : "待命中");
    const cacheEl = document.getElementById("cacheSizeTxt");
    if (cacheEl && d.cache_mb !== undefined && d.cache_mb !== null) {
      cacheEl.textContent = `${Number(d.cache_mb).toFixed(1)}\u00a0MB`;
    }

    if (d.active_preset !== undefined) {
      const changed = JSON.stringify(activePresetLive) !== JSON.stringify(d.active_preset);
      activePresetLive = d.active_preset || null;
      if (d.preset_summary) {
        presetsState.enabled = Boolean(d.preset_summary.enabled);
        presetsState.active_id = d.preset_summary.active_id || "";
      }
      if (changed) {
        if (activePresetLive) {
          const others = presetsState.presets.filter(p => p.id !== activePresetLive.id);
          presetsState.presets = [...others, activePresetLive];
        }
        syncPresetStatusBadges();
        renderLiveBoardTwin(latestAiMemory);
        if (latestAiMemory) renderSupplies(latestAiMemory);
      }
    }

    const m = d.metrics || {};

    document.getElementById("kpiSteps").textContent = String(m.steps || 0);

    if (d.manual) applyManualState(d.manual);

    if (d.ai_memory && !d.ai_memory.empty) {
      const sig = (d.ai_memory.ts !== undefined && d.ai_memory.ts !== null)
        ? String(d.ai_memory.ts)
        : JSON.stringify([d.ai_memory.updated_at, d.ai_memory.phase, d.ai_memory.ocr, d.ai_memory.board, d.ai_memory.shop]);
      if (sig !== lastMemSig) {
        lastMemSig = sig;
        renderAiMemory(d.ai_memory);
      }
    } else if (latestAiMemory !== null) {
      clearAiMemoryView(false);
    }

    renderLiveCounters(d.ai_memory?.ocr, m);
    renderDecision(d.ai_memory, m);
    if (typeof pollRelayStatus === "function") pollRelayStatus(false);
    syncControls();
    if (d.screenshot_ts) {
      latestAvailableShotTs = d.screenshot_ts;
      const autoStream = Boolean((document.getElementById("chkShotAutoStream") || {}).checked !== false);
      // 仅在（1）首次载入初始化几何尺寸，或（2）用户主动切到「实机原图」且开启自动流时拉取图片
      if (lastShotTs === 0) {
        fetchScreenshotFrame(d.screenshot_ts, d.screenshot_time || "", false);
      } else if (liveViewMode === "shot" && autoStream && d.screenshot_ts !== lastShotTs) {
        fetchScreenshotFrame(d.screenshot_ts, d.screenshot_time || "", true);
      }
    }
  } catch (e) {
    if (epoch === statusEpoch) {
      connected = false;
      byId("statusDot").className = "dot offline";
      byId("statusText").textContent = "服务断开";
      syncControls();
      console.warn("更新作战台状态失败", e);
    }
  } finally {
    clearTimeout(timeout);
    pollingInFlight = false;
    if (epoch !== statusEpoch) pollStatus();
  }
}

window.addEventListener("resize", () => {
  renderShotOverlay(latestAiMemory);
  const roiDlg = document.getElementById("roiEditorDialog");
  if (roiDlg && roiDlg.open) _updateRoiStageAspect();
});
// 侧栏直接检索并加入候补，不需要在整页干员库与棋盘之间反复滚动。
byId("quickOperator").addEventListener("input", ev => {
  const query = ev.target.value.trim().toLowerCase();
  const results = byId("quickMatches");
  results.replaceChildren();
  if (!query) return;
  const matches = allOperators.filter(op =>
    [op.name, ...(op.core_covenants || [])].some(x => x.toLowerCase().includes(query))
  ).slice(0, 8);
  if (!matches.length) results.textContent = "未找到干员";
  for (const op of matches) {
    const button = document.createElement("button");
    button.className = "btn btn-sm";
    button.textContent = "+ " + op.name;
    button.onclick = () => {
      if (!presetDraft.reserve_ops.includes(op.name)) toggleReserveOp(op.name);
      if (!presetDraft.reserve_ops.includes(op.name)) return;
      if (presetBrushOp !== op.name || presetBrushSource !== "reserve") setPresetBrush(op.name, "reserve");
      byId("quickOperator").value = "";
      results.replaceChildren();
    };
    results.appendChild(button);
  }
});
enhanceAllSelects();
initMainTabs();
initMemEditor();
renderEmptySlotsPlaceholders();
selectMode("check");
loadConfiguration();
scanDevices();
pollStatus();
setInterval(() => {
  if (!document.hidden) pollStatus();
}, 800);
document.addEventListener("visibilitychange", () => {
  if (!document.hidden) pollStatus();
});
