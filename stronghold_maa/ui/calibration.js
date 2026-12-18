// ── 静帧识别区域（ROI）与长宽比校准弹窗（零轮询 · PointerEvent 8手柄拖拽） ──
const ROI_HANDLES = ["nw", "n", "ne", "e", "se", "s", "sw", "w"];
let roiState = {
  nodes: [],
  aspectMode: "auto",
  shopExpanded: true,
  frameW: 1280,
  frameH: 720,
  hasScreenshot: false,
  autoViewport: null,
  defaults: {},
  viewportOverride: null,
  roiOverrides: {},
  activeKey: "viewport",
  dirty: false,
};
let roiDragState = null;

function _clampRoiRect(rc, minSpan) {
  const ms = minSpan || 0.015;
  let nx = Number(rc[0]);
  let ny = Number(rc[1]);
  let nw = Number(rc[2]);
  let nh = Number(rc[3]);
  if (!Number.isFinite(nx)) nx = 0;
  if (!Number.isFinite(ny)) ny = 0;
  if (!Number.isFinite(nw)) nw = ms;
  if (!Number.isFinite(nh)) nh = ms;
  nx = Math.max(0, Math.min(1 - ms, nx));
  ny = Math.max(0, Math.min(1 - ms, ny));
  nw = Math.max(ms, Math.min(1 - nx, nw));
  nh = Math.max(ms, Math.min(1 - ny, nh));
  return [
    Math.round(nx * 1e6) / 1e6,
    Math.round(ny * 1e6) / 1e6,
    Math.round(nw * 1e6) / 1e6,
    Math.round(nh * 1e6) / 1e6,
  ];
}

function _getRoiRect(key) {
  if (key === "viewport") {
    return roiState.viewportOverride || roiState.defaults.viewport || [0, 0, 1, 1];
  }
  return roiState.roiOverrides[key] || roiState.defaults[key] || [0.1, 0.1, 0.2, 0.1];
}

function _isRoiModified(key) {
  return key === "viewport" ? Boolean(roiState.viewportOverride) : Boolean(roiState.roiOverrides[key]);
}

function _setRoiRect(key, rc) {
  const minSpan = key === "viewport" ? 0.35 : 0.015;
  const clean = _clampRoiRect(rc, minSpan);
  if (key === "viewport") {
    if (clean[0] <= 0.002 && clean[1] <= 0.002 && clean[2] >= 0.996 && clean[3] >= 0.996) {
      roiState.viewportOverride = null;
    } else {
      roiState.viewportOverride = clean;
      if (roiState.aspectMode === "16:9") {
        roiState.aspectMode = "custom";
        const sel = document.getElementById("roiAspectSel");
        if (sel) sel.value = "custom";
      }
    }
  } else {
    roiState.roiOverrides[key] = clean;
  }
  roiState.dirty = true;
}

function _updateRoiStageAspect() {
  const inner = document.getElementById("roiStageInner");
  const outer = inner ? inner.parentElement : null;
  if (!inner || !outer) return;
  const w = Math.max(16, Number(roiState.frameW) || 1280);
  const h = Math.max(16, Number(roiState.frameH) || 720);
  const ar = w / h;
  const availW = Math.max(120, outer.clientWidth - 16);
  const availH = Math.max(120, outer.clientHeight - 16);
  let boxW = availW;
  let boxH = boxW / ar;
  if (boxH > availH) {
    boxH = availH;
    boxW = boxH * ar;
  }
  inner.style.width = `${Math.floor(boxW)}px`;
  inner.style.height = `${Math.floor(boxH)}px`;
  inner.style.aspectRatio = `${w} / ${h}`;
  const infoEl = document.getElementById("roiFrameInfo");
  if (infoEl) {
    infoEl.textContent = `参考帧：${w}×${h}（比例 ${ar.toFixed(3)} · ${roiState.hasScreenshot ? "已加载静帧" : "参考网格"}）`;
  }
}

function _loadRoiSnapshotImage() {
  const img = document.getElementById("roiStageImg");
  const empty = document.getElementById("roiStageEmpty");
  if (!img || !empty) return;
  if (!roiState.hasScreenshot) {
    img.style.display = "none";
    img.removeAttribute("src");
    empty.style.display = "flex";
    return;
  }
  img.onload = () => {
    if (img.naturalWidth > 0 && img.naturalHeight > 0) {
      roiState.frameW = img.naturalWidth;
      roiState.frameH = img.naturalHeight;
    }
    img.style.display = "block";
    empty.style.display = "none";
    _updateRoiStageAspect();
  };
  img.onerror = () => {
    img.style.display = "none";
    empty.style.display = "flex";
  };
  img.src = `/api/screenshot?fmt=jpeg&q=88&t=${Date.now()}`;
}

function _applyRoiPayload(data, keepDraft) {
  if (!data || !data.ok) return;
  roiState.nodes = Array.isArray(data.nodes) ? data.nodes : roiState.nodes;
  const fr = data.frame || {};
  roiState.frameW = Number(fr.width) || 1280;
  roiState.frameH = Number(fr.height) || 720;
  roiState.hasScreenshot = Boolean(fr.has_screenshot);
  roiState.autoViewport = Array.isArray(fr.auto_viewport) ? fr.auto_viewport : null;
  roiState.defaults = data.defaults || {};

  const sel = document.getElementById("roiAspectSel");
  if (sel && Array.isArray(data.aspect_presets) && data.aspect_presets.length) {
    const prevVal = keepDraft ? roiState.aspectMode : String((data.config && data.config.aspect_mode) || "auto");
    sel.innerHTML = data.aspect_presets
      .map(p => `<option value="${escHtml(p.id)}">${escHtml(p.label)}</option>`)
      .join("");
    sel.value = prevVal;
  }

  if (!keepDraft) {
    const cfg = data.config || {};
    roiState.aspectMode = String(cfg.aspect_mode || "auto");
    roiState.viewportOverride = Array.isArray(cfg.viewport) ? cfg.viewport.slice(0, 4) : null;
    roiState.roiOverrides = {};
    if (cfg.rois && typeof cfg.rois === "object") {
      for (const [k, v] of Object.entries(cfg.rois)) {
        if (Array.isArray(v) && v.length === 4) {
          roiState.roiOverrides[k] = v.slice(0, 4);
        }
      }
    }
    roiState.dirty = false;
    if (sel) sel.value = roiState.aspectMode;
  }

  const cntHint = document.getElementById("roiNodeCountHint");
  if (cntHint) cntHint.textContent = `${roiState.nodes.length} 个可编辑节点 · 静帧预览`;
  const autoTag = document.getElementById("roiAutoVpTag");
  if (autoTag) {
    if (roiState.autoViewport && (roiState.autoViewport[0] > 0.005 || roiState.autoViewport[1] > 0.005)) {
      autoTag.textContent = `检测到黑边 (${(roiState.autoViewport[2] * 100).toFixed(1)}%×${(roiState.autoViewport[3] * 100).toFixed(1)}%)`;
    } else {
      autoTag.textContent = roiState.hasScreenshot ? "无明显黑边" : "";
    }
  }
  const btnExp = document.getElementById("btnRoiCamExp");
  const btnCol = document.getElementById("btnRoiCamCol");
  if (btnExp) btnExp.classList.toggle("btn-sync", Boolean(roiState.shopExpanded));
  if (btnCol) btnCol.classList.toggle("btn-sync", !roiState.shopExpanded);

  _updateRoiStageAspect();
  renderRoiNodeList();
  renderRoiBoxes();
  syncRoiCoordInputs();
}

function renderRoiNodeList() {
  const box = document.getElementById("roiNodeList");
  if (!box) return;
  let modCnt = roiState.viewportOverride ? 1 : 0;
  modCnt += Object.keys(roiState.roiOverrides).length;
  const modTag = document.getElementById("roiModCountTag");
  if (modTag) modTag.textContent = `${modCnt} 项自定义`;
  box.innerHTML = roiState.nodes.map(n => {
    const isAct = n.key === roiState.activeKey;
    const isMod = _isRoiModified(n.key);
    const isVp = n.key === "viewport";
    return `<button type="button" class="roi-node-btn${isAct ? " active" : ""}${isVp ? " is-vp" : ""}" onclick="selectRoiNode(${jsAttr(n.key)})">`
      + `<span class="roi-node-title">${escHtml(n.label)}<span class="roi-node-key">(${escHtml(n.key)})</span></span>`
      + (isMod ? `<span class="roi-badge-mod">已改</span>` : "")
      + `</button>`;
  }).join("");
}

function syncRoiCoordInputs() {
  const key = roiState.activeKey || "viewport";
  const meta = roiState.nodes.find(n => n.key === key) || { label: key, hint: "" };
  const rc = _getRoiRect(key);
  const nameEl = document.getElementById("roiActiveNodeName");
  if (nameEl) nameEl.textContent = `当前：${meta.label}`;
  const hintEl = document.getElementById("roiActiveNodeHint");
  if (hintEl) hintEl.textContent = meta.hint || "";
  const roEl = document.getElementById("roiCoordReadout");
  if (roEl) {
    roEl.textContent = `X=${(rc[0] * 100).toFixed(2)}%, Y=${(rc[1] * 100).toFixed(2)}%, W=${(rc[2] * 100).toFixed(2)}%, H=${(rc[3] * 100).toFixed(2)}%`;
  }
  const inX = document.getElementById("roiInX");
  const inY = document.getElementById("roiInY");
  const inW = document.getElementById("roiInW");
  const inH = document.getElementById("roiInH");
  if (inX) inX.value = (rc[0] * 100).toFixed(2);
  if (inY) inY.value = (rc[1] * 100).toFixed(2);
  if (inW) inW.value = (rc[2] * 100).toFixed(2);
  if (inH) inH.value = (rc[3] * 100).toFixed(2);
  const stEl = document.getElementById("roiSaveStatus");
  if (stEl) {
    stEl.textContent = roiState.dirty
      ? "有未保存更改，请点击左下角「保存生效」"
      : "修改后点击左下角「保存生效」写入 presets/roi_overrides.json";
  }
}

function renderRoiBoxes() {
  const layer = document.getElementById("roiBoxesLayer");
  if (!layer) return;
  layer.innerHTML = "";
  for (const n of roiState.nodes) {
    const key = n.key;
    const rc = _getRoiRect(key);
    const isAct = key === roiState.activeKey;
    const isVp = key === "viewport";
    const isMod = _isRoiModified(key);
    const div = document.createElement("div");
    div.className = "roi-box"
      + (isVp ? " is-viewport" : "")
      + (isMod ? " is-modified" : "")
      + (isAct ? " is-active" : "");
    div.dataset.key = key;
    div.style.left = `${rc[0] * 100}%`;
    div.style.top = `${rc[1] * 100}%`;
    div.style.width = `${rc[2] * 100}%`;
    div.style.height = `${rc[3] * 100}%`;

    const tag = document.createElement("span");
    tag.className = "roi-box-tag";
    tag.textContent = isVp ? "有效画面" : n.label.replace(/（.*?）/g, "");
    div.appendChild(tag);

    div.addEventListener("pointerdown", (ev) => {
      if (ev.target && ev.target.classList && ev.target.classList.contains("roi-handle")) return;
      ev.stopPropagation();
      if (roiState.activeKey !== key) {
        roiState.activeKey = key;
        renderRoiNodeList();
        renderRoiBoxes();
        syncRoiCoordInputs();
        const freshBox = layer.querySelector(`.roi-box[data-key="${key}"]`);
        if (freshBox) _beginRoiDrag(ev, freshBox, key, "move");
        return;
      }
      _beginRoiDrag(ev, div, key, "move");
    });

    if (isAct) {
      for (const dir of ROI_HANDLES) {
        const hd = document.createElement("span");
        hd.className = "roi-handle";
        hd.dataset.dir = dir;
        hd.addEventListener("pointerdown", (ev) => {
          ev.stopPropagation();
          _beginRoiDrag(ev, hd, key, dir);
        });
        div.appendChild(hd);
      }
    }
    layer.appendChild(div);
  }
}

function _beginRoiDrag(ev, captureEl, key, mode) {
  const inner = document.getElementById("roiStageInner");
  if (!inner) return;
  const bounds = inner.getBoundingClientRect();
  if (bounds.width <= 0 || bounds.height <= 0) return;
  const startRect = _getRoiRect(key).slice(0, 4);
  roiDragState = {
    key,
    mode,
    pointerId: ev.pointerId,
    captureEl,
    startX: ev.clientX,
    startY: ev.clientY,
    boundsW: bounds.width,
    boundsH: bounds.height,
    startRect,
  };
  try {
    captureEl.setPointerCapture(ev.pointerId);
  } catch (_e) {}
  const onMove = (mev) => {
    if (!roiDragState || mev.pointerId !== roiDragState.pointerId) return;
    const dx = (mev.clientX - roiDragState.startX) / roiDragState.boundsW;
    const dy = (mev.clientY - roiDragState.startY) / roiDragState.boundsH;
    const minSpan = roiDragState.key === "viewport" ? 0.35 : 0.015;
    let [x, y, w, h] = roiDragState.startRect;
    let x2 = x + w;
    let y2 = y + h;
    const m = roiDragState.mode;
    if (m === "move") {
      x = Math.max(0, Math.min(1 - w, x + dx));
      y = Math.max(0, Math.min(1 - h, y + dy));
      _setRoiRect(roiDragState.key, [x, y, w, h]);
    } else {
      if (m.includes("w")) x = Math.max(0, Math.min(x2 - minSpan, x + dx));
      if (m.includes("e")) x2 = Math.min(1, Math.max(x + minSpan, x2 + dx));
      if (m.includes("n")) y = Math.max(0, Math.min(y2 - minSpan, y + dy));
      if (m.includes("s")) y2 = Math.min(1, Math.max(y + minSpan, y2 + dy));
      _setRoiRect(roiDragState.key, [x, y, x2 - x, y2 - y]);
    }
    const layer = document.getElementById("roiBoxesLayer");
    const activeDiv = layer ? layer.querySelector(`.roi-box[data-key="${roiDragState.key}"]`) : null;
    const cur = _getRoiRect(roiDragState.key);
    if (activeDiv) {
      activeDiv.style.left = `${cur[0] * 100}%`;
      activeDiv.style.top = `${cur[1] * 100}%`;
      activeDiv.style.width = `${cur[2] * 100}%`;
      activeDiv.style.height = `${cur[3] * 100}%`;
      activeDiv.classList.toggle("is-modified", _isRoiModified(roiDragState.key));
    }
    syncRoiCoordInputs();
  };
  const onEnd = (uev) => {
    if (!roiDragState || uev.pointerId !== roiDragState.pointerId) return;
    try {
      roiDragState.captureEl.releasePointerCapture(uev.pointerId);
    } catch (_e) {}
    captureEl.removeEventListener("pointermove", onMove);
    captureEl.removeEventListener("pointerup", onEnd);
    captureEl.removeEventListener("pointercancel", onEnd);
    roiDragState = null;
    renderRoiNodeList();
  };
  captureEl.addEventListener("pointermove", onMove);
  captureEl.addEventListener("pointerup", onEnd);
  captureEl.addEventListener("pointercancel", onEnd);
}

function selectRoiNode(key) {
  roiState.activeKey = String(key || "viewport");
  renderRoiNodeList();
  renderRoiBoxes();
  syncRoiCoordInputs();
}

function onRoiCoordInputChange() {
  const x = (parseFloat((document.getElementById("roiInX") || {}).value) || 0) / 100;
  const y = (parseFloat((document.getElementById("roiInY") || {}).value) || 0) / 100;
  const w = (parseFloat((document.getElementById("roiInW") || {}).value) || 0) / 100;
  const h = (parseFloat((document.getElementById("roiInH") || {}).value) || 0) / 100;
  _setRoiRect(roiState.activeKey, [x, y, w, h]);
  renderRoiNodeList();
  renderRoiBoxes();
  syncRoiCoordInputs();
}

async function _fetchRoiConfig(aspectPreview, keepDraft) {
  const qs = new URLSearchParams();
  if (aspectPreview) qs.set("aspect_mode", aspectPreview);
  qs.set("shop_expanded", roiState.shopExpanded ? "1" : "0");
  const r = await fetch(`/api/roi-config?${qs.toString()}`, { cache: "no-store" });
  const data = await r.json();
  if (!r.ok || !data.ok) {
    throw new Error(data.error || `HTTP ${r.status}`);
  }
  _applyRoiPayload(data, keepDraft);
  return data;
}

async function openRoiEditor() {
  const dlg = document.getElementById("roiEditorDialog");
  if (!dlg) return;
  if (!dlg._roiCloseBound) {
    dlg._roiCloseBound = true;
    dlg.addEventListener("close", () => {
      dlg.returnValue = "";
      roiDragState = null;
    });
  }
  if (!dlg.open) dlg.showModal();
  try {
    await _fetchRoiConfig("", false);
    _loadRoiSnapshotImage();
  } catch (e) {
    showToast(`读取识别区配置失败：${e.message || e}`);
  }
}

function closeRoiEditor() {
  const dlg = document.getElementById("roiEditorDialog");
  if (dlg && dlg.open) dlg.close("cancel");
}

async function onRoiAspectChange() {
  const sel = document.getElementById("roiAspectSel");
  const mode = sel ? String(sel.value || "auto") : "auto";
  roiState.aspectMode = mode;
  if (mode === "16:9") {
    roiState.viewportOverride = null;
  }
  roiState.dirty = true;
  try {
    await _fetchRoiConfig(mode, true);
  } catch (e) {
    showToast(`切换比例预览失败：${e.message || e}`);
  }
}

async function onRoiCamModeChange(expanded) {
  roiState.shopExpanded = Boolean(expanded);
  try {
    await _fetchRoiConfig(roiState.aspectMode, true);
  } catch (e) {
    showToast(`切换参考视角失败：${e.message || e}`);
  }
}

function resetCurrentRoiNode() {
  const key = roiState.activeKey;
  if (key === "viewport") {
    roiState.viewportOverride = null;
  } else {
    delete roiState.roiOverrides[key];
  }
  roiState.dirty = true;
  renderRoiNodeList();
  renderRoiBoxes();
  syncRoiCoordInputs();
}

async function resetAllRoiNodes() {
  try {
    const r = await fetch("/api/roi-config/reset", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ aspect_mode: roiState.aspectMode || "auto" }),
    });
    const data = await r.json();
    if (!r.ok || !data.ok) {
      showToast(`重置失败：${data.error || r.status}`);
      return;
    }
    _applyRoiPayload(data, false);
    showToast("已重置全部识别区为默认坐标");
  } catch (e) {
    showToast(`重置失败：${e.message || e}`);
  }
}

async function captureFreshRoiFrame() {
  const btn = document.getElementById("btnRoiGrab");
  if (btn) btn.disabled = true;
  try {
    const r = await fetch("/api/capture-frame", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(selectedDevice()),
    });
    const data = await r.json();
    if (!r.ok || !data.ok) {
      showToast(data.message || data.error || "抓帧失败，请确认模拟器或游戏窗口已连接");
      return;
    }
    await _fetchRoiConfig(roiState.aspectMode, true);
    _loadRoiSnapshotImage();
    showToast("已抓取最新静帧");
  } catch (e) {
    showToast(`抓帧失败：${e.message || e}`);
  } finally {
    if (btn) btn.disabled = false;
  }
}

async function saveRoiConfig() {
  const btn = document.getElementById("btnRoiSave");
  if (btn) btn.disabled = true;
  try {
    const payload = {
      aspect_mode: roiState.aspectMode || "auto",
      viewport: roiState.viewportOverride,
      rois: roiState.roiOverrides,
    };
    const r = await fetch("/api/roi-config", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await r.json();
    if (!r.ok || !data.ok) {
      showToast(`保存失败：${data.error || r.status}`);
      return;
    }
    _applyRoiPayload(data, false);
    showToast("识别区与比例配置已保存并热生效");
    const dlg = document.getElementById("roiEditorDialog");
    if (dlg && dlg.open) dlg.close("save");
  } catch (e) {
    showToast(`保存失败：${e.message || e}`);
  } finally {
    if (btn) btn.disabled = false;
  }
}
