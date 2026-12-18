function getMapMeta(mapId) {
  if (mapId && mapById.has(mapId)) return mapById.get(mapId);
  return allMaps[0] || null;
}

function buildMapTerrainInfo(mapObj) {
  const routeSet = new Set();
  const specialMap = new Map();
  const leftGates = [false, false, false, false];
  const rightGates = [false, false, false, false];
  const cells = [];

  if (mapObj && Array.isArray(mapObj.routes)) {
    mapObj.routes.forEach(rt => {
      (Array.isArray(rt.cells) ? rt.cells : []).forEach(pt => {
        if (Array.isArray(pt) && pt.length >= 2) {
          routeSet.add(`${pt[0]},${pt[1]}`);
        }
      });
    });
  }
  if (mapObj && mapObj.terrain && typeof mapObj.terrain === "object") {
    Object.entries(mapObj.terrain).forEach(([kind, pts]) => {
      (Array.isArray(pts) ? pts : []).forEach(pt => {
        if (Array.isArray(pt) && pt.length >= 2) {
          specialMap.set(`${pt[0]},${pt[1]}`, kind);
        }
      });
    });
  }

  const rows = (mapObj && Array.isArray(mapObj.cells)) ? mapObj.cells : [];
  for (let r = 0; r < 4; r++) {
    const line = String(rows[r] || "");
    // 蓝门通常在 col -1 (idx 1) 或 col -2 (idx 0)
    if (line[1] === "D" || line[0] === "D") leftGates[r] = true;
    // 红门通常在 col 7 (idx 9) 或 col 8 (idx 10)
    if (line[9] === "S" || line[10] === "S" || line[11] === "S") rightGates[r] = true;
    for (let c = 0; c < 7; c++) {
      const ch = line[c + 2] || "G";
      const key = `${c},${r}`;
      const sp = specialMap.get(key) || "";
      let kind = "route";
      if (ch === "X") kind = "obstacle";
      else if (ch === "H") kind = "high";
      else if (ch === "G" || ch === "T") {
        kind = routeSet.has(key) ? "route" : "sealed";
      }
      cells.push({ col: c, row: r, ch, terrain_kind: kind, special: sp });
    }
  }
  return { cells, leftGates, rightGates, routeSet, specialMap };
}

function renderGatesAndRoutes(leftId, rightId, svgId, mapObj) {
  const info = buildMapTerrainInfo(mapObj);
  const leftEl = document.getElementById(leftId);
  const rightEl = document.getElementById(rightId);
  if (leftEl) {
    leftEl.innerHTML = info.leftGates.map((isD, r) =>
      `<div class="gate-slot${isD ? " is-defense" : ""}" title="${isD ? `蓝门防御点 (-1,${r})` : `左边界 R${r}`}">${isD ? '<i data-icon="shield">' + icon("shield") + '</i>蓝门' : `R${r}`}</div>`
    ).join("");
  }
  if (rightEl) {
    rightEl.innerHTML = info.rightGates.map((isS, r) =>
      `<div class="gate-slot${isS ? " is-spawn" : ""}" title="${isS ? `红门出怪口 (7,${r})` : `右边界 R${r}`}">${isS ? '<i data-icon="spawn">' + icon("spawn") + '</i>红门' : `R${r}`}</div>`
    ).join("");
  }
  const svg = document.getElementById(svgId);
  if (svg) {
    const routes = (mapObj && Array.isArray(mapObj.routes)) ? mapObj.routes : [];
    // 坐标系映射：col -1 -> x=24, col 0..6 -> x=50..850 (9列等分简化视图 900x400), col 7 -> x=876
    const mapX = (c) => {
      if (c <= -1) return 22;
      if (c >= 7) return 878;
      return 52 + (c + 0.5) * (796 / 7);
    };
    const mapY = (r) => (Math.max(0, Math.min(3, r)) + 0.5) * 100;
    const paths = [];
    const arrows = new Set();
    routes.forEach((rt, idx) => {
      const pts = (Array.isArray(rt.cells) ? rt.cells : [])
        .filter(p => Array.isArray(p) && p.length >= 2)
        .map(p => `${mapX(Number(p[0])).toFixed(1)},${mapY(Number(p[1])).toFixed(1)}`);
      if (pts.length >= 2) {
        const d = "M " + pts.join(" L ");
        for (let i=1; i<pts.length; i++) {
          const [x,y] = pts[i-1].split(",").map(Number);
          const [u,v] = pts[i].split(",").map(Number);
          if (x === u && y === v) continue;
          const rotation = Math.atan2(v-y,u-x)*180/Math.PI;
          const transform = "translate("+(x+u)/2+" "+(y+v)/2+") rotate("+rotation+")";
          arrows.add('<path d="M-6 -6 3 0 -6 6Z" fill="#ffc387" transform="'+transform+'"/>');
        }
        paths.push(`<path class="route-path-glow" d="${d}" />`);
        paths.push(`<path class="route-path-line${idx % 2 === 1 ? " alt" : ""}" d="${d}" />`);
      }
    });
    svg.innerHTML = paths.join("") + [...arrows].join("");
  }
  return info;
}

function renderLiveBoardTwin(mem) {
  const selMapVal = String((document.getElementById("selMap") || {}).value || "").trim();
  const liveMap = mem?.match?.map_locked === false ? "" : mem?.match?.map_id;
  const preview = lastTaskStatus !== "running" && selMapVal && liveMap !== selMapVal;
  const mapId = (preview && selMapVal) || liveMap || selMapVal || activePresetLive?.map_id || "m01";
  if (preview) mem = null;
  const pending = mem?.match?.map_locked === false || (!mem && lastTaskStatus === "running" && !selMapVal);
  const mapObj = pending ? null : getMapMeta(mapId);
  byId("stageMapLabel").textContent = pending ? "等待识别地图" : mapObj ? mapObj.id.toUpperCase() + "  " + mapObj.name : "地图预览";
  byId("mapState").textContent = pending ? "未锁定" : !mem ? "地图预览" : mem.match?.map_locked ? "已锁定" : "待识别";

  const hp = mem?.ocr?.hp;
  byId("mapHealth").textContent = hp == null || mem.ocr.unrecognized_check ? "" : "生命 " + hp;
  const info = renderGatesAndRoutes("twinLeftGates", "twinRightGates", "twinRouteSvg", mapObj);
  const baseByXy = new Map();
  info.cells.forEach(tc => baseByXy.set(`${tc.col},${tc.row}`, tc));

  const liveByXy = new Map();
  if (mem && mem.board && Array.isArray(mem.board.cells)) {
    mem.board.cells.forEach(c => {
      liveByXy.set(`${Number(c.col) || 0},${Number(c.row) || 0}`, c);
    });
  }

  const activePreset = activePresetLive || (lastTaskStatus === "running" && mem?.preset?.enabled ? mem.preset : null);
  const presetByXy = new Map();
  if (activePreset && Array.isArray(activePreset.units)) {
    activePreset.units.forEach(u => presetByXy.set(`${Number(u.col) || 0},${Number(u.row) || 0}`, u));
  }

  const boardGrid = document.getElementById("memBoardGrid");
  if (!boardGrid) return;

  const htmlParts = [];
  let exactMatched = 0;
  for (let r = 0; r < 4; r++) {
    for (let c = 0; c < 7; c++) {
      const key = `${c},${r}`;
      const base = baseByXy.get(key) || { terrain_kind: "route", special: "" };
      const lc = liveByXy.get(key) || {};
      const tk = pending ? "unknown" : lc.terrain_kind || base.terrain_kind || "route";
      const sp = pending ? "" : lc.special || base.special || "";
      const spBadge = sp ? `<span class="mem-sp ${escHtml(sp)}">${escHtml(SPECIAL_CN[sp] || sp)}</span>` : "";

      const unitName = lc.name || lc.live_unit || "";
      const isLive = Boolean(lc.live_occupied || unitName);
      const isElite = (lc.elite !== undefined && lc.elite !== null) ? Boolean(lc.elite) : Boolean(lc.live_elite);
      const facing = lc.facing || lc.live_facing || "right";
      const equips = Array.isArray(lc.equips) ? lc.equips : [];
      const pTarget = pending ? null : presetByXy.get(key) || null;
      const plannedUnit = pending ? "" : lc.planned_unit;
      const isExactPreset = Boolean(pTarget && isLive && unitName === pTarget.name);
      if (isExactPreset) exactMatched += 1;

      let body = "";
      let topFaceBadge = "";
      if (isLive) {
        const arr = facingArrow(facing);
        topFaceBadge = `<span class="facing-pill" title="朝向 ${escHtml(arr || "→")}">${escHtml(arr || "→")}</span>`;
        const av = unitName ? renderAvatarHtml(unitName, "sm") : `<span class="op-av-fallback sm">?</span>`;
        const star = isElite ? `<span class="star">★</span>` : "";
        const okDot = isExactPreset ? `<span class="preset-ok-dot" title="已按预设精确就位">✓</span>` : "";
        const meta = unitName ? `${lc.live_role || (opByName.get(unitName) || {}).profession || ""}${lc.live_tier || (opByName.get(unitName) || {}).tier || ""}` : "未记名";
        body += `<div class="unit-token${unitName ? "" : " anon"}" title="${escHtml(unitName || "占位")}${isElite ? "★" : ""} ${arr}">` +
          `${av}<div class="unit-token-meta">` +
          `<div class="unit-token-name"><span class="mem-unit-live">${escHtml(unitName || "占位")}</span>${star}${okDot}</div>` +
          `<div class="unit-token-sub">${escHtml(meta)}</div>` +
          `</div></div>`;
        if (equips.length) {
          body += `<div class="mem-unit-eq" title="${escHtml(equips.join(" + "))}">${escHtml(equips.join(" · "))}</div>`;
        }
      }
      if (pTarget && !isExactPreset) {
        const pLbl = `预设 ${pTarget.name}${pTarget.elite_goal ? "★" : ""} ${facingArrow(pTarget.facing)}`;
        body += `<div class="preset-ghost" title="${escHtml(pLbl)}">${escHtml(pLbl)}</div>`;
      } else if (plannedUnit && (!isLive || plannedUnit !== unitName)) {
        const pLbl = `${isLive ? "拟:" : "→"}${lc.planned_unit}${lc.planned_elite ? "★" : ""}${facingArrow(lc.planned_facing)}`;
        body += `<div class="mem-unit-plan" title="${escHtml(pLbl)}">${escHtml(pLbl)}</div>`;
      }

      const hoverName = unitName || (pTarget ? pTarget.name : (plannedUnit || ""));
      const hoverFacing = unitName ? facing : (pTarget ? pTarget.facing : (lc.planned_facing || "right"));
      const cls = `mem-cell t-${escHtml(tk)}${isLive ? " has-live" : ""}${plannedUnit ? " has-plan" : ""}${aimEquipMode ? " aim-ready" : ""}`;
      const hoverAttrs = hoverName
        ? ` onmouseenter='highlightBoardRange("memBoardGrid",${c},${r},${jsAttr(hoverName)},${jsAttr(hoverFacing)})' onmouseleave='clearBoardRange("memBoardGrid")'`
        : "";
      htmlParts.push(
        `<div class="${cls}" data-xy="${key}" onclick="onLiveBoardCellClick(${c},${r})"${hoverAttrs}>` +
        `<div class="mem-cell-top"><span>${c},${r} <span class="terrain-tag">${escHtml(TERRAIN_TAG[tk] || "?")}</span></span><span class="cell-top-right">${spBadge}${topFaceBadge}</span></div>` +
        `<div style="display:flex;flex-direction:column;gap:2px;min-width:0">${body}</div>` +
        `</div>`
      );
    }
  }
  const markup = htmlParts.join("");
  if (boardGrid._markup !== markup) {
    boardGrid.innerHTML = markup;
    boardGrid._markup = markup;
  }

  const prog = document.getElementById("twinPresetProgress");
  if (prog) {
    if (pending) {
      prog.textContent = lastTaskStatus === "running" && lastTaskMode === "auto"
        ? "正在自动复核，未锁定时仅使用所有地图通用的空格" : "请展开商店，或在「本局地图」手动确认";
      prog.style.color = "#ffbc70";
    } else if (activePreset && Array.isArray(activePreset.units) && activePreset.units.length) {
      const tot = activePreset.units.length;
      const owned = activePreset.owned !== undefined ? activePreset.owned : exactMatched;
      prog.textContent = `预设「${activePreset.name}」：已持有 ${owned}/${tot} · 精确就位 ${exactMatched}/${tot}`;
      prog.style.color = "#8ee7f7";
    } else {
      prog.textContent = aimEquipMode ? "点格穿装已开启：直接点击任意干员格位" : "悬停干员预览攻击范围 · 点击格位纠错";
      prog.style.color = aimEquipMode ? "#8ee7f7" : "";
    }
  }
}

function emptySlot(slot) {
  return '<div class="slot-card empty" title="空位 #' + slot + '">#' + slot + '</div>';
}
function renderEmptySlotsPlaceholders() {
  for (const [id, count] of [["memShopGrid",6],["memEquipGrid",5],["memBenchGrid",10]]) {
    const grid = byId(id);
    if (!grid.children.length) grid.innerHTML = Array.from({length:count}, (_,i) => emptySlot(i)).join("");
  }
}

// 增量快照可能只包含有卡的槽位，按槽号补齐，不让空帧残留上一次识别。
function fixedSlots(items, count, render) {
  const slots = new Map((Array.isArray(items) ? items : []).map((item,i) => [Number(item.slot ?? i), item]));
  return Array.from({length:count}, (_,i) => slots.has(i) ? render({...slots.get(i),slot:i}) : emptySlot(i)).join("");
}

function renderSupplies(mem) {
  const ocr = mem.ocr || {};
  const activePreset = activePresetLive || (lastTaskStatus === "running" && mem.preset?.enabled ? mem.preset : null);
  const presetTargetNames = new Set();
  if (activePreset) {
    (activePreset.units || []).forEach(u => presetTargetNames.add(u.name));
    (activePreset.reserve_ops || []).forEach(n => presetTargetNames.add(n));
  }

  const shopGrid = document.getElementById("memShopGrid");
  if (shopGrid && ocr.unrecognized_check) {
    shopGrid.innerHTML = '<span class="mem-pill">未识别到商店</span>';
  } else if (shopGrid) {
    shopGrid.innerHTML = fixedSlots(mem.shop, 6, sc => {
        const name = sc.name || sc.synced_name || sc.ocr_name || "";
        const isConfirmed = sc.inspect_status === "confirmed";
        const isPresetHit = Boolean(!sc.bought && name && presetTargetNames.has(name));
        let cls = "slot-card";
        if (!name && !sc.uncertain) return emptySlot(sc.slot);
        if (sc.bought) cls += " bought";
        else if (sc.avoid_blocked) cls += " avoid";
        else if (sc.uncertain) cls += " warn";
        else if (isConfirmed) cls += " confirmed occ";
        else if (name) cls += " occ";
        if (isPresetHit) cls += " is-preset-hit";
        const rawPrice = sc.cost !== null && sc.cost !== undefined
          ? sc.cost
          : (sc.synced_price !== null && sc.synced_price !== undefined ? sc.synced_price : sc.ocr_price);
        const priceTxt = rawPrice !== null && rawPrice !== undefined ? `${rawPrice}金` : "-";
        const covTxt = Array.isArray(sc.covenants) ? sc.covenants.join("/") : "";
        const kindVal = sc.kind || sc.synced_kind;
        const sub = sc.bought ? "已买/空" : (name ? `${kindVal === "equipment" ? "装备" : "干员"}${sc.synced_tier ? sc.synced_tier + "阶" : ""} · ${priceTxt}` : "空");
        const confTxt = sc.confidence ? `${Math.round(sc.confidence * 100)}%` : "";
        const tag2 = sc.avoid_blocked ? "避开" : (sc.uncertain ? `待查 ${confTxt}` : (isConfirmed ? `✓ ${covTxt || "已确认"}` : (covTxt || confTxt)));
        const hitBadge = isPresetHit ? `<span class="slot-preset-tag">预设</span>` : "";
        return `<div class="${cls}"><div style="display:flex;align-items:center;justify-content:space-between"><span class="tnum">#${sc.slot}</span>${hitBadge}</div><b title="${escHtml(name || "空")}">${escHtml(name || "空")}</b><div class="tnum">${escHtml(sub)}</div><div style="white-space:nowrap;overflow:hidden;text-overflow:ellipsis">${escHtml(tag2)}</div></div>`;
    });
  }

  // 5) 装备区 5 格
  const eqGrid = document.getElementById("memEquipGrid");
  if (eqGrid) {
    const eqRoleCn = { dps: "输出装", tank: "坦装", special: "神器", any: "通用" };
    eqGrid.innerHTML = fixedSlots(mem.equip_slots, 5, eq => {
        const isOpErr = eq.inspected_kind === "operator";
        const eqName = eq.inspected_name || eq.name || "";
        const isOccluded = Boolean(eq.occluded) && !eqName && !eq.visual_occupied;
        if (!isOpErr && !isOccluded && !eqName && !eq.visual_occupied) return emptySlot(eq.slot);
        let cls = "slot-card";
        if (isOpErr) cls += " avoid";
        else if (isOccluded) cls += " warn";
        else if (eq.inspect_status === "confirmed") cls += " confirmed occ";
        else if (eqName) cls += " occ";
        else if (eq.visual_occupied) cls += " anon";
        const title = eqName || (isOccluded ? "遮挡" : (eq.visual_occupied ? "待查" : "空"));
        const eqRole = eq.equip_role || eq.role;
        const sub = isOpErr ? "误判干员" : (isOccluded ? "整备遮挡" : (eqName ? (eqRoleCn[eqRole] || "通用") : (eq.visual_occupied ? "已占位" : "-")));
        return `<div class="${cls}"><span class="tnum">#${eq.slot}</span><b title="${escHtml(title)}">${escHtml(title)}</b><div>${escHtml(sub)}</div></div>`;
    });
  }

  // 6) 整备区 10 格
  const benchGrid = document.getElementById("memBenchGrid");
  if (benchGrid) {
    benchGrid.innerHTML = fixedSlots(mem.bench_slots, 10, b => {
        const bName = b.name || b.tracked_name || "";
        const bOcc = Boolean(b.occupied || b.visual_occupied || bName);
        const isPresetHit = Boolean(bName && presetTargetNames.has(bName));
        let cls = "slot-card";
        if (!bOcc) return emptySlot(b.slot);
        if (bName) cls += " occ";
        else if (bOcc) cls += " anon";
        if (isPresetHit) cls += " is-preset-hit";
        const title = bName ? `${bName}${b.elite ? "★" : ""}` : (bOcc ? "有人" : "空");
        const sub = bName ? `${b.role || ""}${b.tier ? b.tier + "阶" : ""}` : (bOcc ? "未记名" : "-");
        return `<div class="${cls}"><span class="tnum">#${b.slot}</span><b title="${escHtml(title)}">${escHtml(title)}</b><div>${escHtml(sub)}</div></div>`;
    });
  }

}
