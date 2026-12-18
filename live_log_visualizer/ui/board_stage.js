/**
 * PRTS 实机战术沙盘渲染器（7×4 官方地形/路径/蓝红门 + 干员双态头像/朝向/精锐/装备/回核 + 6槽商店 + 10槽整备 + 盟约条 + 1920×1080 PNG 合成导出）。
 */

import { CATEGORY_META, escapeHtml, formatTimeShort } from "./playback.js";

const FACING_ROTATION = {
  right: 0,
  down: 90,
  left: 180,
  up: -90,
};

const TIER_COLORS = {
  1: "#7B8CA4",
  2: "#4ADE80",
  3: "#38BDF8",
  4: "#B18CFF",
  5: "#F2AD3B",
  6: "#FB7185",
};

const imageCache = new Map();

export function avatarUrl(name, elite = false) {
  return `/api/avatar?name=${encodeURIComponent(name)}&elite=${elite ? "1" : "0"}`;
}

function loadImageCached(url) {
  if (imageCache.has(url)) return imageCache.get(url);
  const p = new Promise((resolve) => {
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => resolve(img);
    img.onerror = () => resolve(null);
    img.src = url;
  });
  imageCache.set(url, p);
  return p;
}

function fallbackInitial(name) {
  const s = String(name || "?").trim();
  return s ? s.slice(0, 2) : "?";
}

function renderAvatarImg(name, elite, metaOps) {
  const op = metaOps?.[name];
  if (op && op.has_avatar === false) {
    return `<div class="avatar-fallback" aria-hidden="true">${escapeHtml(fallbackInitial(name))}</div>`;
  }
  const src = avatarUrl(name, elite);
  return `<img class="unit-avatar" src="${src}" alt="${escapeHtml(name)}" loading="lazy" decoding="async" onerror="this.style.display='none';this.nextElementSibling.style.display='grid'" /><div class="avatar-fallback" style="display:none" aria-hidden="true">${escapeHtml(fallbackInitial(name))}</div>`;
}

/**
 * 渲染蓝门/红门与官方 SVG 行进路线。
 */
function renderGatesAndRoutes(leftEl, rightEl, svgEl, mapObj) {
  const leftGates = mapObj?.left_gates || [false, false, false, false];
  const rightGates = mapObj?.right_gates || [false, false, false, false];

  leftEl.innerHTML = leftGates
    .map(
      (isDef, r) =>
        `<div class="gate-cell ${isDef ? "is-blue" : ""}" title="${isDef ? `蓝门防线 (-1,${r})` : `左边界 第${r}行`}">${
          isDef ? '<span class="gate-badge">蓝门</span>' : `<span class="gate-idx">R${r}</span>`
        }</div>`
    )
    .join("");

  rightEl.innerHTML = rightGates
    .map(
      (isSpawn, r) =>
        `<div class="gate-cell ${isSpawn ? "is-red" : ""}" title="${isSpawn ? `红门出怪口 (7,${r})` : `右边界 第${r}行`}">${
          isSpawn ? '<span class="gate-badge">红门</span>' : `<span class="gate-idx">R${r}</span>`
        }</div>`
    )
    .join("");

  const routes = Array.isArray(mapObj?.routes) ? mapObj.routes : [];
  if (!routes.length) {
    svgEl.innerHTML = "";
    return;
  }

  const mapX = (c) => {
    if (c <= -1) return 14;
    if (c >= 7) return 686;
    return 40 + (c + 0.5) * (620 / 7);
  };
  const mapY = (r) => (Math.max(0, Math.min(3, r)) + 0.5) * 100;

  const paths = [];
  const chevrons = new Set();
  routes.forEach((rt, rIdx) => {
    const pts = (Array.isArray(rt.cells) ? rt.cells : [])
      .filter((p) => Array.isArray(p) && p.length >= 2)
      .map((p) => [mapX(Number(p[0])), mapY(Number(p[1]))]);
    if (pts.length < 2) return;
    const d = "M " + pts.map(([x, y]) => `${x.toFixed(1)},${y.toFixed(1)}`).join(" L ");
    paths.push(`<path class="route-glow" d="${d}" />`);
    paths.push(`<path class="route-line ${rIdx % 2 === 1 ? "is-alt" : ""}" d="${d}" />`);
    for (let i = 1; i < pts.length; i += 1) {
      const [x1, y1] = pts[i - 1];
      const [x2, y2] = pts[i];
      if (Math.hypot(x2 - x1, y2 - y1) < 12) continue;
      const mx = ((x1 + x2) / 2).toFixed(1);
      const my = ((y1 + y2) / 2).toFixed(1);
      const deg = ((Math.atan2(y2 - y1, x2 - x1) * 180) / Math.PI).toFixed(1);
      chevrons.add(`<path class="route-arrow" d="M-5 -4.5 L4 0 L-5 4.5 Z" transform="translate(${mx} ${my}) rotate(${deg})" />`);
    }
  });
  svgEl.innerHTML = paths.join("") + [...chevrons].join("");
}

/**
 * 渲染主 7×4 战术沙盘、商店 6 槽、整备 10 槽与盟约激活条。
 */
export function renderTacticalStage({
  dom,
  event,
  meta,
  selectedCellKey = null,
  onSelectUnit = null,
}) {
  const state = event?.state || {};
  const mapId = state.map_id || "";
  const mapObj = (mapId && meta?.maps?.[mapId]) || null;
  const metaOps = meta?.operators || {};

  renderGatesAndRoutes(dom.leftGates, dom.rightGates, dom.routeSvg, mapObj);

  // 构建当前格位干员映射与当步聚焦高亮映射
  const unitByXy = new Map();
  for (const u of state.board || []) {
    unitByXy.set(`${u.col},${u.row}`, u);
  }
  const focusByXy = new Map();
  for (const fc of event?.focus_cells || []) {
    focusByXy.set(`${fc.col},${fc.row}`, fc.style || "deploy");
  }

  const gridCells =
    mapObj?.grid_cells ||
    Array.from({ length: 28 }, (_, i) => ({
      col: i % 7,
      row: Math.floor(i / 7),
      terrain_kind: "route",
      deployable: true,
      special: "",
      special_label: "",
    }));

  const html = [];
  for (const cell of gridCells) {
    const key = `${cell.col},${cell.row}`;
    const unit = unitByXy.get(key);
    const focusStyle = focusByXy.get(key) || "";
    const isSel = selectedCellKey === key;
    const classes = [
      "board-tile",
      `terrain-${cell.terrain_kind}`,
      unit ? "is-occupied" : "is-empty",
      unit?.elite ? "is-elite" : "",
      focusStyle ? `focus-${focusStyle}` : "",
      isSel ? "is-selected" : "",
    ]
      .filter(Boolean)
      .join(" ");

    const specialTag = cell.special_label
      ? `<span class="tile-special">${escapeHtml(cell.special_label)}</span>`
      : "";
    const coordTag = `<span class="tile-coord tnum">${cell.col},${cell.row}</span>`;

    if (!unit) {
      const terrainHint =
        cell.terrain_kind === "obstacle"
          ? "障碍"
          : cell.terrain_kind === "high"
          ? "高台"
          : cell.terrain_kind === "sealed"
          ? "封锁"
          : "";
      html.push(
        `<button type="button" class="${classes}" data-xy="${key}" aria-label="格位 ${cell.col},${cell.row} ${terrainHint}">` +
          `${coordTag}${specialTag}` +
          (terrainHint ? `<span class="tile-terrain-tag">${terrainHint}</span>` : "") +
          `</button>`
      );
      continue;
    }

    const tierColor = TIER_COLORS[unit.tier] || TIER_COLORS[2];
    const facing = unit.facing || "right";
    const facingDeg = FACING_ROTATION[facing] ?? 0;
    const eqList = Array.isArray(unit.equips) ? unit.equips : [];
    const eqHtml = eqList.length
      ? `<div class="unit-equips" title="${escapeHtml(eqList.join("、"))}">${eqList
          .slice(0, 2)
          .map((eq) => `<span class="equip-dot">${escapeHtml(eq.slice(0, 4))}</span>`)
          .join("")}${eqList.length > 2 ? `<span class="equip-dot">+${eqList.length - 2}</span>` : ""}</div>`
      : "";

    let verifyBadge = "";
    if (unit.verify_status === "confirmed") {
      verifyBadge = `<span class="verify-pill is-ok" title="回合末闭环回核一致">✓</span>`;
    } else if (unit.verify_status === "corrected" || unit.verify_status === "restored") {
      verifyBadge = `<span class="verify-pill is-fix" title="闭环回核已纠偏">!</span>`;
    }

    const eliteStar = unit.elite ? `<span class="elite-crown" title="精锐干员">★</span>` : "";

    html.push(
      `<button type="button" class="${classes}" data-xy="${key}" style="--tier-accent:${tierColor}" aria-label="${escapeHtml(
        `${unit.name} 位于 ${cell.col},${cell.row}`
      )}">` +
        `<div class="unit-frame">` +
        renderAvatarImg(unit.name, Boolean(unit.elite), metaOps) +
        `<div class="unit-scrim"></div>` +
        `${coordTag}${eliteStar}${verifyBadge}` +
        `<span class="facing-wedge dir-${escapeHtml(facing)}" style="--rot:${facingDeg}deg" title="朝向 ${escapeHtml(facing)}" aria-hidden="true"></span>` +
        `${eqHtml}` +
        `<div class="unit-name-bar"><span class="unit-name">${escapeHtml(unit.name)}</span></div>` +
        `</div></button>`
    );
  }
  dom.boardGrid.innerHTML = html.join("");

  if (onSelectUnit) {
    dom.boardGrid.querySelectorAll(".board-tile").forEach((el) => {
      el.addEventListener("click", () => {
        const xy = el.dataset.xy;
        onSelectUnit(xy, unitByXy.get(xy) || null);
      });
    });
  }

  // 渲染 6 槽商店条
  const shop = Array.isArray(state.shop) && state.shop.length ? state.shop : Array.from({ length: 6 }, (_, i) => ({ slot: i, name: "", bought: true, kind: "empty" }));
  const focusShop = event?.focus_shop_slot;
  dom.shopStrip.classList.toggle("is-promo", Boolean(state.promo_active));
  dom.shopStrip.innerHTML = shop
    .map((card) => {
      const isFocus = focusShop === card.slot || card.highlighted;
      const isBought = (card.bought || !card.name) && !isFocus;
      const tierColor = TIER_COLORS[card.tier] || "#475569";
      const cls = [
        "shop-card",
        isBought ? "is-empty" : "",
        isFocus ? "is-focus" : "",
        card.kind === "equipment" ? "is-equip" : "",
      ]
        .filter(Boolean)
        .join(" ");

      if (!card.name) {
        return `<div class="${cls}"><span class="slot-idx tnum">#${card.slot}</span><span class="shop-empty-lbl">已空</span></div>`;
      }
      const priceLabel = card.price != null ? `${card.price}金` : "?金";
      const covChip =
        Array.isArray(card.core_covenants) && card.core_covenants.length
          ? `<span class="shop-cov">${escapeHtml(card.core_covenants[0])}</span>`
          : card.kind === "equipment"
          ? `<span class="shop-cov is-eq">装备</span>`
          : "";
      const visual =
        card.kind === "equipment"
          ? `<div class="equip-emblem" aria-hidden="true">装</div>`
          : `<div class="shop-thumb">${renderAvatarImg(card.name, false, metaOps)}</div>`;
      const actionBadge = isFocus ? `<span class="shop-action-tag">${card.bought ? "已买" : "选中"}</span>` : "";
      return (
        `<div class="${cls}" style="--tier-accent:${tierColor}" title="${escapeHtml(card.name)} (${priceLabel})">` +
        `<span class="slot-idx tnum">#${card.slot}</span>` +
        `<span class="shop-price tnum">${priceLabel}</span>` +
        `${actionBadge}` +
        `${visual}` +
        `<div class="shop-card-meta"><span class="shop-card-name">${escapeHtml(card.name)}</span>${covChip}</div>` +
        `</div>`
      );
    })
    .join("");

  // 渲染 10 槽整备区
  const benchBySlot = new Map();
  for (const b of state.bench || []) {
    benchBySlot.set(Number(b.slot), b);
  }
  const focusBench = event?.focus_bench_slot;
  const benchHtml = [];
  for (let s = 0; s < 10; s += 1) {
    const bu = benchBySlot.get(s);
    const isFocus = focusBench === s;
    const cls = ["bench-slot", bu ? "is-occupied" : "is-empty", bu?.elite ? "is-elite" : "", isFocus ? "is-focus" : ""]
      .filter(Boolean)
      .join(" ");
    if (!bu) {
      benchHtml.push(`<div class="${cls}"><span class="bench-idx tnum">#${s}</span></div>`);
    } else {
      const tc = TIER_COLORS[bu.tier] || "#475569";
      benchHtml.push(
        `<div class="${cls}" style="--tier-accent:${tc}" title="整备 #${s}：${escapeHtml(bu.name)}">` +
          `<span class="bench-idx tnum">#${s}</span>` +
          `${bu.elite ? '<span class="bench-star">★</span>' : ""}` +
          `<div class="bench-thumb">${renderAvatarImg(bu.name, Boolean(bu.elite), metaOps)}</div>` +
          `<span class="bench-name">${escapeHtml(bu.name)}</span>` +
          `</div>`
      );
    }
  }
  dom.benchStrip.innerHTML = benchHtml.join("");

  // 渲染实时激活盟约条
  const covs = (state.covenants || []).filter((c) => c.count > 0 || c.layers > 0).slice(0, 8);
  if (!covs.length) {
    dom.covenantStrip.innerHTML = `<span class="cov-placeholder">尚未形成激活盟约</span>`;
  } else {
    dom.covenantStrip.innerHTML = covs
      .map((c) => {
        const activeCls = c.stage >= 2 ? "stage-2" : c.stage >= 1 ? "stage-1" : "stage-0";
        const layerStr = c.layers > 0 ? `<span class="cov-layers tnum">${c.layers}层</span>` : "";
        return (
          `<span class="cov-pill ${c.is_core ? "is-core" : ""} ${activeCls}" style="--cov-color:${escapeHtml(c.color || "#7DA2C8")}">` +
          `<span class="cov-dot"></span>` +
          `<span class="cov-name">${escapeHtml(c.name)}</span>` +
          `<span class="cov-count tnum">${c.count}/${c.threshold}</span>` +
          `${layerStr}` +
          `</span>`
        );
      })
      .join("");
  }

  // 渲染高光聚焦字幕条
  const catMeta = CATEGORY_META[event?.category] || CATEGORY_META.system;
  dom.spotlight.className = `spotlight-bar sev-${event?.severity || "info"}${event?.is_highlight ? " is-highlight" : ""}`;
  dom.spotlight.style.setProperty("--cat-color", catMeta.color);
  dom.spotlightCat.textContent = catMeta.label;
  dom.spotlightTitle.textContent = event?.title || "请选择一场实机日志开始演示";
  dom.spotlightDetail.textContent = event?.detail || "";
  dom.spotlightTime.textContent = formatTimeShort(event?.ts);
}

/**
 * 将当前演播画幅合成导出为 1920×1080 高清 PNG（零第三方库，纯原生 Canvas 合成）。
 */
export async function exportStageSnapshotPng(session, event, meta) {
  const W = 1920;
  const H = 1080;
  const canvas = document.createElement("canvas");
  canvas.width = W;
  canvas.height = H;
  const ctx = canvas.getContext("2d");

  // 背景与网格纹理
  ctx.fillStyle = "#0B0E13";
  ctx.fillRect(0, 0, W, H);
  ctx.strokeStyle = "rgba(255,255,255,0.025)";
  ctx.lineWidth = 1;
  for (let x = 0; x < W; x += 48) {
    ctx.beginPath();
    ctx.moveTo(x, 0);
    ctx.lineTo(x, H);
    ctx.stroke();
  }
  for (let y = 0; y < H; y += 48) {
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(W, y);
    ctx.stroke();
  }

  const state = event?.state || {};
  const mapObj = (state.map_id && meta?.maps?.[state.map_id]) || null;
  const kpis = session?.kpis || {};

  // 顶部标题条
  ctx.fillStyle = "#121720";
  ctx.fillRect(48, 36, W - 96, 84);
  ctx.strokeStyle = "#263244";
  ctx.strokeRect(48, 36, W - 96, 84);
  ctx.fillStyle = "#28C7E0";
  ctx.fillRect(48, 36, 6, 84);

  ctx.fillStyle = "#EDF2F8";
  ctx.font = '700 28px "Microsoft YaHei UI", sans-serif';
  ctx.fillText(`PRTS 实机日志演播快照  |  ${session?.title || "实机对局"}`, 78, 82);

  ctx.fillStyle = "#9FB0C8";
  ctx.font = '500 18px "Microsoft YaHei UI", sans-serif';
  const sub = `策略：${state.strategy_name || state.strategy_id || "默认"}    回合：R${state.round || 1}    资金：${
    state.money ?? "?"
  } 金    商店：${state.level ?? "?"} 本    推理均值：${kpis.avg_infer_ms != null ? `${kpis.avg_infer_ms}ms` : "-"} / OCR ${
    kpis.avg_ocr_s != null ? `${kpis.avg_ocr_s}s` : "-"
  }`;
  ctx.fillText(sub, 78, 108);

  // 中央 7×4 棋盘区
  const bx = 68;
  const by = 148;
  const tileW = 164;
  const tileH = 138;
  const gap = 12;
  const unitByXy = new Map((state.board || []).map((u) => [`${u.col},${u.row}`, u]));
  const gridCells = mapObj?.grid_cells || Array.from({ length: 28 }, (_, i) => ({ col: i % 7, row: Math.floor(i / 7), terrain_kind: "route" }));

  // 预加载场上干员头像
  const avatarImgs = new Map();
  await Promise.all(
    (state.board || []).map(async (u) => {
      const url = avatarUrl(u.name, Boolean(u.elite));
      const img = await loadImageCached(url);
      if (img) avatarImgs.set(`${u.col},${u.row}`, img);
    })
  );

  for (const cell of gridCells) {
    const x = bx + cell.col * (tileW + gap);
    const y = by + cell.row * (tileH + gap);
    ctx.fillStyle =
      cell.terrain_kind === "obstacle"
        ? "#0E1219"
        : cell.terrain_kind === "high"
        ? "#1C2636"
        : cell.terrain_kind === "sealed"
        ? "#141923"
        : "#16202E";
    ctx.fillRect(x, y, tileW, tileH);
    ctx.strokeStyle = cell.terrain_kind === "high" ? "#3B4E6B" : "#263244";
    ctx.lineWidth = 1.5;
    ctx.strokeRect(x, y, tileW, tileH);

    const key = `${cell.col},${cell.row}`;
    const u = unitByXy.get(key);
    if (u) {
      const img = avatarImgs.get(key);
      if (img) {
        ctx.save();
        ctx.beginPath();
        ctx.rect(x + 2, y + 2, tileW - 4, tileH - 4);
        ctx.clip();
        const scale = Math.max((tileW - 4) / img.width, (tileH - 4) / img.height);
        const dw = img.width * scale;
        const dh = img.height * scale;
        ctx.drawImage(img, x + (tileW - dw) / 2, y + (tileH - dh) / 2, dw, dh);
        ctx.restore();
      }
      ctx.fillStyle = "rgba(9, 13, 20, 0.78)";
      ctx.fillRect(x + 2, y + tileH - 34, tileW - 4, 32);
      ctx.fillStyle = u.elite ? "#F2AD3B" : "#EDF2F8";
      ctx.font = '700 17px "Microsoft YaHei UI", sans-serif';
      ctx.fillText(`${u.elite ? "★ " : ""}${u.name}`, x + 10, y + tileH - 12);
      ctx.strokeStyle = u.elite ? "#F2AD3B" : TIER_COLORS[u.tier] || "#28C7E0";
      ctx.lineWidth = 3;
      ctx.strokeRect(x + 1.5, y + 1.5, tileW - 3, tileH - 3);
    } else {
      ctx.fillStyle = "#4D5E78";
      ctx.font = '500 13px "Cascadia Mono", Consolas, monospace';
      ctx.fillText(`${cell.col},${cell.row}`, x + 8, y + 20);
    }
  }

  // 右侧当前事件与盟约汇总卡片
  const rx = bx + 7 * (tileW + gap) + 32;
  const rw = W - rx - 48;
  ctx.fillStyle = "#121720";
  ctx.fillRect(rx, by, rw, 588);
  ctx.strokeStyle = "#263244";
  ctx.lineWidth = 1.5;
  ctx.strokeRect(rx, by, rw, 588);

  ctx.fillStyle = "#28C7E0";
  ctx.font = '700 20px "Microsoft YaHei UI", sans-serif';
  ctx.fillText("当前焦点事件", rx + 24, by + 44);
  ctx.fillStyle = "#EDF2F8";
  ctx.font = '700 22px "Microsoft YaHei UI", sans-serif';
  ctx.fillText((event?.title || "").slice(0, 26), rx + 24, by + 84);
  ctx.fillStyle = "#A9B8CE";
  ctx.font = '400 16px "Microsoft YaHei UI", sans-serif';
  ctx.fillText((event?.detail || "").slice(0, 36), rx + 24, by + 116);

  ctx.fillStyle = "#F2AD3B";
  ctx.font = '700 19px "Microsoft YaHei UI", sans-serif';
  ctx.fillText("实机关键遥测", rx + 24, by + 180);
  const statRows = [
    ["累计决策步数", `${kpis.total_steps ?? 0} 步`],
    ["精锐升级 / 穿装", `${kpis.total_elites ?? 0} 次 / ${kpis.total_equips ?? 0} 件`],
    ["摆阵回核一致率", kpis.verify_accuracy_pct != null ? `${kpis.verify_accuracy_pct}%` : "无数据"],
    ["ONNX 推理耗时", kpis.avg_infer_ms != null ? `${kpis.avg_infer_ms} ms` : "无数据"],
    ["OCR 读屏耗时", kpis.avg_ocr_s != null ? `${kpis.avg_ocr_s} s` : "无数据"],
    ["托管自愈 / 暂停", `${kpis.total_recoveries ?? 0} / ${kpis.total_safety_pauses ?? 0}`],
  ];
  statRows.forEach(([label, val], i) => {
    const sy = by + 220 + i * 44;
    ctx.fillStyle = "#8C9DB5";
    ctx.font = '500 16px "Microsoft YaHei UI", sans-serif';
    ctx.fillText(label, rx + 24, sy);
    ctx.fillStyle = "#EDF2F8";
    ctx.font = '700 18px "Cascadia Mono", Consolas, monospace';
    ctx.fillText(val, rx + rw - 170, sy);
  });

  // 底部高光聚焦横条
  ctx.fillStyle = "#121720";
  ctx.fillRect(48, 768, W - 96, 260);
  ctx.strokeStyle = "#263244";
  ctx.strokeRect(48, 768, W - 96, 260);
  ctx.fillStyle = "#EDF2F8";
  ctx.font = '700 20px "Microsoft YaHei UI", sans-serif';
  ctx.fillText("当步商店货架与激活盟约", 76, 812);

  (state.shop || []).forEach((card, i) => {
    const sx = 76 + i * 292;
    const sy = 834;
    ctx.fillStyle = card.highlighted ? "rgba(40,199,224,0.16)" : "#18202D";
    ctx.fillRect(sx, sy, 276, 100);
    ctx.strokeStyle = card.highlighted ? "#28C7E0" : "#2B384C";
    ctx.strokeRect(sx, sy, 276, 100);
    ctx.fillStyle = "#8C9DB5";
    ctx.font = '600 14px "Cascadia Mono", monospace';
    ctx.fillText(`#${card.slot}`, sx + 12, sy + 26);
    ctx.fillStyle = card.name ? "#EDF2F8" : "#56667E";
    ctx.font = '700 20px "Microsoft YaHei UI", sans-serif';
    ctx.fillText(card.name || "已购空", sx + 12, sy + 64);
    if (card.price != null) {
      ctx.fillStyle = "#F2AD3B";
      ctx.font = '700 16px "Cascadia Mono", monospace';
      ctx.fillText(`${card.price} 金`, sx + 206, sy + 28);
    }
  });

  const covs = (state.covenants || []).filter((c) => c.count > 0).slice(0, 8);
  covs.forEach((c, i) => {
    const cx = 76 + i * 218;
    const cy = 960;
    ctx.fillStyle = "#18202D";
    ctx.fillRect(cx, cy, 204, 42);
    ctx.fillStyle = c.color || "#28C7E0";
    ctx.fillRect(cx, cy, 5, 42);
    ctx.fillStyle = "#EDF2F8";
    ctx.font = '600 16px "Microsoft YaHei UI", sans-serif';
    ctx.fillText(`${c.name} ${c.count}/${c.threshold}`, cx + 16, cy + 27);
  });

  return canvas.toDataURL("image/png");
}
