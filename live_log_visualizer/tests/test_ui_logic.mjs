import test from "node:test";
import assert from "node:assert/strict";
import {
  buildLiveSignature,
  buildRoundIndex,
  computeEventDelayMs,
  createSessionSyncController,
  escapeHtml,
  filterEvents,
  findNextHighlightIndex,
  findNextPlayableIndex,
  formatDuration,
  generateMarkdownReport,
  resolvePlaybackStartIndex,
} from "../ui/playback.js";
import { renderLatencyChart, renderValueEconomyChart } from "../ui/charts.js";

test("escapeHtml 与时长格式化正确处理边界值", () => {
  assert.equal(escapeHtml('<script>"x"&\'y\'</script>'), "&lt;script&gt;&quot;x&quot;&amp;&#39;y&#39;&lt;/script&gt;");
  assert.equal(formatDuration(42), "42s");
  assert.equal(formatDuration(125), "2m 05s");
  assert.equal(formatDuration(3665), "1h 01m");
  assert.equal(formatDuration(-5), "0s");
});

test("高光慢放与跳过等待逻辑符合预期", () => {
  const events = [
    { idx: 0, round: 1, category: "decision", kind: "decision_buy", is_highlight: false, title: "买烈夏" },
    { idx: 1, round: 1, category: "system", kind: "wait_phase", is_highlight: false, title: "等待过场" },
    { idx: 2, round: 1, category: "elite", kind: "elite_merge", is_highlight: true, title: "合精锐烈夏" },
    { idx: 3, round: 2, category: "safety", kind: "manual_pause_span", is_highlight: false, title: "暂停" },
    { idx: 4, round: 2, category: "deploy", kind: "deploy", is_highlight: false, title: "部署真理" },
  ];

  assert.equal(findNextPlayableIndex(events, 0, { skipWait: true }), 2);
  assert.equal(findNextPlayableIndex(events, 0, { skipWait: false }), 1);
  assert.equal(findNextPlayableIndex(events, 2, { skipWait: true }), 4);
  assert.equal(findNextPlayableIndex(events, 4, { skipWait: true }), -1);

  assert.equal(findNextHighlightIndex(events, 0), 2);
  assert.equal(findNextHighlightIndex(events, 2), 2); // 循环回到唯一高光

  const normalDelay = computeEventDelayMs(events[0], { speed: 1, slowHighlight: true });
  const eliteDelay = computeEventDelayMs(events[2], { speed: 1, slowHighlight: true });
  assert.ok(eliteDelay > normalDelay * 2);

  const roundIndex = buildRoundIndex(events);
  assert.deepEqual(roundIndex, [
    { round: 1, firstIdx: 0 },
    { round: 2, firstIdx: 3 },
  ]);
});

test("事件过滤与 Markdown 战报导出完整输出关键信息", () => {
  const events = [
    { idx: 0, ts: "2026-12-13 18:00:00", round: 1, category: "decision", kind: "decision_buy", is_highlight: false, title: "买烈夏", detail: "2金" },
    { idx: 1, ts: "2026-12-13 18:05:00", round: 14, category: "elite", kind: "elite_merge", is_highlight: true, title: "合精锐黑键", detail: "场上(4,3)★", state: { board: [{ col: 4, row: 3, name: "黑键", elite: true, facing: "right", equips: ["乌萨斯呼吸器"] }] } },
    { idx: 2, ts: "2026-12-13 18:06:00", round: 14, category: "verify", kind: "verify_correction", is_highlight: true, title: "闭环纠偏", detail: "修正账本" },
  ];
  assert.equal(filterEvents(events, { filter: "highlight" }).length, 2);
  assert.equal(filterEvents(events, { filter: "elite_equip" }).length, 1);
  assert.equal(filterEvents(events, { filter: "verify_safety" }).length, 1);
  assert.equal(filterEvents(events, { filter: "all", query: "黑键" }).length, 1);

  const md = generateMarkdownReport({
    session_id: "s1",
    source_name: "agent_live.log",
    title: "大乌萨斯 M11 R1–R14",
    map_id: "m11",
    map_name: "雪原（冰面）",
    strategy_name: "以己之长",
    kpis: { max_round: 14, total_steps: 118, total_elites: 5, avg_infer_ms: 8.0, avg_ocr_s: 2.06, verify_accuracy_pct: 100.0 },
    events,
  });
  assert.ok(md.includes("大乌萨斯 M11 R1–R14"));
  assert.ok(md.includes("ONNX 均值 8 ms"));
  assert.ok(md.includes("精锐升级 5 次"));
  assert.ok(md.includes("黑键"));
});

function createDeferred() {
  let resolve;
  let reject;
  const promise = new Promise((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

test("来源快速切换时乱序返回的旧会话响应不会覆写最新对局", async () => {
  const pending = new Map();
  const applied = [];
  const ctrl = createSessionSyncController({
    fetchSession: (id) => {
      const d = createDeferred();
      pending.set(id, d);
      return d.promise;
    },
    fetchLive: async () => ({}),
    onSessionLoaded: (sess) => applied.push(sess.session_id),
  });

  const pA = ctrl.loadSession("sess_A");
  const pB = ctrl.loadSession("sess_B");

  // B 先返回，A 晚到
  pending.get("sess_B").resolve({ session_id: "sess_B", events: [] });
  assert.equal(await pB, true);

  pending.get("sess_A").resolve({ session_id: "sess_A", events: [] });
  assert.equal(await pA, false);

  assert.deepEqual(applied, ["sess_B"]);
});

test("切局加载时按播放仅作用于该局，再次按键或切换来源可取消", async () => {
  const pending = new Map();
  const applied = [];
  const ctrl = createSessionSyncController({
    fetchSession(id) {
      const d = createDeferred();
      pending.set(id, d);
      return d.promise;
    },
    onSessionLoaded: (id, { playWhenLoaded }) => applied.push([id, playWhenLoaded]),
  });
  assert.equal(ctrl.togglePlayOnLoad(), null);
  const a = ctrl.loadSession("A");
  assert.equal(ctrl.togglePlayOnLoad(), true);
  pending.get("A").resolve("A");
  await a;
  assert.equal(ctrl.togglePlayOnLoad(), null);
  const b = ctrl.loadSession("B");
  assert.equal(ctrl.togglePlayOnLoad(), true);
  assert.equal(ctrl.togglePlayOnLoad(), false);
  pending.get("B").resolve("B");
  await b;
  const c = ctrl.loadSession("C");
  ctrl.togglePlayOnLoad();
  const d = ctrl.loadSession("D");
  pending.get("C").resolve("C");
  pending.get("D").resolve("D");
  await Promise.all([c, d]);
  assert.deepEqual(applied, [["A", true], ["B", false], ["D", false]]);

  const failed = ctrl.loadSession("E");
  ctrl.togglePlayOnLoad();
  pending.get("E").reject(new Error("掉线"));
  await assert.rejects(failed, /掉线/);
  assert.equal(ctrl.togglePlayOnLoad(), null);
});

test("实时跟随关闭或手动切源后，在途轮询不会将画面覆写回实时末尾", async () => {
  const refreshStarted = createDeferred();
  const refreshGate = createDeferred();
  const applied = [];
  let liveSessionFetchCount = 0;

  const ctrl = createSessionSyncController({
    fetchSession: async (id) => {
      if (id === "live::s002") liveSessionFetchCount += 1;
      return { session_id: id, events: [{ idx: 0 }] };
    },
    fetchLive: async () => ({
      latest_session_id: "live::s002",
      log_mtime_ms: 1000,
      log_size: 2048,
      latest_event_count: 12,
    }),
    refreshSessions: () => {
      refreshStarted.resolve();
      return refreshGate.promise;
    },
    onSessionLoaded: (sess) => applied.push(sess.session_id),
  });

  ctrl.setLiveTail(true);
  const pollPromise = ctrl.pollLive();

  // 确保轮询已进入在途 refreshSessions 阶段后，用户手动切换至历史对局
  await refreshStarted.promise;
  const manualOk = await ctrl.loadSession("hist::s001");
  assert.equal(manualOk, true);
  assert.equal(ctrl.isLiveTail(), false);

  // 放行在途轮询，确认不会再覆写为 live::s002
  refreshGate.resolve();
  await pollPromise;

  assert.deepEqual(applied, ["hist::s001"]);
  assert.equal(liveSessionFetchCount, 0);
});

test("实时同步失败不提前提交签名，下次轮询可重试；同大小切局可被签名识别", async () => {
  let failOnce = true;
  let liveResp = {
    latest_session_id: "live::s001",
    log_mtime_ms: 2000,
    log_size: 4096,
    latest_event_count: 10,
  };
  const applied = [];

  const ctrl = createSessionSyncController({
    fetchSession: async (id) => {
      if (failOnce) {
        failOnce = false;
        throw new Error("simulated transient error");
      }
      return { session_id: id, events: [] };
    },
    fetchLive: async () => liveResp,
    onSessionLoaded: (sess) => applied.push(sess.session_id),
  });

  ctrl.setLiveTail(true);
  await assert.rejects(() => ctrl.pollLive(), /simulated transient error/);
  assert.equal(ctrl.getLastLiveSig(), "");

  // 下一次同快照轮询应重试并成功落地
  await ctrl.pollLive();
  assert.deepEqual(applied, ["live::s001"]);
  assert.equal(ctrl.getLastLiveSig(), buildLiveSignature(liveResp));

  // 仅 latest_session_id 改变（同 mtime/size/event_count）也应触发同步
  liveResp = { ...liveResp, latest_session_id: "live::s002" };
  await ctrl.pollLive();
  assert.deepEqual(applied, ["live::s001", "live::s002"]);
});

test("开启跳过等待且末尾存在可跳过等待帧时，重新点击播放应回到首个可播放事件", () => {
  const events = [
    { idx: 0, kind: "wait_phase" },
    { idx: 1, kind: "decision_buy" },
    { idx: 2, kind: "elite_merge" },
    { idx: 3, kind: "wait_phase" },
    { idx: 4, kind: "manual_pause_span" },
  ];
  // 中途位置继续播放不重置
  assert.equal(resolvePlaybackStartIndex(events, 1, { skipWait: true }), 1);
  // 停在最后一个非等待事件（其后全是可跳过等待帧）时，再点播放回到首个可播放事件 1
  assert.equal(resolvePlaybackStartIndex(events, 2, { skipWait: true }), 1);
  // 关闭跳过等待时，停在 idx=2 后面还有 idx=3 可播
  assert.equal(resolvePlaybackStartIndex(events, 2, { skipWait: false }), 2);
  // 关闭跳过等待且停在真正末尾 idx=4 时回到 0
  assert.equal(resolvePlaybackStartIndex(events, 4, { skipWait: false }), 0);
});

test("切换至无足够序列数据的会话后，点击图表画布不再误用旧会话索引跳转", () => {
  const createMockCanvas = () => {
    const listeners = {};
    const noop = () => {};
    const ctx = {
      setTransform: noop,
      clearRect: noop,
      fillText: noop,
      beginPath: noop,
      moveTo: noop,
      lineTo: noop,
      stroke: noop,
      fillRect: noop,
      arc: noop,
      fill: noop,
      setLineDash: noop,
    };
    return {
      width: 0,
      height: 0,
      style: {},
      getBoundingClientRect: () => ({ left: 0, width: 320, height: 160 }),
      getContext: () => ctx,
      addEventListener: (type, fn) => {
        listeners[type] = fn;
      },
      triggerClick: (clientX) => listeners.click?.({ clientX }),
    };
  };

  const prevWindow = globalThis.window;
  globalThis.window = { devicePixelRatio: 1 };
  try {
    const seeks = [];
    const valCanvas = createMockCanvas();
    const latCanvas = createMockCanvas();

    const richSession = {
      decision_series: [
        { event_idx: 5, round: 1, money: 4, v: 10.0, ocr_s: 1.2, infer_ms: 8 },
        { event_idx: 25, round: 2, money: 8, v: 15.0, ocr_s: 1.5, infer_ms: 7 },
      ],
    };
    renderValueEconomyChart(valCanvas, richSession, 5, (idx) => seeks.push(["val", idx]));
    renderLatencyChart(latCanvas, richSession, 5, (idx) => seeks.push(["lat", idx]));

    valCanvas.triggerClick(260);
    latCanvas.triggerClick(260);
    assert.deepEqual(seeks, [["val", 25], ["lat", 25]]);

    // 切换至无足够序列数据的短会话
    seeks.length = 0;
    const emptySession = { decision_series: [] };
    renderValueEconomyChart(valCanvas, emptySession, 0, (idx) => seeks.push(["val", idx]));
    renderLatencyChart(latCanvas, emptySession, 0, (idx) => seeks.push(["lat", idx]));

    valCanvas.triggerClick(260);
    latCanvas.triggerClick(260);
    assert.deepEqual(seeks, []);
    assert.equal(valCanvas.style.cursor, "default");
    assert.equal(latCanvas.style.cursor, "default");
  } finally {
    globalThis.window = prevWindow;
  }
});

test("慢请求未结束时，同一局不重复加载，新一局不等待旧详情", async () => {
  const pending = createDeferred();
  const started = createDeferred();
  const fetched = [];
  const applied = [];
  let id = "first";
  const ctrl = createSessionSyncController({
    fetchLive: async () => ({ latest_session_id: id }),
    fetchSession: async (sid) => {
      fetched.push(sid);
      if (sid === "first") {
        started.resolve();
        await pending.promise;
      }
      return { session_id: sid };
    },
    onSessionLoaded: (session) => applied.push(session.session_id),
  });
  ctrl.setLiveTail(true);
  const first = ctrl.pollLive();
  await started.promise;
  await ctrl.pollLive();
  id = "second";
  await ctrl.pollLive();
  pending.resolve();
  await first;
  assert.deepEqual(fetched, ["first", "second"]);
  assert.deepEqual(applied, ["second"]);
});

test("重新开启跟随后丢弃旧状态响应，避免过期截图和对局覆盖当前画面", async () => {
  const stale = createDeferred();
  const frames = [];
  const applied = [];
  let request = 0;
  const ctrl = createSessionSyncController({
    fetchLive: () => ++request === 1 ? stale.promise : Promise.resolve({ latest_session_id: "new" }),
    fetchSession: async (session_id) => ({ session_id }),
    onLiveMeta: (status) => frames.push(status.latest_session_id),
    onSessionLoaded: (session) => applied.push(session.session_id),
  });
  ctrl.setLiveTail(true);
  const first = ctrl.pollLive();
  ctrl.setLiveTail(false);
  ctrl.setLiveTail(true);
  await ctrl.pollLive();
  stale.resolve({ latest_session_id: "old" });
  await first;
  assert.deepEqual(frames, ["new"]);
  assert.deepEqual(applied, ["new"]);
});
