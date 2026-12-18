"""测试实机日志多会话切分、状态机棋盘重建、事件折叠与真实日志全量回归。"""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from live_log_visualizer.catalog import LiveCatalog
from live_log_visualizer.parser import parse_live_log_text


SYNTHETIC_LOG = """\
[2026-12-13 17:57:23][info] 🚀 启动实机任务：mode=auto | device=auto | AI=大乌萨斯·V8单人20难(models/ursus_v7_grid.onnx) | 避开阵营=无
[2026-12-13 17:57:24][info] 🐱 StrongholdMAA V7 (2.8.01) 实机助手 | 决策大脑: ONNX(ursus_v7_grid.onnx, obs=2119, act=56, V7逐格选位) (配置=models/ursus_v7_grid.onnx)
[2026-12-13 17:57:24][info]   [ADB   #0] 名称=MuMu安卓设备-MuMuPlayer v5+ | 地址=127.0.0.1:16384
[2026-12-13 17:57:25][info]  \x1b[31m[2026-12-13 17:57:25.100][ERR][UnitBase.cpp] harmless stderr\x1b[0m
[2026-12-13 17:57:35][info] [StrongholdMAA 自动选策·头像识图] 扫描 28 策略(翻页 1 次) -> AI(ONNX(ursus_v7_grid.onnx)) 选择「以己之长」(band_weakness, 相似度=0.91, V=11.13) @(717, 380)
[2026-12-13 17:58:07][info] [StrongholdMAA] 休整回合启动 | 引擎=ONNX(ursus_v7_grid.onnx) | 策略=band_weakness | 地图=自动识别 | 避开阵营=[] | dry_run=False | hotkeys=False | auto_ready=True
[2026-12-13 17:58:08][info]   [自动识图] 已锁定本局官方地图：m11 (雪原（冰面） | 误差=7.43, 分差=13.9, 票数=1)
[2026-12-13 17:58:08][info]   [决策耗时] R1 第1步 共1.48s 首帧稳定=0.09s OCR=1.31s/12次 策略推理=7ms
[2026-12-13 17:58:08][info]   [Step 01] R1 钱=4 本=1(升费=5) 商店=[#2:雪祀之衣(1金), #3:真理(2金), #4:烈夏(2金), #5:折桠(2金)] 满手牌=False -> 买商店卡位#4 (V=20.56)
[2026-12-13 17:58:09][info]   [确认付款] 卡位#4「烈夏」 按钮=(852,670)
[2026-12-13 17:58:10][info]   [购买复核 1] 卡位#4「烈夏」 原余额=4 价格=2 扣款=已扣 选中=False 卡面变化=True 原卡消失=True 新增槽=[9]
[2026-12-13 17:58:10][info]   [已发送] 买商店卡位#4
[2026-12-13 17:58:12][info]   [决策耗时] R1 第2步 共1.32s 首帧稳定=0.08s OCR=1.16s/12次 策略推理=6ms
[2026-12-13 17:58:12][info]   [Step 02] R1 钱=2 本=1(升费=5) 商店=[#2:雪祀之衣(1金), #3:真理(2金), #5:折桠(2金)] 满手牌=False -> 买商店卡位#3 (V=21.10)
[2026-12-13 17:58:13][info]   [购买复核 1] 卡位#3「真理」 原余额=2 价格=2 扣款=已扣 选中=False 卡面变化=True 原卡消失=True 新增槽=[8]
[2026-12-13 17:58:15][info]   [Step 03] R1 钱=0 本=1(升费=5) 商店=[#2:雪祀之衣(1金), #5:折桠(2金)] 满手牌=False -> 结束休整[均衡高台/V7逐格摆位] (V=21.69)
[2026-12-13 17:58:15][info]   [部署阶段] 阵型=blue_turtle | 剩余可放=8 | 现扫有干员格=[9, 8] | 召唤物格=[] | 拟部署槽位=[9, 8]
[2026-12-13 17:58:15][info]     -> 拖拽整备格#9 (烈夏) -> 棋盘(3,3) 朝向=up
[2026-12-13 17:58:18][info]     [落格确认] 烈夏 计划=(3, 3) 实际=(3, 3) 新增=[(3, 3)]
[2026-12-13 17:58:19][info]     -> 拖拽整备格#8 (真理) -> 棋盘(4,1) 朝向=down
[2026-12-13 17:58:20][info]   [摆阵回核·一致] 场上(3,3) 确认「烈夏」(deploy)
[2026-12-13 17:58:21][info]   [摆阵回核·纠正] 场上(4,1) 预期「真理」≠ 实机「折桠」(deploy)，已修正账本与影子阵容
[2026-12-13 17:58:21][warn]   [摆阵回核完成] R1 共核对 2 格 | 一致=1 纠正=1 空位清理=0 占格恢复=0 待复核=0
[2026-12-13 17:58:22][info]   [自动穿装] 乌萨斯呼吸器(格#4) [输出装] -> 烈夏@(3,3)
[2026-12-13 17:58:23][ok]     -> ✅ 穿装成功！乌萨斯呼吸器 已穿给 烈夏，剩余未穿装备=[]
[2026-12-13 17:58:25][info] [等待休整期] 画面=1280x720 | 顶部横幅=回合1中0/5一日125 | 右上按钮=41T | 已就绪=False
[2026-12-13 17:58:33][info] [等待休整期] 画面=1280x720 | 顶部横幅=回合1中3/5一日125 | 右上按钮=34思 | 已就绪=False
[2026-12-13 17:58:41][info] [等待休整期] 画面=1280x720 | 顶部横幅=回合1中5/5一日125 | 右上按钮=CA | 已就绪=False
[2026-12-13 17:58:50][info] [StrongholdMAA] 休整回合启动 | 引擎=ONNX(ursus_v7_grid.onnx) | 策略=band_weakness | 地图=m11 | 避开阵营=[] | dry_run=False | hotkeys=False | auto_ready=True
[2026-12-13 17:58:51][info]   [首领回合] R14 切换全员前压阵型 boss_push
[2026-12-13 17:58:52][info]   [Step 01] R14 钱=8 本=4(升费=6) [晋升免费三选一] 商店=[#3:塞雷娅(0金), #4:烈夏(0金), #5:溯光星源(0金)] 满手牌=False -> 买商店卡位#4 (V=15.00)
[2026-12-13 17:58:53][info]   [账本合精锐] 「烈夏」触发 3 合 1 精锐升级，保留 场上(3,3)★ 并清理 1 个被消耗副本
[2026-12-13 17:58:54][info]   [满员换人] 直接售出场上弱势 折桠@(4,1)[分=18.2]，换上整备#7 赫拉格[分=78.2]
[2026-12-13 17:58:55][info]     -> [换人落位] 整备#7 (赫拉格) -> 棋盘(4,1) 朝向=left
[2026-12-13 17:58:57][warn]   [托管恢复] 卡位#3「塞雷娅」 扣款、卡面或入队记录无法相互印证，取消记账
[2026-12-13 17:58:58][warn]   [已中断] [安全暂停] 整备格#8 连续两次部署弹回，停止换格
[2026-12-13 17:59:00][info] [人工接管暂停中] AI 已让出触控
[2026-12-13 17:59:03][info] [人工接管暂停中] AI 已让出触控
[2026-12-13 17:59:06][info] [人工接管暂停中] AI 已让出触控
[2026-12-13 17:59:10][ok] [对局结算] 第 1 局结束：模拟完成 | 最后休整回合 R14 | 策略=band_weakness | 本次累计 通关 1 / 中断 0
"""


def test_synthetic_log_full_state_reconstruction_and_folding():
    cat = LiveCatalog.load(ROOT)
    parsed = parse_live_log_text(SYNTHETIC_LOG, cat, source_id="synth", source_name="合成日志")
    assert len(parsed["sessions"]) == 1
    sess = parsed["sessions"][0]
    kpis = sess["kpis"]
    assert sess["map_id"] == "m11"
    assert sess["strategy_id"] == "band_weakness"
    assert kpis["max_round"] == 14
    assert kpis["total_steps"] == 4
    assert kpis["total_elites"] == 1
    assert kpis["total_swaps"] == 1
    assert kpis["total_equips"] == 1
    assert kpis["verify_consistent"] == 1
    assert kpis["verify_corrected"] == 1
    assert kpis["total_recoveries"] == 1
    assert kpis["total_safety_pauses"] >= 1
    assert kpis["avg_infer_ms"] == 6.5
    assert kpis["outcome"] == "模拟完成"

    # 3 条连续等待休整期折叠为 1 条战斗事件；3 条连续人工接管折叠为 1 条暂停事件
    combat_events = [e for e in sess["events"] if e["kind"] == "combat_wave"]
    assert len(combat_events) == 1
    assert combat_events[0]["metrics"]["kills_text"] == "5/5"
    assert combat_events[0]["metrics"]["poll_count"] == 3

    pause_events = [e for e in sess["events"] if e["kind"] == "manual_pause_span"]
    assert len(pause_events) == 1
    assert pause_events[0]["metrics"]["poll_count"] == 3

    # 检查最终棋盘：烈夏@(3,3) 精锐+带装备，赫拉格@(4,1) 满员换人落位
    final_state = sess["events"][-1]["state"]
    board_map = {(u["col"], u["row"]): u for u in final_state["board"]}
    assert (3, 3) in board_map
    assert board_map[(3, 3)]["name"] == "烈夏"
    assert board_map[(3, 3)]["elite"] is True
    assert "乌萨斯呼吸器" in board_map[(3, 3)]["equips"]
    assert (4, 1) in board_map
    assert board_map[(4, 1)]["name"] == "赫拉格"
    assert board_map[(4, 1)]["facing"] == "left"


def test_real_agent_live_log_regression():
    log_path = ROOT / "stronghold_maa" / "debug" / "agent_live.log"
    assert log_path.is_file()
    cat = LiveCatalog.load(ROOT)
    text = log_path.read_text(encoding="utf-8", errors="replace")
    parsed = parse_live_log_text(text, cat, source_id="live_default", source_name="agent_live.log")

    sessions = parsed["sessions"]
    assert len(sessions) >= 15
    featured = [s for s in sessions if s["is_featured"]]
    assert len(featured) >= 4

    # 应包含 R1-R14 m11 大乌萨斯完整实机对局与 R1-R12 m03 对局
    m11_r14 = [s for s in sessions if s["map_id"] == "m11" and s["kpis"]["max_round"] == 14]
    assert len(m11_r14) >= 1
    s14 = m11_r14[0]
    assert s14["kpis"]["total_steps"] >= 100
    assert s14["kpis"]["total_deploys"] >= 10
    assert s14["kpis"]["total_elites"] >= 4
    # 任务退出后的闲置控制台重启行不应污染单场时长（应约 24 分钟而非 4 小时）
    assert 600 < s14["kpis"]["duration_s"] < 3000
    assert s14["kpis"]["avg_infer_ms"] is not None and s14["kpis"]["avg_infer_ms"] < 50
    assert len(s14["decision_series"]) >= 100
    assert len(s14["round_summary"]) >= 14

    m03_r12 = [s for s in sessions if s["map_id"] == "m03" and s["kpis"]["max_round"] == 12]
    assert len(m03_r12) >= 1
    assert m03_r12[0]["kpis"]["total_steps"] >= 100


def test_handles_empty_and_malformed_logs_gracefully():
    cat = LiveCatalog.load(ROOT)
    empty = parse_live_log_text("", cat)
    assert empty["sessions"] == []

    weird = parse_live_log_text("hello random line\n[2026-12-14 00:00:00][info] [Step 01] RNone 钱=5 本=1(升费=None) 商店=[] 满手牌=False -> 刷新商店 (V=3.14)", cat)
    assert len(weird["sessions"]) == 1
    assert weird["sessions"][0]["kpis"]["total_steps"] == 1


def test_consecutive_matches_split_on_settlement_without_state_leak():
    """同一次实机启动连续运行两局时，必须在 [对局结算] 后切分为独立会话，且不混入旧棋盘/整备/穿装去重状态。"""
    cat = LiveCatalog.load(ROOT)
    multi_match_log = """\
[2026-12-14 10:00:00][info] 🚀 启动实机任务：mode=auto | device=adb | AI=大乌萨斯·V8单人20难(models/ursus_v7_grid.onnx) | 避开阵营=无
[2026-12-14 10:00:01][info] 🐱 StrongholdMAA V7 (2.8.01) 实机助手 | 决策大脑: ONNX(ursus_v7_grid.onnx, obs=2119)
[2026-12-14 10:00:01][info]   [ADB   #0] 名称=MuMu安卓设备 | 地址=127.0.0.1:16384
[2026-12-14 10:00:05][info] [StrongholdMAA 自动选策·头像识图] 扫描 28 策略 -> AI(ONNX) 选择「以己之长」(band_weakness, 相似度=0.92, V=10.50)
[2026-12-14 10:00:10][info]   [自动识图] 已锁定本局官方地图：m11 (雪原（冰面） | 误差=6.10, 分差=14.2, 票数=1)
[2026-12-14 10:00:12][info]   [Step 01] R1 钱=4 本=1(升费=5) 商店=[#4:烈夏(2金)] 满手牌=False -> 买商店卡位#4 (V=18.00)
[2026-12-14 10:00:13][info]   [购买复核 1] 卡位#4「烈夏」 新增槽=[9]
[2026-12-14 10:00:14][info]     -> 拖拽整备格#9 (烈夏) -> 棋盘(3,3) 朝向=up
[2026-12-14 10:00:15][info]   [自动穿装] 乌萨斯呼吸器(格#1) [输出装] -> 烈夏@(3,3)
[2026-12-14 10:05:00][ok] [对局结算] 第 1 局结束：通关 | 最后休整回合 R14 | 策略=band_weakness | 本次累计 通关 1 / 中断 0
[2026-12-14 10:05:05][info] [等待休整期] 画面=1280x720 | 顶部横幅=返回主界面 | 右上按钮=继续 | 已就绪=False
[2026-12-14 10:05:15][info] [StrongholdMAA 自动选策·头像识图] 扫描 28 策略 -> AI(ONNX) 选择「金玉满堂」(band_gold, 相似度=0.90, V=9.80)
[2026-12-14 10:05:20][info]   [自动识图] 已锁定本局官方地图：m03 (长廊 | 误差=5.20, 分差=15.0, 票数=1)
[2026-12-14 10:05:22][info]   [Step 01] R1 钱=4 本=1(升费=5) 商店=[#3:真理(2金)] 满手牌=False -> 买商店卡位#3 (V=16.50)
[2026-12-14 10:05:23][info]   [购买复核 1] 卡位#3「真理」 新增槽=[8]
[2026-12-14 10:05:24][info]     -> 拖拽整备格#8 (真理) -> 棋盘(3,3) 朝向=right
[2026-12-14 10:05:25][info]   [自动穿装] 乌萨斯呼吸器(格#1) [输出装] -> 真理@(3,3)
[2026-12-14 10:08:00][ok] [对局结算] 第 2 局结束：中断 | 最后休整回合 R5 | 策略=band_gold | 本次累计 通关 1 / 中断 1
[2026-12-14 10:08:02][info] 实机任务已退出
"""
    parsed = parse_live_log_text(multi_match_log, cat, source_id="synth_multi", source_name="连续多局合成日志")
    assert len(parsed["sessions"]) == 2

    s1, s2 = parsed["sessions"]
    # 第 1 局独立且不包含第 2 局状态
    assert s1["map_id"] == "m11"
    assert s1["strategy_id"] == "band_weakness"
    assert s1["kpis"]["outcome"] == "通关"
    assert s1["kpis"]["total_equips"] == 1
    assert {(u["col"], u["row"]): u["name"] for u in s1["events"][-1]["state"]["board"]} == {(3, 3): "烈夏"}

    # 第 2 局继承任务元信息，但棋盘/整备/穿装去重集完全隔离
    assert s2["ai_label"].startswith("大乌萨斯")
    assert s2["device_name"] == "MuMu安卓设备"
    assert s2["map_id"] == "m03"
    assert s2["strategy_id"] == "band_gold"
    assert s2["kpis"]["outcome"] == "中断"
    first_step_s2 = next(e for e in s2["events"] if e["kind"].startswith("decision_"))
    assert first_step_s2["state"]["board"] == []
    assert first_step_s2["state"]["bench"] == []
    # 同回合 R1 同格位 (3,3) 同装备名不应被上一局的 _seen_equips_round 去重吞掉
    assert s2["kpis"]["total_equips"] == 1
    assert {(u["col"], u["row"]): u["name"] for u in s2["events"][-1]["state"]["board"]} == {(3, 3): "真理"}


def test_elite_merge_cleans_consumed_copies_in_bench_and_board():
    """三合一精锐合并保留在整备区或场上时，均应精确清理被消耗的 2 个同名非精锐副本，不留幽灵干员。"""
    cat = LiveCatalog.load(ROOT)
    merge_log = """\
[2026-12-14 11:00:00][info]   [Step 01] R1 钱=6 本=1(升费=5) 商店=[#1:烈夏(2金), #2:烈夏(2金), #3:烈夏(2金)] 满手牌=False -> 买商店卡位#1 (V=10.0)
[2026-12-14 11:00:01][info]   [购买复核 1] 卡位#1「烈夏」 新增槽=[9]
[2026-12-14 11:00:02][info]   [购买复核 1] 卡位#2「烈夏」 新增槽=[8]
[2026-12-14 11:00:03][info]   [购买复核 1] 卡位#3「烈夏」 新增槽=[7]
[2026-12-14 11:00:04][info]   [账本合精锐] 「烈夏」触发 3 合 1 精锐升级，保留 整备#9
[2026-12-14 11:00:10][info]     -> 拖拽整备格#6 (真理) -> 棋盘(1,1) 朝向=right
[2026-12-14 11:00:11][info]     -> 拖拽整备格#5 (真理) -> 棋盘(2,1) 朝向=right
[2026-12-14 11:00:12][info]     -> 拖拽整备格#4 (真理) -> 棋盘(3,1) 朝向=right
[2026-12-14 11:00:13][info]   [账本合精锐] 「真理」触发 3 合 1 精锐升级，保留 场上(1,1)★
"""
    parsed = parse_live_log_text(merge_log, cat, source_id="synth_merge", source_name="合成精锐日志")
    assert len(parsed["sessions"]) == 1
    events = parsed["sessions"][0]["events"]

    bench_merge_ev = next(e for e in events if e["kind"] == "elite_merge" and "烈夏" in e["title"])
    bench_lie = [b for b in bench_merge_ev["state"]["bench"] if b["name"] == "烈夏"]
    assert len(bench_lie) == 1
    assert bench_lie[0]["slot"] == 9
    assert bench_lie[0]["elite"] is True

    board_merge_ev = next(e for e in events if e["kind"] == "elite_merge" and "真理" in e["title"])
    board_truth = [u for u in board_merge_ev["state"]["board"] if u["name"] == "真理"]
    assert len(board_truth) == 1
    assert (board_truth[0]["col"], board_truth[0]["row"]) == (1, 1)
    assert board_truth[0]["elite"] is True


def test_land_confirm_shift_and_combat_round_sync():
    """落格实际偏移应发出同步事件并更新 _last_deploy；战斗折叠在后续帧识别出回合号时事件回合应同步对齐。"""
    cat = LiveCatalog.load(ROOT)
    sync_log = """\
[2026-12-14 12:00:00][info]   [Step 01] R1 钱=4 本=1(升费=5) 商店=[#1:烈夏(2金)] 满手牌=False -> 买商店卡位#1 (V=10.0)
[2026-12-14 12:00:01][info]   [购买复核 1] 卡位#1「烈夏」 新增槽=[9]
[2026-12-14 12:00:02][info]     -> 拖拽整备格#9 (烈夏) -> 棋盘(3,3) 朝向=up
[2026-12-14 12:00:03][info]     [落格确认] 烈夏 计划=(3, 3) 实际=(2, 3) 新增=[(2, 3)]
[2026-12-14 12:00:04][info]     [落格弹回] 整备格#9 撤回重试
[2026-12-14 12:00:10][info] [等待休整期] 画面=1280x720 | 顶部横幅=战斗进行中 | 右上按钮=X | 已就绪=False
[2026-12-14 12:00:18][info] [等待休整期] 画面=1280x720 | 顶部横幅=回合2中4/5 | 右上按钮=X | 已就绪=False
"""
    parsed = parse_live_log_text(sync_log, cat, source_id="synth_sync", source_name="落格与回合同步日志")
    assert len(parsed["sessions"]) == 1
    events = parsed["sessions"][0]["events"]

    adjust_ev = next(e for e in events if e["kind"] == "deploy_adjust")
    assert {(u["col"], u["row"]): u["name"] for u in adjust_ev["state"]["board"]} == {(2, 3): "烈夏"}
    assert adjust_ev["focus_cells"] == [{"col": 2, "row": 3, "style": "warn"}]

    # 弹回时应依据更新后的实际坐标 (2,3) 正确撤回，不留残影
    bounce_ev = next(e for e in events if e["kind"] == "deploy_bounce")
    assert bounce_ev["state"]["board"] == []
    assert any(b["slot"] == 9 and b["name"] == "烈夏" for b in bounce_ev["state"]["bench"])

    # 作战折叠事件在第二帧识别出回合2，标题、事件 round 与 state.round 必须一致为 2
    combat_ev = next(e for e in events if e["kind"] == "combat_wave")
    assert "R2 作战阶段" in combat_ev["title"]
    assert combat_ev["round"] == 2
    assert combat_ev["state"]["round"] == 2


def test_elite_merge_respects_reported_count_and_keeps_unrelated_copies():
    """新购的最后一张卡可能不进整备区，清账以控制器报告的数量为准。"""
    cat = LiveCatalog.load(ROOT)
    log = """\
[2026-12-14 11:00:00][info] [Step 01] R1 钱=8 本=1(升费=5) 商店=[] 满手牌=False -> 刷新商店 (V=1.0)
[2026-12-14 11:00:01][info] [购买复核 1] 卡位#1「烈夏」 新增槽=[9]
[2026-12-14 11:00:02][info] [购买复核 1] 卡位#2「烈夏」 新增槽=[8]
[2026-12-14 11:00:03][info] [购买复核 1] 卡位#3「烈夏」 新增槽=[7]
[2026-12-14 11:00:04][info] [账本合精锐] 「烈夏」触发 3 合 1 精锐升级，保留 整备#9★ 并清理 1 个被消耗副本
[2026-12-14 11:00:05][info] [购买复核 1] 卡位#4「星极」 新增槽=[0]
[2026-12-14 11:00:06][info] [账本合精锐] 「星极」触发 2 合 1 精锐升级，保留 整备#0★ 并清理 0 个被消耗副本
"""
    session = parse_live_log_text(log, cat)["sessions"][0]
    assert session["kpis"]["total_elites"] == 2
    merges = [e["title"] for e in session["events"] if e["kind"] == "elite_merge"]
    assert "三合一" in merges[0] and "二合一" in merges[1]
    bench = session["events"][-1]["state"]["bench"]
    assert {u["slot"]: (u["name"], u["elite"]) for u in bench} == {
        9: ("烈夏", True), 7: ("烈夏", False), 0: ("星极", True),
    }
