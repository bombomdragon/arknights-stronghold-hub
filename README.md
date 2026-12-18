# Stronghold Hub · 卫戍协议多大脑实机作战台

跨平台（macOS Apple Silicon / Windows / Linux）《明日方舟》「卫戍协议：盟约（规程 · 2.8.01）」实机工作台，支持 **画面自检 / 实时军师演练预览 / 单回合辅助 / 全自动托管** 与多种可插拔决策大脑。

## 核心特性

- **多大脑可插拔架构**
  - **Antigravity 接力指挥 (`--brain relay`)**：每回合休整期将结构化局面发布到 `GET /api/relay/state`，支持外部 Agent / 指挥官通过 `POST /api/relay/plan` 下发多步宏队列与自定义站位，本地 MaaFramework 秒速执行。
  - **AlphaArk v0.3.0 本地神经大脑 (`--brain alpha_ark`)**：内置注意力经济模型 `econ-v0.3.0.pt`（CPU ~2ms/步，规程 20 实机 96.6%）与生成式站位网络 `placement-v0.1.0.pt` + 打分器 `placement-scorer-v0.1.0.pt`（~20ms）。
  - **混合架构 (`--brain hybrid`)**：云端大模型宏动作队列负责跨策略/跨版本经济规划，AlphaArk 站位生成器负责毫秒级合法布阵。
  - **云端大模型 (`--brain llm`)**：兼容 OpenAI / DeepSeek / Google Gemini / Anthropic Claude 协议，支持 Web UI 在线配置与连通性测试。
  - **规则 & ONNX 引擎**：保留纯规则专家引擎、`Astra`、`奈奈` 脚本与 ONNX RL 接口。
- **现代化战术 Web 作战台**（`http://127.0.0.1:8765`）
  - 实时 7×4 SVG 战术沙盘、路径渲染、高台/地面/封锁地形区分与攻击范围预览；
  - 独立滚动左侧配置栏 + 底部常驻启动/停止操作区，专属接力指挥通道 / AlphaArk / 云端大模型卡片；
  - 对齐统一的商店 / 装备 / 整备区实时看板、可视化阵容编排器与免打字 AI 记忆纠错。
- **实机稳健性加固**
  - 乌萨斯 / 经典主题回合徽章与单字符资金（如 `7`）反色二值放大 OCR 兜底；
  - 本数单调护栏与 `upgrade_cost == 0` 误读防护；
  - 购买复核“原卡消失 + 卡面变化 + 唯一新增槽”三证放行，防单帧资金 OCR 漏读误触发提前结束整备期；
  - 多步宏队列按商店子集缩减保留剩余步骤，买走旧卡不重问、刷出新卡或触发晋升立即重规划。

## 快速开始

### 1. 环境准备（Python 3.11 / 3.12）
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. 开启模拟器 ADB
在模拟器（如 macOS BlueStacks Air、MuMu、雷电等）中开启 **ADB 调试**（常见地址 `127.0.0.1:5555`），进入《明日方舟》卫戍协议界面。如需指定自定义 `adb` 路径，可设置环境变量 `STRONGHOLD_ADB_PATH`。

### 3. 启动 Web 作战台（推荐）
```bash
./start_web.sh 8765
```
浏览器打开 `http://127.0.0.1:8765`：
1. 右上角「设置 → 设备连接」选择 **通用 ADB（安卓模拟器）** 并填入端口；
2. 左侧选择运行模式（`画面自检` / `演练预览` / `单回合辅助` / `自动托管`）与推理引擎；
3. 点击底部 **开始** 即可运行。

### 4. 命令行直连
```bash
# 画面与识别自检（绝不触控）
./start_live.sh --mode check --device adb-generic --adb-address 5555

# AlphaArk v0.3.0 实时军师（只推演，不触控）
./start_live.sh --mode dry --brain alpha_ark --device adb-generic --adb-address 5555

# Antigravity 接力指挥全自动托管（配合 GET /api/relay/state & POST /api/relay/plan）
STRONGHOLD_RELAY_TIMEOUT=300 ./start_live.sh --mode auto --brain relay --device adb-generic --adb-address 5555 --no-auto-next

# 混合架构（云端大模型经济 + AlphaArk 神经站位）
./start_live.sh --mode auto --brain hybrid --device adb-generic --adb-address 5555 --no-auto-next
```

## Relay JSON API 与标准 MCP Server

当选择 `--brain relay` 时，本地 Web 作战台与标准 **MCP stdio Server** 同时就绪：

### HTTP JSON API
- `GET /api/relay/state`：获取当前休整期结构化状态（`status: "waiting_plan" | "executing" | "idle"`、`request_id`、`state`、`legal_actions`、`alpha_ark_hint`、`prompt_text`）。
- `POST /api/relay/plan`：提交宏动作队列与布阵策略：
  ```json
  {
    "request_id": "r2-q4-...",
    "strategy_note": "R2 补高台法伤凑 2 灵巧",
    "plan": [
      {"action": 5, "reason": "买卡达"},
      {"action": 4, "reason": "买镜匠"},
      {"action": 22, "reason": "结束休整"}
    ],
    "placement_engine": "alpha_ark"
  }
  ```
- `POST /api/guide/query`：本地 2.8.01 攻略 RAG 检索与回合/阵容体检（支持 `query`、`round_num`、`board_names`、`faction`）。
- `POST /api/lineup/evaluate`：多套候选站位合法性校验 + **AlphaArk `placement-scorer-v0.1.0`** 批量神经打分 + 基线横评（~15ms）。
- `POST /api/regression/archive` & `GET /api/regression/cases`：一键将实机难例帧与 OCR 观测/预期脱敏归档到 `tests/regression_cases/` 供离线回归。

### 标准 MCP Server（Claude Code / Codex / Antigravity / Cursor 即插即用）
```json
{
  "mcpServers": {
    "stronghold-hub": {
      "command": "/path/to/stronghold-hub/.venv/bin/python",
      "args": [
        "/path/to/stronghold-hub/stronghold_maa/mcp_server.py",
        "--url",
        "http://127.0.0.1:8765"
      ]
    }
  }
}
```
内置 6 个标准 MCP 工具：`stronghold_get_state`、`stronghold_wait_turn`、`stronghold_submit_plan`、`stronghold_query_guide`、`stronghold_evaluate_lineup`、`stronghold_archive_regression`。

## 运行单元测试

```bash
cd stronghold_maa
../.venv/bin/python -m unittest tests/test_alpha_ark_and_llm_brains.py tests/test_absorbed_features.py -v
```

## 致谢

- 实机视觉、状态机、通用 ADB 与 Web 作战台底座基于 [bluenight258/arknights-stronghold-ai](https://github.com/bluenight258/arknights-stronghold-ai)
- 本地神经网络经济与站位模型基于 [Archettto/alpha-ark](https://github.com/Archettto/alpha-ark)
- MCP 协议、本地攻略 RAG、候选阵容试算与难例离线回归思路参考 [ArkStrongholdRL/ArkHarness](https://github.com/ArkStrongholdRL/ArkHarness)
- 自动化框架基于 [MaaFramework](https://github.com/MaaXYZ/MaaFramework)
