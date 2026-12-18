"""云端大模型 (OpenAI / Gemini / Anthropic 兼容) 宏动作经济大脑。

核心机制：
1. **宏动作队列（Macro-Action Queue）**：把实时状态机局面（回合、资金、血量、本数、禁盟约、
   活跃盟约/层数、场上/整备/装备、商店槽位、三合一提示）与**完整合法动作编号清单**发给云端模型，
   一次返回多步有序计划（如连续买牌/卖牌/穿装/升级/刷新或结束休整）。
   只要后续步骤仍符合实机 `legal_mask` 且商店未发生意外变化，直接从本地队列 0ms 弹出执行，
   将每回合 API 调用压低至 1~3 次，彻底解决休整期倒计时延迟瓶颈。
2. **多协议免 SDK 支持**：直接用 `httpx` 支持 `openai`（含 DeepSeek / OpenRouter / SiliconFlow /
   Ollama / vLLM）、`gemini`（Google AI Studio REST）和 `anthropic`（Claude Messages API）。
3. **零宕机兜底**：未配置 API Key、网络超时或解析失败时无缝回退至规则引擎（或 AlphaArk），
   绝不卡死实机对局。
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import httpx
import numpy as np

_AGENT_DIR = Path(__file__).resolve().parent
_MAA_ROOT = _AGENT_DIR.parent
_HUB_ROOT = _MAA_ROOT.parent
_RL_DIR = _HUB_ROOT / "stronghold_rl_ai"
if str(_RL_DIR) not in sys.path:
    sys.path.insert(0, str(_RL_DIR))

from env import (  # noqa: E402
    ACT_BUY_START,
    ACT_END_BALANCED,
    ACT_END_FRONTPUSH,
    ACT_END_TURTLE,
    ACT_EQUIP_DPS,
    ACT_EQUIP_TANK,
    ACT_FREEZE,
    ACT_REFRESH,
    ACT_SELL_EQUIP,
    ACT_SELL_START,
    ACT_UPGRADE,
    SHOP_SLOTS,
    StrongholdRLEnv,
)

DEFAULT_CONFIG_PATH = _MAA_ROOT / "config" / "llm_config.json"

_DEFAULT_BASE_URLS = {
    "openai": "https://api.openai.com/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta",
    "anthropic": "https://api.anthropic.com/v1",
}

_SYSTEM_PROMPT = """你是《明日方舟》「卫戍协议：盟约」高难模式（单人规程20 / 联机）的战术决策AI。
你会收到当前休整期的完整结构化局面状态和【合法动作编号列表】。
请根据局势做出强力的自走棋经济与阵容决策，并输出**严格 JSON**（不要输出任何额外解释）：

核心策略要点：
1. 三张同名普通干员会自动合成【精锐】并触发晋升三选一奖励，优先凑核心输出/关键体系的三合一。
2. 尽早围绕未被禁用的核心盟约（3/6人激活）+ 强力副盟约（精准/奥术/迅捷/奇迹/聚合/坚守等）构筑阵容，高阶核心干员与叠层机制极为重要。
3. 前期注意稳血与合理升本（尽量不在无牌可买时浪费金币空刷），满手牌时及时卖掉低阶打工卡腾位。
4. 你可以一次输出 1~6 步连续动作组成 `plan`（例如先买几张卡，再升本或刷新）；**遇到刷新商店(7)或升级商店(6)时，请把它放在本批 plan 的最后一步**，因为之后商店内容会变化，系统会立刻给你最新商店再规划。
5. 只能从【合法动作编号列表】里挑选 `action` 整数编号。结束本回合请选 22（均衡）/23（前压）/24（铁桶）。

严格按此 JSON 结构输出：
{
  "strategy_note": "一句话总结当前构筑思路（<=30字）",
  "plan": [
    {"action": 0, "reason": "简短原因"},
    {"action": 6, "reason": "简短原因"}
  ]
}"""


@dataclass
class LlmConfig:
    provider: str = "openai"  # "openai" | "gemini" | "anthropic"
    base_url: str = "https://api.openai.com/v1"
    api_key: str = ""
    model: str = "gpt-4o-mini"
    timeout_sec: float = 15.0
    temperature: float = 0.15
    max_macro_steps: int = 6
    extra_prompt: str = ""

    @classmethod
    def load(cls, path: Path | None = None) -> LlmConfig:
        cfg = cls()
        p = Path(path or DEFAULT_CONFIG_PATH)
        if p.is_file():
            try:
                raw = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    for k in ("provider", "base_url", "api_key", "model", "extra_prompt"):
                        if k in raw and raw[k] is not None:
                            setattr(cfg, k, str(raw[k]).strip())
                    if "timeout_sec" in raw:
                        cfg.timeout_sec = max(3.0, min(90.0, float(raw["timeout_sec"])))
                    if "temperature" in raw:
                        cfg.temperature = max(0.0, min(1.5, float(raw["temperature"])))
                    if "max_macro_steps" in raw:
                        cfg.max_macro_steps = max(1, min(10, int(raw["max_macro_steps"])))
            except Exception:
                pass
        # 环境变量覆盖（便于命令行/CI 注入）
        if os.environ.get("STRONGHOLD_LLM_PROVIDER"):
            cfg.provider = os.environ["STRONGHOLD_LLM_PROVIDER"].strip().lower()
        if os.environ.get("STRONGHOLD_LLM_BASE_URL"):
            cfg.base_url = os.environ["STRONGHOLD_LLM_BASE_URL"].strip()
        if os.environ.get("STRONGHOLD_LLM_MODEL"):
            cfg.model = os.environ["STRONGHOLD_LLM_MODEL"].strip()
        if os.environ.get("STRONGHOLD_LLM_API_KEY"):
            cfg.api_key = os.environ["STRONGHOLD_LLM_API_KEY"].strip()
        elif not cfg.api_key:
            env_key_map = {
                "openai": "OPENAI_API_KEY",
                "gemini": "GEMINI_API_KEY",
                "anthropic": "ANTHROPIC_API_KEY",
            }
            fallback_env = env_key_map.get(cfg.provider, "OPENAI_API_KEY")
            if os.environ.get(fallback_env):
                cfg.api_key = os.environ[fallback_env].strip()
        if not cfg.base_url:
            cfg.base_url = _DEFAULT_BASE_URLS.get(cfg.provider, _DEFAULT_BASE_URLS["openai"])
        return cfg

    def save(self, path: Path | None = None) -> Path:
        p = Path(path or DEFAULT_CONFIG_PATH)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(asdict(self), ensure_ascii=False, indent=2), encoding="utf-8")
        return p

    def to_public_dict(self) -> dict[str, Any]:
        d = asdict(self)
        key = d.get("api_key") or ""
        d["has_api_key"] = bool(key)
        d["api_key_masked"] = (f"{key[:4]}...{key[-4:]}" if len(key) >= 10 else ("***" if key else ""))
        d.pop("api_key", None)
        return d


def _extract_json_object(text: str) -> dict[str, Any]:
    s = (text or "").strip()
    if not s:
        raise ValueError("模型返回为空")
    # 去掉 markdown 代码块包裹
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", s, flags=re.S)
    if fence:
        s = fence.group(1).strip()
    else:
        start = s.find("{")
        end = s.rfind("}")
        if start >= 0 and end > start:
            s = s[start : end + 1]
    return json.loads(s)


def call_llm_chat(cfg: LlmConfig, system_prompt: str, user_prompt: str) -> tuple[str, float]:
    """统一多协议 HTTP 调用，返回 (text, latency_ms)。"""
    t0 = time.perf_counter()
    provider = (cfg.provider or "openai").strip().lower()
    base = (cfg.base_url or _DEFAULT_BASE_URLS.get(provider, _DEFAULT_BASE_URLS["openai"])).rstrip("/")
    timeout = httpx.Timeout(cfg.timeout_sec, connect=min(8.0, cfg.timeout_sec))

    with httpx.Client(timeout=timeout, trust_env=True) as client:
        if provider == "gemini":
            if not cfg.api_key:
                raise RuntimeError("未配置 Gemini API Key")
            url = f"{base}/models/{cfg.model}:generateContent"
            payload = {
                "systemInstruction": {"parts": [{"text": system_prompt}]},
                "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
                "generationConfig": {
                    "temperature": cfg.temperature,
                    "responseMimeType": "application/json",
                },
            }
            resp = client.post(url, params={"key": cfg.api_key}, json=payload)
            resp.raise_for_status()
            data = resp.json()
            cands = data.get("candidates") or []
            parts = ((cands[0].get("content") or {}).get("parts") or []) if cands else []
            text = "".join(str(p.get("text") or "") for p in parts)
        elif provider == "anthropic":
            if not cfg.api_key:
                raise RuntimeError("未配置 Anthropic API Key")
            url = f"{base}/messages"
            headers = {
                "x-api-key": cfg.api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            }
            payload = {
                "model": cfg.model,
                "max_tokens": 512,
                "temperature": cfg.temperature,
                "system": system_prompt,
                "messages": [{"role": "user", "content": user_prompt}],
            }
            resp = client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
            blocks = data.get("content") or []
            text = "".join(str(b.get("text") or "") for b in blocks if b.get("type") == "text")
        else:
            # OpenAI 兼容协议（本地 Ollama/vLLM 可不填 Key）
            url = f"{base}/chat/completions"
            headers = {"Content-Type": "application/json"}
            if cfg.api_key:
                headers["Authorization"] = f"Bearer {cfg.api_key}"
            payload: dict[str, Any] = {
                "model": cfg.model,
                "temperature": cfg.temperature,
                "max_tokens": 512,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            }
            # 多数 OpenAI 兼容端点支持 json_object，如遇不支持可回退普通请求
            payload["response_format"] = {"type": "json_object"}
            resp = client.post(url, headers=headers, json=payload)
            if resp.status_code == 400 and "response_format" in resp.text.lower():
                payload.pop("response_format", None)
                resp = client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
            choices = data.get("choices") or []
            text = str(((choices[0].get("message") or {}).get("content") or "")) if choices else ""

    ms = (time.perf_counter() - t0) * 1000.0
    return text, ms


def describe_legal_actions(env: StrongholdRLEnv, legal_mask: np.ndarray) -> list[tuple[int, str]]:
    """把 56 维合法掩码翻译成简洁、无歧义的中文动作菜单，供大模型只选编号。"""
    out: list[tuple[int, str]] = []
    # 统计已有普通份数，标注三合一提示
    owned_nrm: dict[str, int] = {}
    owned_elite: set[str] = set()
    for u in list(env.board) + list(env.bench):
        if u.elite:
            owned_elite.add(u.spec.name)
        else:
            owned_nrm[u.spec.name] = owned_nrm.get(u.spec.name, 0) + 1

    for card in env.shop:
        act = ACT_BUY_START + card.slot
        if (not card.name) or card.bought or not (0 <= act < len(legal_mask)) or not legal_mask[act]:
            continue
        if card.kind == "operator" and card.op_spec is not None:
            covs = "/".join(card.op_spec.all_covenants)
            tag = ""
            if card.name in owned_elite:
                tag = "[已有精锐]"
            elif owned_nrm.get(card.name, 0) >= 2:
                tag = "[买即三合一精锐!]"
            elif owned_nrm.get(card.name, 0) == 1:
                tag = "[已有1张]"
            out.append((act, f"买商店#{card.slot} {card.name} ({card.tier}阶, {card.price}金, {covs}) {tag}".strip()))
        else:
            out.append((act, f"买装备#{card.slot} {card.name} ({card.tier}阶, {card.price}金)"))

    if legal_mask[ACT_UPGRADE]:
        out.append((ACT_UPGRADE, f"升级商店至{env.level + 1}本 (花费{env.upgrade_cost}金)"))
    if legal_mask[ACT_REFRESH]:
        cost_txt = f"免费(余{env.free_refreshes}次)" if env.free_refreshes > 0 else f"花费{env.refresh_cost}金"
        out.append((ACT_REFRESH, f"刷新商店 ({cost_txt})"))
    if legal_mask[ACT_FREEZE]:
        out.append((ACT_FREEZE, "解冻商店" if env.frozen else "冻结商店"))

    for idx, u in enumerate(env.bench):
        act = ACT_SELL_START + idx
        if 0 <= act < len(legal_mask) and legal_mask[act]:
            el = "精锐" if u.elite else "普通"
            out.append((act, f"卖整备#{idx} {u.spec.name}({el}, {u.spec.tier}阶, 返{u.sell_value()}金)"))

    if legal_mask[ACT_EQUIP_DPS]:
        out.append((ACT_EQUIP_DPS, "给主力输出穿装备"))
    if legal_mask[ACT_EQUIP_TANK]:
        out.append((ACT_EQUIP_TANK, "给前排/治疗穿装备"))
    if legal_mask[ACT_SELL_EQUIP]:
        out.append((ACT_SELL_EQUIP, "清理多余装备"))

    if legal_mask[ACT_END_BALANCED]:
        out.append((ACT_END_BALANCED, "结束休整(均衡阵型)"))
    if legal_mask[ACT_END_FRONTPUSH]:
        out.append((ACT_END_FRONTPUSH, "结束休整(前压集火)"))
    if legal_mask[ACT_END_TURTLE]:
        out.append((ACT_END_TURTLE, "结束休整(蓝门铁桶)"))
    return out


def build_state_prompt(env: StrongholdRLEnv, legal_actions: list[tuple[int, str]], focus_faction: str | None = None) -> str:
    """将 Shadow Env 压缩为高信息密度中文态势简报。"""
    deploy_cap = int(env.deploy_cap() if callable(env.deploy_cap) else env.deploy_cap)
    map_data = getattr(env, "map_data", None)
    map_str = f"{map_data.map_id}({map_data.name})" if map_data is not None else "未知"
    spec_terrains = sorted(getattr(map_data, "special_kinds", set()) or set())
    cov_counts = env._covenant_counts()
    active_covs = [
        f"{c}×{cnt}(层:{env.layers.get(c, 0)})"
        for c, cnt in sorted(cov_counts.items(), key=lambda x: (-x[1], -env.layers.get(x[0], 0)))
        if cnt > 0
    ]
    board_str = [
        f"{u.spec.name}{'(精)' if u.elite else ''}[{'+'.join(e.spec.name for e in u.equips)}]" if u.equips
        else f"{u.spec.name}{'(精)' if u.elite else ''}"
        for u in env.board
    ]
    bench_str = [
        f"#{i}:{u.spec.name}{'(精)' if u.elite else ''}"
        for i, u in enumerate(env.bench)
    ]
    eq_str = [f"{e.spec.name}{'(精)' if e.elite else ''}" for e in env.equip_bag]

    lines = [
        f"【对局状态】回合=R{env.round_num} | 血量={env.hp} | 资金={env.money} | 商店={env.level}本(升费{env.upgrade_cost}) | 免费刷新={env.free_refreshes} | 冻结={'是' if env.frozen else '否'} | 模式={'晋升三选一' if env.in_promo_shop else '常规休整'}",
        f"【地图与策略】地图={map_str} 特殊地形={spec_terrains or '无'} | 策略={env.strategy_id or '未知'} | 上阵={len(env.board)}/{deploy_cap} | 目标阵营={focus_faction or '自由构筑'}",
        f"【禁用盟约】核心={sorted(env.banned_core)} | 附加={sorted(env.banned_add)}",
        f"【当前盟约】{', '.join(active_covs[:12]) if active_covs else '无'}",
        f"【场上干员({len(env.board)})】{', '.join(board_str) if board_str else '空'}",
        f"【整备区({len(env.bench)}/10)】{', '.join(bench_str) if bench_str else '空'}",
        f"【待穿装备({len(env.equip_bag)}/5)】{', '.join(eq_str) if eq_str else '无'}",
        "【合法动作编号列表】",
    ]
    for act_id, desc in legal_actions:
        lines.append(f"  {act_id}: {desc}")
    return "\n".join(lines)


class LlmStrongholdBrain:
    """带宏动作计划队列与无缝兜底的云端大模型决策器。"""

    def __init__(
        self,
        config: LlmConfig | None = None,
        *,
        config_path: Path | None = None,
        caller: Callable[[LlmConfig, str, str], tuple[str, float]] | None = None,
    ) -> None:
        self.config_path = Path(config_path or DEFAULT_CONFIG_PATH)
        self.config = config or LlmConfig.load(self.config_path)
        self._caller = caller or call_llm_chat
        self._queue: list[tuple[int, str]] = []
        self._last_phase_key: tuple[int, bool, int] | None = None
        self._last_shop_cards: frozenset[tuple[int, str, int]] = frozenset()
        self.last_strategy_note: str = ""
        self.last_call_ms: float = 0.0
        self.total_api_calls: int = 0
        self.total_queue_hits: int = 0
        self.last_error: str = ""

    def reload_config(self) -> LlmConfig:
        self.config = LlmConfig.load(self.config_path)
        self.reset_plan()
        return self.config

    def reset_plan(self) -> None:
        self._queue.clear()
        self._last_phase_key = None
        self._last_shop_cards = frozenset()

    @staticmethod
    def _shop_sig(env: StrongholdRLEnv) -> tuple[tuple[int, bool, int], frozenset[tuple[int, str, int]]]:
        """仅当回合/晋升态/本数变化，或商店刷出先前未见的新卡时才清空宏队列；买走旧卡（子集缩减）保留剩余队列。"""
        phase_key = (int(env.round_num), bool(env.in_promo_shop), int(env.level))
        cards = frozenset(
            (int(c.slot), c.name, int(c.price))
            for c in env.shop
            if c.name and not c.bought
        )
        return phase_key, cards

    def decide(
        self,
        env: StrongholdRLEnv,
        legal_mask: np.ndarray,
        *,
        focus_faction: str | None = None,
        fallback_fn: Callable[[], tuple[int, float]] | None = None,
    ) -> tuple[int, float, str]:
        phase_key, cards_set = self._shop_sig(env)
        if self._last_phase_key != phase_key or not cards_set.issubset(self._last_shop_cards):
            self._queue.clear()
        self._last_phase_key = phase_key
        self._last_shop_cards = cards_set

        # 1. 尝试直接从本地宏队列 0ms 弹出合法步骤
        while self._queue:
            q_act, q_reason = self._queue.pop(0)
            if 0 <= q_act < len(legal_mask) and legal_mask[q_act]:
                self.total_queue_hits += 1
                note = f" | {self.last_strategy_note}" if self.last_strategy_note else ""
                return q_act, 1.0, f"[云端LLM·宏队列命中] {q_reason}{note}"

        # 2. 枚举合法动作；若仅剩 1 个合法动作（如只能结束休整）直接返回，省去一次 API 调用
        legal_actions = describe_legal_actions(env, legal_mask)
        if not legal_actions:
            return ACT_END_BALANCED, 0.0, "[云端LLM] 无合法动作，结束休整"
        if len(legal_actions) == 1:
            only_act, only_desc = legal_actions[0]
            return only_act, 1.0, f"[云端LLM·唯一合法] {only_desc}"

        # 3. 请求云端大模型生成新一轮宏动作计划
        legal_set = {a for a, _ in legal_actions}
        sys_prompt = _SYSTEM_PROMPT
        if self.config.extra_prompt:
            sys_prompt = f"{sys_prompt}\n\n用户附加偏好：{self.config.extra_prompt}"
        user_prompt = build_state_prompt(env, legal_actions, focus_faction=focus_faction)

        try:
            raw_text, ms = self._caller(self.config, sys_prompt, user_prompt)
            self.last_call_ms = ms
            self.total_api_calls += 1
            parsed = _extract_json_object(raw_text)
            self.last_strategy_note = str(parsed.get("strategy_note") or "").strip()[:80]
            plan_raw = parsed.get("plan")
            steps: list[tuple[int, str]] = []
            if isinstance(plan_raw, list):
                for item in plan_raw[: self.config.max_macro_steps]:
                    if isinstance(item, dict) and "action" in item:
                        a_int = int(item["action"])
                        r_txt = str(item.get("reason") or "").strip()[:60]
                        steps.append((a_int, r_txt or "大模型规划"))
                    elif isinstance(item, int):
                        steps.append((item, "大模型规划"))
            elif isinstance(parsed.get("action"), int):
                steps.append((int(parsed["action"]), str(parsed.get("reason") or "大模型决策")))

            # 过滤第一步必须立刻合法
            if steps and steps[0][0] in legal_set:
                first_act, first_reason = steps[0]
                # 遇到随机性动作（刷新/升本）或结束休整后不再缓存后续步骤
                if first_act not in (ACT_REFRESH, ACT_UPGRADE, ACT_END_BALANCED, ACT_END_FRONTPUSH, ACT_END_TURTLE):
                    rest: list[tuple[int, str]] = []
                    for a_i, r_i in steps[1:]:
                        rest.append((a_i, r_i))
                        if a_i in (ACT_REFRESH, ACT_UPGRADE, ACT_END_BALANCED, ACT_END_FRONTPUSH, ACT_END_TURTLE):
                            break
                    self._queue = rest
                self.last_error = ""
                q_tag = f" (+{len(self._queue)}步已入队)" if self._queue else ""
                note = f" | 思路:{self.last_strategy_note}" if self.last_strategy_note else ""
                return first_act, 1.0, f"[云端LLM:{self.config.model} | {ms:.0f}ms{q_tag}] {first_reason}{note}"
            raise ValueError(f"模型输出的首步动作非法: {steps[:2]}")
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            if fallback_fn is not None:
                fb_act, fb_val = fallback_fn()
                return fb_act, fb_val, f"[云端LLM回退({self.last_error[:60]})] 已无缝切换兜底决策"
            fb_act = ACT_END_BALANCED if ACT_END_BALANCED in legal_set else legal_actions[0][0]
            return fb_act, 0.0, f"[云端LLM失败回退: {self.last_error[:60]}]"

    def test_connection(self) -> dict[str, Any]:
        """供 Web UI「测试连通性」按钮调用的轻量自检。"""
        try:
            txt, ms = self._caller(
                self.config,
                "只返回 JSON: {\"ok\": true, \"reply\": \"pong\"}",
                "ping",
            )
            parsed = _extract_json_object(txt)
            return {
                "ok": True,
                "latency_ms": round(ms, 1),
                "model": self.config.model,
                "provider": self.config.provider,
                "reply": str(parsed.get("reply") or txt[:80]),
            }
        except Exception as exc:
            return {
                "ok": False,
                "model": self.config.model,
                "provider": self.config.provider,
                "error": f"{type(exc).__name__}: {exc}",
            }
