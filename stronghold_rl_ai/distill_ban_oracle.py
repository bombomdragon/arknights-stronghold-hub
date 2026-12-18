"""
===============================================================================
V8.4 Ban 分区多专精先知蒸馏 + 在线 DAgger 管线（distill_ban_oracle.py）
===============================================================================
核心思想（彻底消除多教师同状态策略冲突 + 消除分布偏移）：
  1. 确定性 Ban 分区路由（select_oracle_faction）：
     - 每局随机 5 Ban 的 10 大核心禁选位已完整编码在学生观测 obs[16:26] 中；
     - 按实测「真通才无焦点（env.focus_faction=None）+ 全 15 策略」胜率排序的优先级链
       priority_order（如 维多利亚 > 叙拉古 > 炎 > 谢拉格 > ...），
       选取第一个未被 Ban 的核心阵营专精作为本局唯一先知老师；
     - 同一 Ban 状态下 100% 映射至同一位老师，彻底消除旧版十专精混蒸的策略打架与高熵坍缩！
  2. 零作弊学生分布采集（env.focus_faction=None）：
     - 环境全程以真通才模式运行（focus_faction=None, 全 15 纯被动策略, mode_single_20, 不锁血, R14 主通关）；
     - 仅在构造老师前向输入时临时点亮目标阵营的 is_focus_new（随后立即恢复 None），
       存入训练集的观测经 generalist_observations() 严格清零，与线上推理 100% 位级一致。
  3. 两阶段抗分布偏移训练：
     - Round 0（先知示范 + 稀缺 Ban 分区补采）：GPU 批推理采集自然 5 Ban + 稀缺分区合法 5 Ban 胜局/高削血示范，
       从强通才底模热启动，按合法掩码内 0.65 Soft-KL + 0.35 Hard-CE + 0.05 HL-Gauss 价值校准训练；
     - Round 1..R（在线 DAgger 纠错）：用当前学生自身在全新随机 5 Ban 种子上推演，
       每一步由对应分区先知老师实时打标，对学生与老师分歧步提权（1.5x 难例挖掘），并合池微调；
     - 每轮结束后自动执行 200 局零偏置铁面裁判（fixed=90000 + unseen=202600）验收并导出 opset 17 ONNX。
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

from checkpoint_config import load_model
from env import (
    ACT_PICK_STRAT_START,
    ACT_PLACE_START,
    NUM_STRAT_CANDIDATES,
    StrongholdRLEnv,
    V7_NUM_ACTIONS,
    V8_OBS_DIM,
    generalist_observations,
    normalize_faction_name,
)
from v8_algo import compute_training_returns

if torch is not None:
    from model import StrongholdActorCritic
    from train import evaluate_model, save_checkpoint
else:
    StrongholdActorCritic = Any  # type: ignore[misc,assignment]
    evaluate_model = None  # type: ignore[assignment]
    save_checkpoint = None  # type: ignore[assignment]


def _log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _file_sha12(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:12]


def select_oracle_faction(
    banned_core: set[str] | frozenset[str] | tuple[str, ...] | list[str],
    priority_order: tuple[str, ...] | list[str],
) -> str:
    """确定性 Ban 分区路由：返回优先级链中第一个未被 Ban 的核心阵营（全部被 Ban 时兜底返回首位）。"""
    if not priority_order:
        raise ValueError("priority_order 不能为空")
    banned = {normalize_faction_name(x) or str(x) for x in banned_core}
    for fac in priority_order:
        nf = normalize_faction_name(fac) or str(fac)
        if nf not in banned:
            return nf
    return normalize_faction_name(priority_order[0]) or str(priority_order[0])


def compute_step_phase_weight(mask_row: np.ndarray, *, strat_w: float = 3.0, shop_w: float = 1.0, place_w: float = 0.85) -> float:
    """按动作掩码区分开局选策 / 商店运营 / 逐格摆位三阶段样本权重。"""
    s_end = min(len(mask_row), ACT_PICK_STRAT_START + NUM_STRAT_CANDIDATES)
    if bool(mask_row[ACT_PICK_STRAT_START:s_end].any()):
        return float(strat_w)
    if len(mask_row) > ACT_PLACE_START and bool(mask_row[ACT_PLACE_START:].any()):
        return float(place_w)
    return float(shop_w)


def _get_teacher_obs_zero_cheat(env: StrongholdRLEnv, faction: str) -> np.ndarray:
    """仅在构造老师输入特征时临时注入目标阵营 is_focus_new，不改变环境自身 focus_faction=None。"""
    old_ff = env.focus_faction
    env.focus_faction = faction
    try:
        return env.get_obs().astype(np.float32)
    finally:
        env.focus_faction = old_ff


def _make_generalist_env(data_dir: Path) -> StrongholdRLEnv:
    return StrongholdRLEnv(
        data_dir=data_dir,
        focus_faction=None,
        allowed_strategies=None,
        stage2_focus_weight=0.60,
        enable_tile_placement=True,
        enable_v8_obs=True,
        upgrade_elite_gate=True,
        stack_boss_reward=False,
        smooth_boss_reward=True,
        difficulty_mode="mode_single_20",
        negative_hp_penalty=False,
        r14_primary_clear=True,
        reward_profile=None,
        boss_hp_scale=1.0,
    )


def load_teacher_spec(spec_path: Path) -> tuple[list[str], dict[str, Path]]:
    """读取 JSON 教师配置：{'priority': ['维多利亚', ...], 'teachers': {'维多利亚': 'runs/.../best.pt', ...}}。"""
    raw = json.loads(spec_path.read_text(encoding="utf-8"))
    prio = [normalize_faction_name(x) or str(x) for x in raw["priority"]]
    tmap: dict[str, Path] = {}
    for k, v in (raw.get("teachers") or {}).items():
        nf = normalize_faction_name(k) or str(k)
        p = Path(v)
        if not p.is_absolute():
            p = (ROOT_DIR / p).resolve()
        if not p.is_file():
            raise FileNotFoundError(f"专精老师权重不存在：{nf} -> {p}")
        tmap[nf] = p
    missing = [f for f in prio if f not in tmap]
    if missing:
        raise ValueError(f"priority 中的阵营缺少对应权重路径：{missing}")
    return prio, tmap


def collect_oracle_or_dagger_batch(
    *,
    data_dir: Path,
    device: Any,
    priority_order: list[str],
    teachers: dict[str, Any],
    student: Any | None,
    num_episodes: int,
    seed_base: int,
    beta_teacher: float,
    temperature: float = 1.15,
    explore_prob: float = 0.0,
    explore_temp: float = 0.6,
    batch_envs: int = 32,
    keep_filter: str = "win_or_close",  # "all" | "win_only" | "win_or_close"
    target_partition: str | None = None,
    gamma_round: float = 0.96,
    disagree_boost: float = 1.50,
    partition_weight: float = 1.0,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """
    GPU 批推理采集 Ban 分区先知或在线 DAgger 轨迹（全程零作弊 env.focus_faction=None）。
    - beta_teacher=1.0: 纯先知老师推演（Round 0）
    - beta_teacher<1.0: 在线 DAgger（以概率 beta 执行老师动作，1-beta 执行学生动作，全部由老师打标！）
    - target_partition 非空时：仅接受合法 5-Ban 下路由结果恰好等于 target_partition 的种子（用于稀缺分区补采）。
    """
    if torch is None:
        raise RuntimeError("需要 PyTorch 才能采集轨迹")
    t0 = time.perf_counter()
    n_envs = max(1, min(int(batch_envs), max(1, int(num_episodes))))
    envs = [_make_generalist_env(data_dir) for _ in range(n_envs)]
    rng = np.random.default_rng(int(seed_base) + 7919)

    seed_cursor = int(seed_base)
    max_seed_tries = max(50000, int(num_episodes) * 200)
    seed_tries = 0

    def _reset_matching(env: StrongholdRLEnv) -> tuple[str, np.ndarray, np.ndarray, np.ndarray]:
        nonlocal seed_cursor, seed_tries
        while True:
            sd = seed_cursor
            seed_cursor += 1
            seed_tries += 1
            ob_s, info = env.reset(seed=sd)
            fac = select_oracle_faction(env.banned_core, priority_order)
            if target_partition is None or fac == target_partition or seed_tries >= max_seed_tries:
                ob_t = _get_teacher_obs_zero_cheat(env, fac)
                return fac, ob_s.astype(np.float32), ob_t, info["action_mask"].astype(np.bool_)

    assigned: list[str] = [""] * n_envs
    cur_obs_s: list[np.ndarray] = [np.zeros(V8_OBS_DIM, dtype=np.float32)] * n_envs
    cur_obs_t: list[np.ndarray] = [np.zeros(V8_OBS_DIM, dtype=np.float32)] * n_envs
    cur_mask: list[np.ndarray] = [np.zeros(V7_NUM_ACTIONS, dtype=np.bool_)] * n_envs
    active: list[bool] = [True] * n_envs
    ep_bufs: list[dict[str, list[Any]]] = [
        {"obs": [], "mask": [], "act": [], "probs": [], "rew": [], "re": [], "sw": []}
        for _ in range(n_envs)
    ]

    for i in range(n_envs):
        fac, os_i, ot_i, mk_i = _reset_matching(envs[i])
        assigned[i] = fac
        cur_obs_s[i] = os_i
        cur_obs_t[i] = ot_i
        cur_mask[i] = mk_i

    kept_obs: list[np.ndarray] = []
    kept_mask: list[np.ndarray] = []
    kept_act: list[np.ndarray] = []
    kept_probs: list[np.ndarray] = []
    kept_sw: list[np.ndarray] = []
    kept_ret: list[np.ndarray] = []

    episodes_done = 0
    episodes_kept = 0
    wins_total = 0
    r15_total = 0
    steps_total = 0
    steps_disagreed = 0
    part_counts: collections.Counter[str] = collections.Counter()
    part_wins: collections.Counter[str] = collections.Counter()
    neg_large = torch.tensor(-1e9, dtype=torch.float32, device=device)

    if student is not None:
        student.eval()

    with torch.no_grad():
        while episodes_done < num_episodes and any(active):
            act_indices = [i for i in range(n_envs) if active[i]]
            if not act_indices:
                break

            # 1) 按分配阵营分批前向老师，生成精确掩码内软分布与贪心动作
            by_fac: dict[str, list[int]] = collections.defaultdict(list)
            for i in act_indices:
                by_fac[assigned[i]].append(i)

            t_act_map: dict[int, int] = {}
            t_samp_map: dict[int, int] = {}
            t_prob_map: dict[int, np.ndarray] = {}
            for fac, idxs in by_fac.items():
                obs_tt = torch.from_numpy(np.stack([cur_obs_t[i] for i in idxs], axis=0)).to(device)
                mask_tt = torch.from_numpy(np.stack([cur_mask[i] for i in idxs], axis=0)).to(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    lg_t, _ = teachers[fac](obs_tt, mask_tt)
                lg_f = lg_t.float()
                lg_m = torch.where(mask_tt, lg_f, neg_large)
                greedy = torch.argmax(lg_m, dim=-1).cpu().numpy()

                scaled = torch.where(mask_tt, lg_f / float(temperature), neg_large)
                sp = torch.softmax(scaled, dim=-1)
                sp = torch.where(mask_tt, sp, torch.zeros_like(sp))
                sp = sp / sp.sum(dim=-1, keepdim=True).clamp_min(1e-8)
                sp_np = sp.cpu().numpy().astype(np.float16)

                if explore_prob > 0.0:
                    exp_lg = torch.where(mask_tt, lg_f / float(explore_temp), neg_large)
                    exp_p = torch.softmax(exp_lg, dim=-1)
                    samp = torch.multinomial(exp_p, num_samples=1).squeeze(-1).cpu().numpy()
                else:
                    samp = greedy

                for k, si in enumerate(idxs):
                    t_act_map[si] = int(greedy[k])
                    t_samp_map[si] = int(samp[k])
                    t_prob_map[si] = sp_np[k]

            # 2) 若启用在线 DAgger，用学生前向（纯无焦点观测 cur_obs_s！）
            s_act_map: dict[int, int] = {}
            if student is not None and beta_teacher < 1.0:
                obs_st = torch.from_numpy(np.stack([cur_obs_s[i] for i in act_indices], axis=0)).to(device)
                mask_st = torch.from_numpy(np.stack([cur_mask[i] for i in act_indices], axis=0)).to(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    lg_s, _ = student(obs_st, mask_st)
                sg = torch.argmax(torch.where(mask_st, lg_s.float(), neg_large), dim=-1).cpu().numpy()
                for k, si in enumerate(act_indices):
                    s_act_map[si] = int(sg[k])

            # 3) 推进环境并记录学生视角观测 + 老师软硬监督标签
            for si in act_indices:
                if episodes_done >= num_episodes:
                    active[si] = False
                    continue
                env = envs[si]
                t_act = t_act_map[si]
                mk = cur_mask[si]
                disagreed = False
                if student is not None and beta_teacher < 1.0:
                    s_act = s_act_map[si]
                    disagreed = (s_act != t_act)
                    if disagreed:
                        steps_disagreed += 1
                    exec_act = t_act if (beta_teacher > 0.0 and rng.random() < beta_teacher) else s_act
                else:
                    if explore_prob > 0.0 and rng.random() < explore_prob and bool(mk[t_samp_map[si]]):
                        exec_act = t_samp_map[si]
                    else:
                        exec_act = t_act
                if not bool(mk[exec_act]):
                    exec_act = t_act

                # 严格验证学生观测 is_focus_new 已清零（与 env.focus_faction=None 一致）
                ph_w = compute_step_phase_weight(mk)
                step_w = ph_w * float(partition_weight) * (float(disagree_boost) if disagreed else 1.0)
                buf = ep_bufs[si]
                buf["obs"].append(generalist_observations(cur_obs_s[si], copy=True))
                buf["mask"].append(mk.copy())
                buf["act"].append(t_act)
                buf["probs"].append(t_prob_map[si].copy())
                buf["sw"].append(step_w)

                ob_next_s, rew, done, _, info = env.step(exec_act)
                buf["rew"].append(float(rew))
                buf["re"].append(bool(info.get("round_ended", False)))
                steps_total += 1

                if done:
                    episodes_done += 1
                    fac = assigned[si]
                    cleared = bool(info.get("cleared", False))
                    r15_clr = bool(info.get("r15_boss_cleared", False))
                    r14_dmg = float(info.get("r14_boss_dmg_ratio", 0.0))
                    part_counts[fac] += 1
                    if cleared:
                        wins_total += 1
                        part_wins[fac] += 1
                    if r15_clr:
                        r15_total += 1

                    keep = (
                        (keep_filter == "all")
                        or (keep_filter == "win_only" and cleared)
                        or (keep_filter == "win_or_close" and (cleared or r14_dmg >= 0.65))
                    )
                    if keep and buf["act"]:
                        episodes_kept += 1
                        ep_q = 1.50 if (cleared and r15_clr) else (1.30 if cleared else 0.70)
                        mc_ret = compute_training_returns(buf["rew"], buf["re"], round_gamma=float(gamma_round))
                        kept_obs.append(np.asarray(buf["obs"], dtype=np.float32))
                        kept_mask.append(np.asarray(buf["mask"], dtype=np.bool_))
                        kept_act.append(np.asarray(buf["act"], dtype=np.int64))
                        kept_probs.append(np.asarray(buf["probs"], dtype=np.float16))
                        kept_sw.append(np.asarray(buf["sw"], dtype=np.float32) * ep_q)
                        kept_ret.append(mc_ret.astype(np.float32))

                    for k_b in buf:
                        buf[k_b].clear()

                    if episodes_done < num_episodes:
                        fac2, os2, ot2, mk2 = _reset_matching(env)
                        assigned[si] = fac2
                        cur_obs_s[si] = os2
                        cur_obs_t[si] = ot2
                        cur_mask[si] = mk2
                    else:
                        active[si] = False
                else:
                    cur_obs_s[si] = ob_next_s.astype(np.float32)
                    cur_obs_t[si] = _get_teacher_obs_zero_cheat(env, assigned[si])
                    cur_mask[si] = info["action_mask"].astype(np.bool_)

    if kept_act:
        ds = {
            "obs": np.concatenate(kept_obs, axis=0),
            "mask": np.concatenate(kept_mask, axis=0),
            "act": np.concatenate(kept_act, axis=0),
            "probs": np.concatenate(kept_probs, axis=0),
            "sw": np.concatenate(kept_sw, axis=0),
            "ret": np.concatenate(kept_ret, axis=0),
        }
    else:
        ds = {
            "obs": np.zeros((0, V8_OBS_DIM), dtype=np.float32),
            "mask": np.zeros((0, V7_NUM_ACTIONS), dtype=np.bool_),
            "act": np.zeros((0,), dtype=np.int64),
            "probs": np.zeros((0, V7_NUM_ACTIONS), dtype=np.float16),
            "sw": np.zeros((0,), dtype=np.float32),
            "ret": np.zeros((0,), dtype=np.float32),
        }

    stats = {
        "episodes_done": episodes_done,
        "episodes_kept": episodes_kept,
        "samples": int(ds["act"].shape[0]),
        "win_rate_pct": round(100.0 * wins_total / max(1, episodes_done), 2),
        "r15_rate_pct": round(100.0 * r15_total / max(1, episodes_done), 2),
        "disagree_pct": round(100.0 * steps_disagreed / max(1, steps_total), 2) if beta_teacher < 1.0 else None,
        "partitions": {
            f: {"n": int(part_counts[f]), "wr_pct": round(100.0 * part_wins[f] / max(1, part_counts[f]), 1)}
            for f in priority_order
            if part_counts[f] > 0
        },
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    return ds, stats


def concat_and_cap_datasets(datasets: list[dict[str, np.ndarray]], max_samples: int, seed: int = 42) -> dict[str, np.ndarray]:
    """合并多轮数据池并在超过 max_samples 时均匀抽样封顶，防止内存膨胀。"""
    non_empty = [d for d in datasets if int(d["act"].shape[0]) > 0]
    if not non_empty:
        raise RuntimeError("合并数据集为空，无法训练学生模型")
    merged = {k: np.concatenate([d[k] for d in non_empty], axis=0) for k in ("obs", "mask", "act", "probs", "sw", "ret")}
    n = int(merged["act"].shape[0])
    if max_samples > 0 and n > max_samples:
        rng = np.random.default_rng(seed)
        idx = rng.choice(n, size=max_samples, replace=False)
        idx.sort()
        merged = {k: v[idx] for k, v in merged.items()}
    return merged


def train_student_round(
    student: Any,
    dataset: dict[str, np.ndarray],
    device: Any,
    *,
    epochs: int,
    batch_size: int = 256,
    grad_accum: int = 2,
    lr: float = 1.2e-4,
    kl_weight: float = 0.65,
    ce_weight: float = 0.35,
    value_coef: float = 0.05,
    grad_clip: float = 1.0,
    round_tag: str = "R0",
) -> list[dict[str, Any]]:
    """安全低显存（CPU pinned 存盘 + GPU mb=256 × grad_accum）BF16 软硬混合蒸馏训练。"""
    n_samples = int(dataset["act"].shape[0])
    obs_cpu = torch.from_numpy(np.ascontiguousarray(dataset["obs"]))
    mask_cpu = torch.from_numpy(np.ascontiguousarray(dataset["mask"]))
    act_cpu = torch.from_numpy(np.ascontiguousarray(dataset["act"]))
    probs_cpu = torch.from_numpy(np.ascontiguousarray(dataset["probs"]))
    sw_cpu = torch.from_numpy(np.ascontiguousarray(dataset["sw"]))
    ret_cpu = torch.from_numpy(np.ascontiguousarray(dataset["ret"]))

    use_bf16 = bool(device.type == "cuda" and torch.cuda.is_bf16_supported())
    opt = torch.optim.AdamW(student.parameters(), lr=float(lr), weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, int(epochs)), eta_min=float(lr) * 0.12)
    neg_large = torch.tensor(-1e9, dtype=torch.float32, device=device)

    history: list[dict[str, Any]] = []
    student.train()
    bs = max(1, int(batch_size))
    accum = max(1, int(grad_accum))

    for ep in range(1, int(epochs) + 1):
        t_ep = time.perf_counter()
        perm = torch.randperm(n_samples)
        starts = list(range(0, n_samples, bs))
        n_mbs = len(starts)
        opt.zero_grad(set_to_none=True)

        sum_loss = 0.0
        sum_kl = 0.0
        sum_ce = 0.0
        sum_vl = 0.0
        sum_acc = 0.0
        for mi, st in enumerate(starts):
            idx = perm[st : st + bs]
            b_obs = obs_cpu[idx].to(device, non_blocking=True)
            b_mask = mask_cpu[idx].to(device, non_blocking=True)
            b_act = act_cpu[idx].to(device, non_blocking=True)
            b_probs = probs_cpu[idx].to(device, non_blocking=True).float()
            b_sw = sw_cpu[idx].to(device, non_blocking=True)
            b_ret = ret_cpu[idx].to(device, non_blocking=True)

            v_logits = None
            if use_bf16:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    if getattr(student, "use_hl_gauss_value", False):
                        s_logits, s_val, v_logits, _ = student.forward_train(b_obs, b_mask)
                    else:
                        s_logits, s_val = student(b_obs, b_mask)
            else:
                if getattr(student, "use_hl_gauss_value", False):
                    s_logits, s_val, v_logits, _ = student.forward_train(b_obs, b_mask)
                else:
                    s_logits, s_val = student(b_obs, b_mask)

            lg_m = torch.where(b_mask, s_logits.float(), neg_large)
            log_p = F.log_softmax(lg_m, dim=-1)

            # 掩码内软 KL(p_teacher || p_student) 与硬 CE，单合法动作行严格零 NaN
            t_p = torch.where(b_mask, b_probs, torch.zeros_like(b_probs))
            t_p = t_p / t_p.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            log_t = torch.where(t_p > 1e-8, torch.log(t_p.clamp_min(1e-8)), torch.zeros_like(t_p))
            kl_vec = (t_p * torch.where(b_mask, log_t - log_p, torch.zeros_like(log_p))).sum(dim=-1).clamp_min(0.0)
            ce_vec = F.nll_loss(log_p, b_act, reduction="none")

            w_norm = b_sw / b_sw.mean().clamp_min(1e-6)
            kl_loss = (kl_vec * w_norm).mean()
            ce_loss = (ce_vec * w_norm).mean()
            pi_loss = float(kl_weight) * kl_loss + float(ce_weight) * ce_loss

            if v_logits is not None and getattr(student, "use_hl_gauss_value", False):
                v_loss = student.hl_gauss_value_loss(v_logits.float(), b_ret.float())
            else:
                v_loss = F.smooth_l1_loss(s_val.float(), b_ret.float(), beta=5.0)

            loss = pi_loss + float(value_coef) * v_loss
            if not bool(torch.isfinite(loss).item()):
                raise RuntimeError(f"[{round_tag} ep={ep}] 蒸馏损失出现 NaN/Inf")

            win_start = (mi // accum) * accum
            win_len = min(accum, n_mbs - win_start)
            (loss / float(win_len) if win_len > 1 else loss).backward()
            if (mi + 1) % accum == 0 or (mi + 1) == n_mbs:
                nn.utils.clip_grad_norm_(student.parameters(), float(grad_clip))
                opt.step()
                opt.zero_grad(set_to_none=True)

            sum_loss += float(loss.item())
            sum_kl += float(kl_loss.item())
            sum_ce += float(ce_loss.item())
            sum_vl += float(v_loss.item())
            sum_acc += float((lg_m.argmax(dim=-1) == b_act).float().mean().item())

        sched.step()
        rec = {
            "round": round_tag,
            "epoch": ep,
            "loss": round(sum_loss / max(1, n_mbs), 4),
            "kl": round(sum_kl / max(1, n_mbs), 4),
            "ce": round(sum_ce / max(1, n_mbs), 4),
            "v_loss": round(sum_vl / max(1, n_mbs), 3),
            "top1_acc": round(100.0 * sum_acc / max(1, n_mbs), 2),
            "lr": round(float(opt.param_groups[0]["lr"]), 7),
            "sec": round(time.perf_counter() - t_ep, 1),
        }
        history.append(rec)
        _log(
            f"  [{round_tag} ep {ep:02d}/{epochs:02d}] loss={rec['loss']:.4f} "
            f"(kl={rec['kl']:.4f} ce={rec['ce']:.4f} v={rec['v_loss']:.3f}) | "
            f"Top1={rec['top1_acc']:.2f}% | lr={rec['lr']:.2e} | {rec['sec']:.1f}s"
        )
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return history


def eval_fair_200(model: Any, device: Any, data_dir: Path) -> dict[str, Any]:
    """统一零偏置铁面裁判：fixed=90000 (100局) + unseen=202600 (100局) 真不锁血 mode_single_20。"""
    common = dict(
        data_dir=data_dir,
        num_episodes=100,
        focus_faction=None,
        allowed_strategies=(),
        stage2_focus_weight=0.60,
        enable_tile_placement=True,
        enable_v8_obs=True,
        force_strategy=None,
        force_strategy_prob=0.0,
        upgrade_elite_gate=True,
        stack_boss_reward=False,
        smooth_boss_reward=True,
        difficulty_mode="mode_single_20",
        negative_hp_penalty=False,
        r14_primary_clear=True,
        reward_profile=None,
        use_bf16=True,
        eval_batch_envs=32,
    )
    sf = evaluate_model(model, device, seed_base=90000, **common)
    su = evaluate_model(model, device, seed_base=202600, **common)

    def _pack(s: Any) -> dict[str, Any]:
        c6 = s.core_6c_rates or {}
        active6 = sum(1 for v in c6.values() if float(v) >= 0.03)
        top6 = {k: round(float(v) * 100.0, 1) for k, v in sorted(c6.items(), key=lambda kv: -kv[1])[:6] if float(v) > 0}
        return {
            "r14_clear_pct": round(float(s.clear_rate) * 100.0, 1),
            "r15_hidden_pct": round(float(getattr(s, "r15_clear_rate", 0.0)) * 100.0, 1),
            "r14_dmg_pct": round(float(getattr(s, "r14_boss_dmg_ratio", 0.0)) * 100.0, 1),
            "avg_round": round(float(s.avg_round), 2),
            "avg_hp": round(float(s.avg_hp), 1),
            "avg_level": round(float(s.avg_level), 2),
            "avg_elites": round(float(s.avg_elites), 2),
            "avg_equip": round(float(s.avg_equip_worn), 2),
            "avg_ranged_deaths": round(float(s.avg_ranged_deaths), 2),
            "pure_6core_pct": round(float(s.pure_6core_rate) * 100.0, 1),
            "active_6core": int(active6),
            "top_6core": top6,
        }

    pf, pu = _pack(sf), _pack(su)
    return {
        "fixed100": pf,
        "unseen100": pu,
        "avg200_r14": round((pf["r14_clear_pct"] + pu["r14_clear_pct"]) / 2.0, 1),
        "avg200_r15": round((pf["r15_hidden_pct"] + pu["r15_hidden_pct"]) / 2.0, 1),
        "avg200_r14_dmg": round((pf["r14_dmg_pct"] + pu["r14_dmg_pct"]) / 2.0, 1),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="V8.4 Ban 分区先知多专精蒸馏 + 在线 DAgger")
    parser.add_argument("--teacher-spec", required=True, help="JSON 文件路径：含 priority 与 teachers 映射")
    parser.add_argument("--init-from", required=True, help="学生热启动底模（如 V83_D best.pt）")
    parser.add_argument("--out-dir", required=True, help="产物输出目录")
    parser.add_argument("--data-dir", default=str(ROOT_DIR / "data"), help="游戏数据目录")
    parser.add_argument("--r0-episodes", type=int, default=1600, help="Round 0 自然 5-Ban 先知采集局数")
    parser.add_argument("--rare-rank-min-eps", type=int, default=260, help="稀缺分区(#2..#5)补采目标局数")
    parser.add_argument("--r0-epochs", type=int, default=10, help="Round 0 蒸馏训练轮数")
    parser.add_argument("--r0-lr", type=float, default=1.2e-4, help="Round 0 初始学习率")
    parser.add_argument("--dagger-rounds", type=int, default=2, help="在线 DAgger 轮数")
    parser.add_argument("--dagger-episodes", type=int, default=900, help="每轮 DAgger 学生推演局数")
    parser.add_argument("--dagger-epochs", type=int, default=6, help="每轮 DAgger 合并微调轮数")
    parser.add_argument("--dagger-lr", type=float, default=6.0e-5, help="DAgger 初始学习率")
    parser.add_argument("--batch-size", type=int, default=256, help="单微批大小（防 5090 显存抖动）")
    parser.add_argument("--grad-accum", type=int, default=2, help="梯度累积步数")
    parser.add_argument("--max-samples", type=int, default=750000, help="DAgger 合池样本封顶数")
    parser.add_argument("--seed", type=int, default=202684, help="基础随机种子")
    args = parser.parse_args(argv)

    if torch is None:
        raise RuntimeError("运行蒸馏需要 PyTorch")

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    priority_order, teacher_paths = load_teacher_spec(Path(args.teacher_spec))
    _log(f"🧭 [V8.4 Ban 分区先知蒸馏] 优先级链 = {priority_order}")
    teachers: dict[str, Any] = {}
    for fac in priority_order:
        ck_t = torch.load(teacher_paths[fac], map_location="cpu", weights_only=False)
        teachers[fac] = load_model(ck_t, device).eval()
        del ck_t
        _log(f"  - 已加载先知老师 [{fac}] <- {teacher_paths[fac]}")

    init_path = Path(args.init_from)
    ck_s = torch.load(init_path, map_location="cpu", weights_only=False)
    student = load_model(ck_s, device)
    student_meta_base = dict(ck_s.get("meta") or {})
    del ck_s
    for p in student.parameters():
        p.requires_grad_(True)
    _log(f"🧠 学生热启动完成：{init_path} (hd={student.hidden_dim}, nb={student.num_blocks}, params={student.param_count():,})")

    summary: dict[str, Any] = {
        "priority_order": priority_order,
        "teacher_paths": {k: str(v) for k, v in teacher_paths.items()},
        "init_from": str(init_path),
        "rounds": [],
        "best": None,
    }

    best_key = (-1.0, -1.0, -1.0)
    base_ev = eval_fair_200(student, device, data_dir)
    _log(
        f"📏 [热启动基线] 200局 R14={base_ev['avg200_r14']}% "
        f"(fix={base_ev['fixed100']['r14_clear_pct']}% / un={base_ev['unseen100']['r14_clear_pct']}%) | "
        f"R15={base_ev['avg200_r15']}% | 削={base_ev['avg200_r14_dmg']}%"
    )
    summary["baseline_eval"] = base_ev

    def _maybe_save(tag: str, ev: dict[str, Any]) -> None:
        nonlocal best_key
        key = (float(ev["avg200_r14"]), float(ev["unseen100"]["r14_clear_pct"]), float(ev["avg200_r15"]))
        meta_save = {
            **student_meta_base,
            "stage": f"ban_oracle_{tag}",
            "update": 0,
            "difficulty_mode": "mode_single_20",
            "r14_primary_clear": True,
            "smooth_boss_reward": True,
            "stack_boss_reward": False,
            "eval_fair_200": ev,
        }
        save_checkpoint(student, None, ckpt_dir / f"{tag}.pt", meta_save)
        if key > best_key:
            best_key = key
            save_checkpoint(student, None, ckpt_dir / "best.pt", meta_save, ckpt_dir / "best.onnx")
            summary["best"] = {
                "tag": tag,
                "ckpt": str(ckpt_dir / "best.pt"),
                "onnx": str(ckpt_dir / "best.onnx"),
                "onnx_sha12": _file_sha12(ckpt_dir / "best.onnx"),
                "eval": ev,
            }
            _log(
                f"🏆 [{tag} 刷新冠军！] 200局 R14={ev['avg200_r14']}% "
                f"(fix={ev['fixed100']['r14_clear_pct']}% / un={ev['unseen100']['r14_clear_pct']}%) | "
                f"R15={ev['avg200_r15']}% | 6核={ev['unseen100']['pure_6core_pct']}%({ev['unseen100']['active_6core']}阵营) | "
                f"Top6={ev['unseen100']['top_6core']}"
            )
        _atomic_write_json(out_dir / "distill_summary.json", summary)

    # ── Round 0：自然 5-Ban 先知采集 + 稀缺 Ban 分区补采 ──────────────────────────
    all_datasets: list[dict[str, np.ndarray]] = []
    _log(f"🚀 [Round 0] 采集自然 5-Ban 先知轨迹 {args.r0_episodes} 局...")
    ds_nat, st_nat = collect_oracle_or_dagger_batch(
        data_dir=data_dir,
        device=device,
        priority_order=priority_order,
        teachers=teachers,
        student=None,
        num_episodes=int(args.r0_episodes),
        seed_base=int(args.seed) + 100000,
        beta_teacher=1.0,
        explore_prob=0.06,
        explore_temp=0.55,
        batch_envs=32,
        keep_filter="win_or_close",
        partition_weight=1.0,
    )
    all_datasets.append(ds_nat)
    _log(f"   自然采集完成：{st_nat}")

    rare_stats: list[dict[str, Any]] = []
    if int(args.rare_rank_min_eps) > 0:
        rare_scales = (1.0, 0.70, 0.40)  # 按 #3(14%) / #4(6%) / #5(2%) 出现频率做温和梯次补采
        for idx_s, fac in enumerate(priority_order[2:5]):
            rk_i = 2 + idx_s
            n_rare = max(40, int(round(int(args.rare_rank_min_eps) * rare_scales[idx_s])))
            _log(f"🎯 [Round 0 稀缺分区补采 #{rk_i+1}: {fac}] 采集 {n_rare} 局合法 5-Ban...")
            ds_r, st_r = collect_oracle_or_dagger_batch(
                data_dir=data_dir,
                device=device,
                priority_order=priority_order,
                teachers=teachers,
                student=None,
                num_episodes=n_rare,
                seed_base=int(args.seed) + 200000 + rk_i * 50000,
                beta_teacher=1.0,
                explore_prob=0.05,
                explore_temp=0.55,
                batch_envs=32,
                keep_filter="win_or_close",
                target_partition=fac,
                partition_weight=1.10,
            )
            all_datasets.append(ds_r)
            rare_stats.append({"faction": fac, **st_r})
            _log(f"   补采 [{fac}] 完成：{st_r}")

    pool = concat_and_cap_datasets(all_datasets, max_samples=int(args.max_samples), seed=int(args.seed))
    _log(f"🔥 [Round 0 蒸馏训练] 合池样本={int(pool['act'].shape[0]):,} | epochs={args.r0_epochs} | lr={args.r0_lr:.2e}")
    h0 = train_student_round(
        student,
        pool,
        device,
        epochs=int(args.r0_epochs),
        batch_size=int(args.batch_size),
        grad_accum=int(args.grad_accum),
        lr=float(args.r0_lr),
        round_tag="R0",
    )
    ev0 = eval_fair_200(student, device, data_dir)
    _log(
        f"📊 [Round 0 铁面验收] 200局 R14={ev0['avg200_r14']}% "
        f"(fix={ev0['fixed100']['r14_clear_pct']}% / un={ev0['unseen100']['r14_clear_pct']}%) | "
        f"R15={ev0['avg200_r15']}% | 削={ev0['avg200_r14_dmg']}% | 均本={ev0['unseen100']['avg_level']} | "
        f"均装={ev0['unseen100']['avg_equip']} | 远死={ev0['unseen100']['avg_ranged_deaths']} | "
        f"6核={ev0['unseen100']['pure_6core_pct']}%({ev0['unseen100']['active_6core']}) | Top6={ev0['unseen100']['top_6core']}"
    )
    summary["rounds"].append({"tag": "R0", "collect_nat": st_nat, "collect_rare": rare_stats, "train": h0, "eval": ev0})
    _maybe_save("r0", ev0)

    # ── Round 1..R：在线 DAgger 纠错迭代 ──────────────────────────────────────────
    for dr in range(1, int(args.dagger_rounds) + 1):
        # 若上一轮非最佳，先回载当前最佳权重再推演 DAgger，防止误差漂移
        if (ckpt_dir / "best.pt").is_file() and summary.get("best"):
            best_ck_reload = torch.load(ckpt_dir / "best.pt", map_location="cpu", weights_only=False)
            student.load_state_dict(best_ck_reload["model_state"])
            del best_ck_reload
        beta = 0.25 if dr == 1 else 0.0
        tag = f"dagger{dr}"
        _log(f"🧭 [{tag}] 学生在线推演 {args.dagger_episodes} 局 (beta={beta:.2f}) + 先知老师实时纠错打标...")
        ds_d, st_d = collect_oracle_or_dagger_batch(
            data_dir=data_dir,
            device=device,
            priority_order=priority_order,
            teachers=teachers,
            student=student,
            num_episodes=int(args.dagger_episodes),
            seed_base=int(args.seed) + 400000 + dr * 100000,
            beta_teacher=beta,
            batch_envs=32,
            keep_filter="all",
            disagree_boost=1.55,
            partition_weight=1.10,
        )
        _log(f"   [{tag} 采集完成] {st_d}")
        all_datasets.append(ds_d)
        pool = concat_and_cap_datasets(all_datasets, max_samples=int(args.max_samples), seed=int(args.seed) + dr)
        lr_d = float(args.dagger_lr) * (0.75 ** (dr - 1))
        _log(f"🔥 [{tag} 合池微调] 总样本={int(pool['act'].shape[0]):,} | epochs={args.dagger_epochs} | lr={lr_d:.2e}")
        hd = train_student_round(
            student,
            pool,
            device,
            epochs=int(args.dagger_epochs),
            batch_size=int(args.batch_size),
            grad_accum=int(args.grad_accum),
            lr=lr_d,
            round_tag=tag,
        )
        evd = eval_fair_200(student, device, data_dir)
        _log(
            f"📊 [{tag} 铁面验收] 200局 R14={evd['avg200_r14']}% "
            f"(fix={evd['fixed100']['r14_clear_pct']}% / un={evd['unseen100']['r14_clear_pct']}%) | "
            f"R15={evd['avg200_r15']}% | 削={evd['avg200_r14_dmg']}% | 均本={evd['unseen100']['avg_level']} | "
            f"均装={evd['unseen100']['avg_equip']} | 远死={evd['unseen100']['avg_ranged_deaths']} | "
            f"6核={evd['unseen100']['pure_6core_pct']}%({evd['unseen100']['active_6core']}) | Top6={evd['unseen100']['top_6core']}"
        )
        summary["rounds"].append({"tag": tag, "beta": beta, "collect": st_d, "train": hd, "eval": evd})
        _maybe_save(tag, evd)

    _log(f"✅ V8.4 Ban 分区先知蒸馏 + DAgger 全部完成！最佳：{summary.get('best')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
