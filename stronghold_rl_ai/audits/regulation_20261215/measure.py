"""V8 rollout audit. By default, shorter replays never feed back into the policy."""
from __future__ import annotations

import argparse
from copy import copy
import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import onnxruntime as ort

RL = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RL))
import env

# options.maxPlayTime from the 13 regular act3autochess levels, checked by audit.py.
LIMITS = (45, 45, 55, 55, 55, 70, 85, 85, 95, 95, 115, 115, 115)
CONFIG = dict(difficulty_mode="mode_single_20", enable_v8_obs=True, stack_boss_reward=True,
              negative_hp_penalty=True, r14_primary_clear=True, boss_hp_scale=1.0)
# Segment J, R9–R12 HUD minus selected extra enemies at R9 and R11.
STRESS_COUNTS = {9: 31, 10: 32, 11: 35, 12: 50}


def constrain_counts(game):
    """Restrict only this instance, retaining relative weights and one draw per wave."""
    game.catalog = copy(game.catalog)
    waves = game.catalog.waves = copy(game.catalog.waves)
    waves.groups_by_round = waves.groups_by_round.copy()
    for rnd, count in STRESS_COUNTS.items():
        pool = [g for g in waves.groups_by_round[rnd]
                if len(waves._build_wave(rnd, g[1], g[2], 1.)[0]) == count]
        if not pool:
            raise ValueError(f"No R{rnd} groups with {count} spawns")
        waves.groups_by_round[rnd] = pool


def play(session, seeds, limit_regular=False, stress=False):
    games = [env.StrongholdRLEnv(seed=i, **CONFIG) for i in seeds]
    states = [game.reset(seed=i)[0] for game, i in zip(games, seeds)]
    if stress:
        for game in games:
            constrain_counts(game)
    stats = [dict(seed=i, steps=0, death=None, clear=False, boss14=False, boss15=False,
                  at15=False, over=[], hp_delta=0, free_left=0) for i in seeds]
    simulate = env.simulate_wave_combat

    def check_clock(*args, **kwargs):
        if limit_regular and rnd <= len(LIMITS):
            return simulate(*args, **{**kwargs, "max_time": LIMITS[rnd - 1]})
        result = simulate(*args, **kwargs)
        if rnd <= len(LIMITS) and result.duration_sec > LIMITS[rnd - 1]:
            # Repeat just this wave with identical RNG and placements. Preserve the baseline.
            alt = simulate(*args, **{**kwargs, "max_time": LIMITS[rnd - 1]})
            extra = min(10, alt.hp_damage) - min(10, result.hp_damage)
            row["over"].append([rnd, round(result.duration_sec, 2), extra])
            row["hp_delta"] += extra
        return result

    with patch.object(env, "simulate_wave_combat", check_clock):
        while active := [i for i, game in enumerate(games) if not game.done]:
            obs = np.stack([states[i] for i in active])
            masks = np.stack([games[i].action_mask() for i in active])
            logits, = session.run(["logits"], {"obs": obs, "action_mask": masks})
            if not np.isfinite(logits[masks]).all() or not masks.any(axis=1).all():
                raise ValueError("Invalid logits or empty action mask")
            for i, action in zip(active, np.argmax(np.where(masks, logits, -np.inf), axis=1)):
                game, row = games[i], stats[i]
                rnd, free = game.round_num, game.free_refreshes
                states[i], _, done, _, info = game.step(int(action))
                row["steps"] += 1
                if row["steps"] > 3000:
                    raise RuntimeError(f"Exceeded 3000 steps for seed {row['seed']}")
                if game.round_num > rnd:
                    row["free_left"] += free
                    if stress and game.round_num in STRESS_COUNTS:
                        if len(game.current_spawns) != STRESS_COUNTS[game.round_num]:
                            raise RuntimeError("Count constraint failed")
                        row.setdefault("pack", []).append(next(j for j, group in enumerate(
                            game.catalog.waves.groups_by_round[game.round_num])
                            if game.catalog.waves._build_wave(game.round_num, group[1], group[2], 1.)[0]
                            == game.current_spawns))
                if row["death"] is None and game.virtual_hp <= 0:
                    row["death"] = rnd
                if done:
                    row.update(clear=bool(info["cleared"]), boss14=bool(info["r14_boss_cleared"]),
                               boss15=bool(info["r15_boss_cleared"]), at15=game.round_num == 15)
    return stats


def summarize(rows):
    return dict(
        episodes=len(rows), steps=sum(r["steps"] for r in rows),
        dead_before_r14=sum((r["death"] or 99) < 14 for r in rows),
        dead_by_r14=sum((r["death"] or 99) <= 14 for r in rows),
        r14_boss_kills=sum(r["boss14"] for r in rows),
        clears=sum(r["clear"] for r in rows),
        entered_r15=sum(r["at15"] for r in rows),
        entered_r15_without_clear=sum(r["at15"] and not r["clear"] for r in rows),
        r15_boss_kills=sum(r["boss15"] for r in rows),
        r15_kills_without_clear=sum(r["boss15"] and not r["clear"] for r in rows),
        extra_time_waves=sum(len(r["over"]) for r in rows),
        changed_hp_waves=sum(delta != 0 for r in rows for _, _, delta in r["over"]),
        changed_hp_episodes=sum(any(d for _, _, d in r["over"]) for r in rows),
        extra_damage=sum(r["hp_delta"] for r in rows),
        carried_refresh_opportunities=sum(r["free_left"] for r in rows),
        refresh_episodes=sum(r["free_left"] > 0 for r in rows),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=RL.parent / "stronghold_maa/models/generalist_v7_2801.onnx")
    parser.add_argument("--seed", type=int, default=90000)
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--batch", type=int, default=10)
    parser.add_argument("--limit-regular", action="store_true",
                        help="Sensitivity run only. Apply R1–R13 limits in memory to the full trajectory.")
    parser.add_argument("--stress", action="store_true",
                        help="Condition R9–12 on the observed base counts. Does not replay live gameplay.")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if min(args.count, args.batch) < 1:
        parser.error("count and batch must be positive")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    model = ort.InferenceSession(str(args.model), opts, providers=["CPUExecutionProvider"])
    rows = []
    for start in range(args.seed, args.seed + args.count, args.batch):
        rows.extend(play(model, range(start, min(start + args.batch, args.seed + args.count)),
                         limit_regular=args.limit_regular, stress=args.stress))
        print(summarize(rows), flush=True)
    if args.out:
        result = dict(config=CONFIG, model_sha256=hashlib.sha256(args.model.read_bytes()).hexdigest(),
                      ort=ort.__version__, numpy=np.__version__, python=sys.version.split()[0],
                      limit_regular=args.limit_regular, batch=args.batch, summary=summarize(rows), rows=rows)
        if args.stress:
            result["conditioned_base_counts"] = STRESS_COUNTS
        args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
