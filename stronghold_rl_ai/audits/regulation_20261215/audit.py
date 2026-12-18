"""Recheck the December regulation snapshot. Uses no live game or training checkpoint."""
from __future__ import annotations

import argparse
from collections import Counter
from copy import copy
import hashlib
import json
from pathlib import Path
import re
import sys
import tempfile
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
RL = HERE.parents[1]
sys.path.insert(0, str(RL))
import combat_sim as cs
import env

REF = "9aeb1e8b025ba6719a299dd915161b92a989af3e"
ROOT = f"https://raw.githubusercontent.com/Kengxxiao/ArknightsGameData/{REF}/zh_CN/gamedata/"
SOLO, MULTI = "mode_single_20", "mode_multi_abyss"


def read_pinned(cache, download, rel, expected, ref=REF):
    file = cache / Path(rel).name
    if file.exists():
        data = file.read_bytes()
    elif download:
        with urlopen(ROOT.replace(REF, ref) + rel, timeout=90) as response:
            data = response.read()
    else:
        raise FileNotFoundError(f"{file} is missing. Supply --download or use a populated --cache.")
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Snapshot hash mismatch for {rel}")
    if not file.exists():
        cache.mkdir(exist_ok=True, parents=True)
        file.write_bytes(data)
    return json.loads(data)


def snapshot(cache, download):
    checksums = json.loads((HERE / "sha256.json").read_text(encoding="utf-8"))

    def read(rel):
        return read_pinned(cache, download, rel, checksums[rel])

    activity = read("excel/activity_table.json")
    v = activity["activity"]["AUTOCHESS"]["act3autochess"]["V3_1_1"]
    general = activity["autoChessData"]
    names = {key: c["name"] for key, c in read("excel/character_table.json").items()}
    handbook = read("excel/enemy_handbook_table.json")["enemyData"]
    files = {item["levelId"] for mode in (SOLO, MULTI) for group in
             v["battleDataDict"][mode].values() for item in group}
    levels = {key: read(f"levels/{key.lower()}.json") for key in sorted(files)}
    return v, general, names, levels, handbook


def game(mode=SOLO, *, seed=7, **options):
    e = env.StrongholdRLEnv(seed=seed, difficulty_mode=mode, enable_v8_obs=True,
                            force_strategy="band_amiya", force_strategy_prob=1., **options)
    e.reset(seed=seed)
    e.step(env.ACT_PICK_STRAT_START + e.strategy_candidates.index("band_amiya"))
    return e


def static_checks(v, names):
    e = game()
    c = e.catalog
    ref = {names[d["charId"]]: d for d in v["charShopChessDatas"].values()
           if d["chessType"] != "DIY" and not d["isHidden"]}
    pool = {op.name: op for tier in c.ops_by_tier.values() for op in tier if not op.is_diy}
    operators = {d["name"]: d for d in json.loads((RL / "data/operators.json").read_text("utf-8"))["operators"]}
    profiles = json.loads((RL / "data/operator_profiles.json").read_text("utf-8"))["operators"]
    items = {names[d["trapId"]]: d for d in v["trapShopChessDatas"].values()}
    traits, mismatches, skills = [], [], {}

    def clean(s):
        return re.sub(r"<@[^>]+>|</>|\s|\\n", "", s or "")

    for name, d in ref.items():
        form = v["charChessDataDict"][d["chessId"]]
        bonds = {v["bondInfoDict"][key]["name"] for key in form["bondIds"]}
        if (name not in pool or d["chessLevel"] != pool[name].tier
                or bonds != set(pool[name].all_covenants)
                or form["upgradeNum"] != (2 if name in env.TWO_MERGE_ELITE_OPS else 3)):
            mismatches.append(name)
        for which, attr in (("normal", "chessId"), ("elite", "goldenChessId")):
            desc = v["charChessDataDict"][d[attr]]["desc"]
            text = "".join(t["traitDescription"] for t in operators.get(name, {}).get(which, {}).get("traits", []))
            if clean(desc) != clean(text):
                traits.append([name, which])
        index = profiles.get(name, {}).get("skillIndex")
        if d["defaultSkillIndex"] != index:
            skills[name] = [d["defaultSkillIndex"], index]
    const = v["constData"]
    return dict(
        regular=len(pool), reference_regular=len(ref), extra=sorted(pool.keys() - ref.keys()),
        operator_mismatches=mismatches, trait_text_mismatches=traits,
        different_skill_index_client_then_profile=skills,
        item_count=len(c.equipments), reference_items=len(items),
        mismatched_items=[n for n, d in items.items() if n not in c.equipments
                          or d["itemLevel"] != c.equipments[n].tier
                          or v["trapChessDataDict"][d["itemId"]]["purchasePrice"]
                          != env.get_equipment_price(c.equipments[n])],
        covenant_count=len(c.all_covenants),
        threshold_diffs=[d["name"] for d in v["bondInfoDict"].values()
                         if d["activeCount"] != c.cov_threshold.get(d["name"])],
        capacities_match=[const[k] for k in ("maxDeckChessCnt", "maxDeckEquipmentChessCnt",
                                            "maxBattleChessCnt", "costPlayerHpLimit")]
                         == [env.BENCH_CAPACITY, env.EQUIP_BAG_CAPACITY, env.BASE_DEPLOY_CAP,
                             env.NORMAL_ROUND_HP_DMG_CAP],
        diy_limit=const["diyCharLimitForLevels"],
        diy_available=dict(Counter(x.tier for tier in c.ops_by_tier.values() for x in tier if x.is_diy)),
        default_strategy_count=len(c.strategies), special_strategy_count=len(env.STRAT_META.keys() - set(c.strategies)),
        strategy_hp_diff=[s for s, d in env.STRAT_META.items() if d[2] != v["bandDataListDict"][s]["totalHp"]],
    )


def wave_checks(mode, v, general, levels):
    e = game(mode)
    w = e.catalog.waves
    templates = {val for k, val in general["constData"].items() if k.startswith("templateEnemy")}
    battles = v["battleDataDict"][mode]
    out = dict(
        client_maps={key.split("_")[-1]: d["weight"] for key, d in v["stageDatasDict"].items()
                     if mode in d["mode"]},
        client_sp_rounds=[int(r) for r, a in battles.items() if any(x["isSpPrepare"] for x in a)],
        client_boss_hp_reduce=[d["bossTurnHpReduceTime"] for d in general["turnInfoDataDict"][mode].values()
                               if d["isBossTurn"]],
        client_available_strategies=sum(mode not in d["inactiveModeIdList"] for d in v["bandDataListDict"].values()),
        shop_diffs=[], time_limits=[], late_groups={}, bosses={}, hp_diff=[], fixed_group_diff=[],
        client_intensity=v["modeDataDict"][mode]["difficultyDesc"],
        first_half_mismatches=[], fallback_to_abyss_buffs=mode not in json.loads(
            (RL / "data/garrison_spawns.json").read_text("utf-8"))["buffs"],
    )
    for key, row in v["shopLevelDataDict"][mode].items():
        level = int(key)
        e.level = level
        e._roll_shop()
        slots = Counter(card.kind for card in e.shop if not card.bought)
        if (slots["operator"] != row["charChessCount"] or slots["equipment"] != row["itemCount"]
                or (level < 6 and env.BASE_UPGRADE_COSTS[level] != row["initialUpgradePrice"])):
            out["shop_diffs"].append(level)
    for r, entries in battles.items():
        n = int(r)
        limits = {levels[entry["levelId"]]["options"]["maxPlayTime"] for entry in entries}
        if len(limits) != 1:
            raise ValueError(f"Round {r} has multiple limits")
        cap = limits.pop()
        out["time_limits"].append(cap)
        if n <= 13:
            for group in w.rounds_raw[r]:
                key = group["key"]
                ref = v["specialEnemyInfoDict"].get(key)
                if (ref and ref["randomWeight"] and ref["isInFirstHalf"] != (n <= 7)
                        and key not in cs.V3_1_1_REMOVED_PACK_KEYS):
                    out["first_half_mismatches"].append([n, key])
            groups = w.groups_by_round[n]
            times = [max(s.spawn_time for s in w._build_wave(n, a, b, 1.)[0]) for _, a, b in groups]
            out["late_groups"][r] = [sum(t > cap for t in times), len(groups), max(times)]
            continue
        for entry in entries:
            bid = entry["bossId"]
            key = general["bossInfoDict"][bid]["enemyId"]
            lvl = levels[entry["levelId"]]
            events = [x for wave in lvl["waves"] for f in wave["fragments"] for x in f["actions"]
                      if x["actionType"] == "SPAWN"]
            fixed = Counter()
            for x in events:
                if x["key"] not in templates:
                    fixed[x["key"]] += x["count"]
            route = lvl["routes"][next(x["routeIndex"] for x in events if x["key"] == key)]
            local = next(group for group in w.endgame_raw[r] if group["id"] == bid)
            spawns, _ = w._build_wave(n, w._filter_valid_acts(local["actions"]), True, 1.)
            actual = Counter(s.enemy.key for s in spawns)
            boss = next(s for s in spawns if s.enemy.key == key)
            hp = v["bossInfoDict"][bid]["bloodDataDict"][mode]
            if hp != boss.enemy.hp:
                out["hp_diff"].append(bid)
            if actual != fixed:
                out["fixed_group_diff"].append(bid)
            result = cs.simulate_wave_combat(e.catalog.maps["m02"], (), (boss,), team_atk_mult=1.,
                                             team_hp_mult=1., team_aspd_add=0., rng_seed=78)
            out["bosses"][bid] = dict(
                round=n, key=key, base_hp=hp, client_fixed=dict(fixed), local=dict(actual),
                client_checkpoints=[[x["type"], x["time"]] for x in route["checkpoints"]],
                isolated_m02_seconds=result.duration_sec, isolated_leaks=result.boss_leaks,
            )
    return out


def normal_packs(v, general, levels, handbook):
    """Check slot assignments separately from the count of the resulting waves."""
    w = game().catalog.waves
    info = v["specialEnemyInfoDict"]
    counts, changes, bad_packs = Counter(), {}, set()
    halves = {}
    for rnd in range(1, 14):
        group_data = [g for g in w.rounds_raw[str(rnd)] if g["key"] not in cs.V3_1_1_REMOVED_PACK_KEYS
                      and w._filter_valid_acts(g["acts"])]
        live = w.groups_by_round[rnd]
        if [w._filter_valid_acts(g["acts"]) for g in group_data] != [g[1] for g in live]:
            raise ValueError("Group metadata no longer lines up with training candidates.")
        expected = {k for k, x in info.items() if x["randomWeight"] and x["isInFirstHalf"] == (rnd <= 7)}
        local = {g["key"] for g in group_data}
        rates = Counter()
        for g, (weight, actions, _) in zip(group_data, live):
            key = g["key"]
            ref = info[key]
            rates[g["type"]] += weight
            slot_keys = {"N": ref["attachedNormalEnemyKeys"], "E": ref["attachedEliteEnemyKeys"], "S": [key]}
            for action in actions:
                slot = (action.get("slot") or "-")[0]
                counts[slot] += 1
                if slot == "-" or action["enemy"] in slot_keys[slot]:
                    continue
                bad_packs.add((rnd, key))
                change = changes.setdefault((key, slot, action["enemy"]), dict(
                    pack=key, name=handbook[key]["name"], slot=slot, local=action["enemy"],
                    local_name=handbook[action["enemy"]]["name"], client=slot_keys[slot],
                    client_names=[handbook[other]["name"] for other in slot_keys[slot]],
                    missing_in_training=[other for other in slot_keys[slot] if other not in w.enemies_raw],
                    actions=0, expanded_by_round={}))
                change["actions"] += 1
                per_round = change["expanded_by_round"]
                per_round[rnd] = per_round.get(rnd, 0) + len(w._build_wave(rnd, [action], False, 1.)[0])
        if rnd in (7, 13):
            halves[rnd] = dict(unique_candidates=len(local), client_keys=len(expected),
                               extra=sorted(local - expected), missing=sorted(expected - local),
                               type_weight_sums={k: round(n, 6) for k, n in rates.items()})
    stage = v["battleDataDict"][SOLO]["6"][0]["levelId"]
    special = general["constData"]["templateEnemySpecial"]
    r6_template = [{k: a[k] for k in ("key", "count", "preDelay", "interval")}
                   for wave in levels[stage]["waves"] for f in wave["fragments"] for a in f["actions"]
                   if a["actionType"] == "SPAWN" and a["key"] == special]
    return dict(slots=counts, differences=list(changes.values()), mismatched_groups=len(bad_packs),
                halves=halves, r6_special_template=r6_template)


def enemy_traits(handbook):
    w = game().catalog.waves
    stripped = copy(w)
    stripped.enemies_raw = dict(w.enemies_raw)
    keys, unchanged = [], []
    used = {a["enemy"] for groups in w.groups_by_round.values() for _, acts, _ in groups for a in acts}
    for key, d in w.enemies_raw.items():
        traits = d.get("traits") or {}
        if not (set(traits) - {"invisible"}):
            continue
        keys.append(key)
        stripped.enemies_raw[key] = dict(d, traits={"invisible": traits.get("invisible", False)})
        if all(w._build_enemy(key, r, r >= 14) == stripped._build_enemy(key, r, r >= 14)
               for r in range(1, 16)):
            unchanged.append(key)
    examples = ("enemy_9011_acrefr", "enemy_9040_accrit", "enemy_9010_acpupp", "enemy_9013_acstmk")
    return dict(total=len(w.enemies_raw), with_extra_traits=len(keys), unchanged=len(unchanged),
                unchanged_in_wave_actions=len(used.intersection(unchanged)),
                changed=sorted(set(keys) - set(unchanged)),
                examples={k: dict(name=handbook[k]["name"], handbook_entries=len(handbook[k]["abilityList"]),
                                  local_traits=sorted(w.enemies_raw[k].get("traits", {})),
                                  used=k in used, unchanged=(k in unchanged if k in keys else None))
                          for k in examples})


def probes(v, names):
    out = {}
    by_id = {k: names[d["trapId"]] for k, d in v["trapShopChessDatas"].items()}
    recipes, wrong_elites = {}, []
    for k, n in by_id.items():
        item = v["trapChessDataDict"][k]
        if item["canFuse"] and k < item["fuseWith"]:
            other = by_id[item["fuseWith"]]
            e = game()
            for part in (n, other):
                e._acquire_equipment(e.catalog.equipments[part])
            recipes[f"{n}+{other}"] = dict(expected=by_id[item["fuseResult"]],
                                          actual=[i.spec.name for i in e.equip_bag])
        if not item["upgradeChessId"]:
            e = game()
            for _ in range(2):
                e._acquire_equipment(e.catalog.equipments[n])
            if any(i.elite and i.spec.name == n for i in e.equip_bag):
                wrong_elites.append(n)
    out["recipes"] = recipes
    out["unlisted_elites"] = wrong_elites
    out["unlisted_elites_available_in_shop"] = sorted(
        {item.name for tier in range(1, 7) for item in e.catalog.shop_equip_pool(tier)}.intersection(wrong_elites)
    )
    ref_stats = json.loads((RL / "data/operator_profiles.json").read_text("utf-8"))["operators"]["折光"]
    out["panel_probe"] = {}
    for elite, state in ((False, "normal"), (True, "elite")):
        e = game()
        e.board = [env.UnitInst(spec=e.catalog.operators["折光"], elite=elite)]
        spec = e._build_buffed_combat_units()[0]
        out["panel_probe"][state] = dict(
            profile=[ref_stats[state + "Stats"][k] for k in ("atk", "hp", "def")],
            simulation=[round(x, 3) for x in (spec.atk, spec.hp, spec.defense)],
        )
    out["items"] = {}
    for n in ("人事部记录", "定期存折", "投机骰子", "信标", "随身身份牌"):
        e = game()
        e.board = [env.UnitInst(spec=e.catalog.operators["折光"])]
        before = [c.name for c in e.shop]
        gold = e.money
        e._acquire_equipment(e.catalog.equipments[n])
        if e.action_mask()[env.ACT_EQUIP_DPS]:
            e.step(env.ACT_EQUIP_DPS)
        out["items"][n] = dict(gold_delta=e.money - gold, layers={k: s for k, s in e.layers.items() if s},
                               free=e.free_refreshes, shop_changed=before != [c.name for c in e.shop],
                               strategy=e.strategy_id, board=[u.spec.name for u in e.board],
                               worn=[i.spec.name for u in e.board for i in u.equips])
    e = game()
    e.step(env.ACT_FREEZE)
    out["can_unfreeze"] = bool(e.action_mask()[env.ACT_FREEZE])
    e = game()
    e._add_operator(e.catalog.operators["奥斯塔"])
    before = e.free_refreshes
    e.step(env.ACT_END_BALANCED)
    while e.in_placement_phase:
        e.step(int(e.action_mask().nonzero()[0][0]))
    out["aosta_free_refresh"] = [before, e.free_refreshes]
    e = game()
    e.board = [env.UnitInst(spec=e.catalog.operators[n]) for n in ("折桠", "乌啾", "维伊")]
    before = e.layers["乌萨斯"]
    e.step(env.ACT_END_BALANCED)
    out["ursus"] = dict(in_placement=e.in_placement_phase, enemies=e.current_preview.enemy_count,
                        projected=e._pre_combat_ctx["temp_ursus_pool"], permanent_delta=e.layers["乌萨斯"] - before)
    for lock in (False, True):
        e = game(seed=78, stack_boss_reward=lock, negative_hp_penalty=lock, r14_primary_clear=True)
        first_death = None
        while not e.done:
            prev_round = e.round_num
            _, _, _, _, info = e.step(env.ACT_END_BALANCED)
            if first_death is None and e.virtual_hp <= 0:
                first_death = dict(round=prev_round, hp=e.hp, virtual_hp=e.virtual_hp)
        out["empty_locked" if lock else "empty_normal"] = dict(
            first_death=first_death, last_round=e.round_num, cleared=bool(info["cleared"]))
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path(tempfile.gettempdir()) / ("regulation-" + REF[:8]))
    parser.add_argument("--download", action="store_true", help="Fetch missing public JSON files at the pinned commit")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    v, general, names, levels, handbook = snapshot(args.cache, args.download)
    result = dict(ref=REF, static=static_checks(v, names), probes=probes(v, names), enemies=enemy_traits(handbook),
                  normal_packs=normal_packs(v, general, levels, handbook),
                  modes={m: wave_checks(m, v, general, levels) for m in (SOLO, MULTI)})
    text = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    else:
        print(text, end="")
