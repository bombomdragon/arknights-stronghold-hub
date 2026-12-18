"""Reconstruct ordinary wave counts with two pinned snapshots, without editing game data.

This is a hypothesis about count generation, not the game server's implementation.
Use the historical snapshot as a positive control against the bundled table.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from functools import lru_cache
import json
from pathlib import Path
import tempfile

from audit import HERE, REF, SOLO, cs, game, read_pinned

EARLY = "6f63c14e27b847ef74b53b00fe51fc322b3cd7ff"
STATS = {"maxHp": "hp", "atk": "atk", "def": "def", "magicResistance": "res", "moveSpeed": "speed"}


class Tables:
    def __init__(self, cache, download, early):
        manifest = json.loads((HERE / "wave-sha256.json").read_text("utf-8"))
        pins = manifest["early"] if early else {
            **json.loads((HERE / "sha256.json").read_text("utf-8")), **manifest["current"]}
        self.ref = EARLY if early else REF
        folder = cache / "early" if early else cache

        def read(rel):
            return read_pinned(folder, download, rel, pins[rel], self.ref)

        a = read("excel/activity_table.json")
        self.version = a["activity"]["AUTOCHESS"]["act3autochess"]["V3_1" if early else "V3_1_1"]
        self.constants = a["autoChessData"]["constData"]
        self.attributes = a["autoChessData"]["randomEnemyAttributeDict"]
        self.packs = self.version["specialEnemyInfoDict"]
        self.db = {x["Key"]: x["Value"] for x in read("levels/enemydata/enemy_database.json")["enemies"]}
        overrides = read("levels/" + self.constants["enemyDataLevelId"].lower() + ".json")["enemyDbRefs"]
        self.overrides = {x["id"]: x["overwrittenData"] for x in overrides}
        self.levels = {}
        for rnd in range(1, 14):
            stage = self.version["battleDataDict"][SOLO][str(rnd)][0]
            self.levels[rnd] = read("levels/" + stage["levelId"].lower() + ".json")
        self.slots = {self.constants["templateEnemy" + kind + fly]: letter + suffix
                      for kind, letter in zip(("Normal", "Elite", "Special"), "NES")
                      for fly, suffix in (("", ""), ("Fly", "F"))}

    @lru_cache(None)
    def stats(self, key, override):
        level = self.attributes[key]["level"]
        parts = [x["enemyData"] for x in self.db[key] if x["level"] <= level]
        if override and self.overrides.get(key):
            parts.append(self.overrides[key])
        return {k: v["m_value"] for x in parts for k, v in (x.get("attributes") or {}).items()
                if k in STATS and v.get("m_defined")}

    @lru_cache(None)
    def budget(self, key, override):
        x = self.stats(key, override)
        const = self.constants
        value = (x["maxHp"] * const["enemyMaxHpFactor"] + x["atk"] * const["enemyAtkFactor"]
                 + x["def"] * const["enemyDefFactor"] + x["magicResistance"] * const["enemyMagicResistanceFactor"])
        return value / self.attributes[key]["enemyBattleEffectivenessFactor"]

    def actions(self, rnd, key, *, override=False, keep=None):
        """Map ground or air placeholders to a pack, using nearest integer (ties to even)."""
        level = self.levels[rnd]
        group = self.packs[key]
        if keep:
            group = keep.packs[key]
        normal, = group["attachedNormalEnemyKeys"]
        elite, = group["attachedEliteEnemyKeys"]
        targets = {"N": normal, "E": elite, "S": key}
        result = {}
        for wave in level["waves"]:
            for frag in wave["fragments"]:
                for act in frag["actions"]:
                    if act["actionType"] != "SPAWN":
                        continue
                    source, count = act["key"], act["count"]
                    slot = self.slots.get(source, "-")
                    enemy = source
                    if slot != "-":
                        if slot.endswith("F") != (group["type"] == "FLY"):
                            continue
                        enemy = targets[slot[0]]
                        ratio = count * self.budget(source, override) / self.budget(enemy, override)
                        count = min(self.constants["maxReplacedEnemyCount"],
                                    max(self.constants["minReplacedEnemyCount"], round(ratio)))
                    row = level["routes"][act["routeIndex"]]["startPosition"]["row"]
                    pos = (slot, "lower" if row == 0 else "upper", act["preDelay"], act["interval"])
                    if pos in result or row not in (0, 3):
                        raise ValueError("Check gate or duplicate action")
                    result[pos] = (enemy, count)
        return result

    def active(self, rnd):
        inactive = self.version["modeDataDict"][SOLO]["inactiveEnemyKey"]
        return {k for k, g in self.packs.items() if k not in inactive and g["randomWeight"] > 0
                and g["isInFirstHalf"] == (rnd <= 7)}


def total(actions):
    return sum(n for _, n in actions.values())


def analyze(early, current):
    waves = game().catalog.waves
    used = {a["enemy"] for r in range(1, 14) for _, acts, _ in waves.groups_by_round[r] for a in acts}
    factors, stat_diffs = {}, {}
    for key in sorted(used):
        before, after = (t.attributes[key]["enemyBattleEffectivenessFactor"] for t in (early, current))
        if before != after:
            factors[key] = [before, after]
        for stat, local in STATS.items():
            raw = waves.enemies_raw[key][local]
            if raw != current.stats(key, False)[stat]:
                raise ValueError(f"Unexpected base mismatch {key} {stat}")
            level_stat = current.stats(key, True)[stat]
            if level_stat != raw:
                stat_diffs.setdefault(key, {"name": waves.enemies_raw[key]["name"]})[stat] = [raw, level_stat]

    changes, profiles, counter = [], {}, Counter()
    for rnd in range(1, 14):
        if any(early.levels[rnd][x] != current.levels[rnd][x] for x in ("waves", "routes")):
            raise ValueError(f"R{rnd} level schedule differs across snapshots")
        raw = {g["key"]: g for g in waves.rounds_raw[str(rnd)]}
        if raw.keys() != early.active(rnd):
            raise ValueError(f"R{rnd} early candidate set differs")
        for key, group in raw.items():
            original = {(a.get("slot", "-"), a["gate"], a["pre"], a["interval"]): (a["enemy"], a["count"])
                        for a in group["acts"]}
            if len(original) != len(group["acts"]) or early.actions(rnd, key) != original:
                raise ValueError(f"R{rnd} historical reconstruction differs for {key}")
            counter["raw_reconstructed"] += 1
            counter["raw_actions"] += len(original)
            if key in cs.V3_1_1_REMOVED_PACK_KEYS:
                continue
            counter["enabled"] += 1
            counter["enabled_template_actions"] += sum(pos[0] != "-" for pos in original)
            values = {"local": original, "current_factors": current.actions(rnd, key, keep=early),
                      "current_pack": current.actions(rnd, key),
                      "with_stage_stats": current.actions(rnd, key, override=True)}
            for label, acts in values.items():
                counter[label + "_changed_counts"] += sum(a[1] != original[pos][1] for pos, a in acts.items())
                counter[label + "_changed_totals"] += int(total(acts) != total(original))
            if any(total(a) != total(original) for a in values.values()):
                changes.append([rnd, key, group["name"], *(total(a) for a in values.values())])
        profiles[rnd] = {}
        for label, override in (("current_pack", False), ("with_stage_stats", True)):
            sizes = [total(current.actions(rnd, key, override=override)) for key in sorted(current.active(rnd))]
            profiles[rnd][label] = sorted(set(sizes))
    mismatches = {k: [] for k in profiles[1]}
    with (HERE / "live-counts.csv").open(encoding="utf-8-sig", newline="") as file:
        for r in csv.DictReader(file):
            if r["sample"] == "普通":
                for label, sizes in profiles[int(r["round"])].items():
                    if int(r["adjusted"]) not in sizes:
                        mismatches[label].append([r["segment"], int(r["round"]), int(r["adjusted"])])
    return dict(early=early.ref, current=current.ref, regular_enemy_count=len(used),
                factors_old_new=factors, local_vs_stage_overrides=stat_diffs, checks=counter,
                columns=["round", "key", "name", "local", "current_factors", "current_pack", "with_stage_stats"],
                changed_totals=changes, counts_after_half_filter=profiles, adjusted_hud_not_reconstructed=mismatches)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path(tempfile.gettempdir()) / ("regulation-" + REF[:8]))
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--changes-csv", type=Path, help="Only packs whose total changes under current_pack.")
    args = parser.parse_args()
    data = analyze(Tables(args.cache, args.download, True), Tables(args.cache, args.download, False))
    print(data["checks"], data["adjusted_hud_not_reconstructed"])
    args.out.write_text("{\n" + ",\n".join(json.dumps(k) + ": " + json.dumps(v, ensure_ascii=False)
                                                  for k, v in data.items()) + "\n}\n", encoding="utf-8")
    if args.changes_csv:
        with args.changes_csv.open("w", encoding="utf-8-sig", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(("回合", "怪组ID", "怪组名称", "本地训练", "仅更新系数", "再更新随从",
                             "推算增减", "另假设先应用关卡属性"))
            for rnd, key, name, old, factors, pack, stage in data["changed_totals"]:
                if old != pack:
                    writer.writerow((rnd, key, name, old, factors, pack, pack - old, stage))
