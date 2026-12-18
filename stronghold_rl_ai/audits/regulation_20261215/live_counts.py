"""Compare reviewed battle counter readings to the actual weighted training groups.

The source log is private and append-only. Only its first 6553 lines, up to
2026-12-15 03:03:46, are used. Ranges and exceptions apply to this snapshot only.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from hashlib import sha256
from os.path import commonprefix
from pathlib import Path
import re
import sys
import tempfile

from audit import REF, RL, SOLO, game, snapshot

PREFIX_HASH = "c0cb717f82dc0580b139bdee2f503823753707d289aa7e0584e304cb2bc479fe"
LOG = RL.parent / "stronghold_maa/debug/agent_live.log"

# Start lines of each reviewed battle block, in round order. Each letter
# identifies a segment of log history, not a verified unique player or session.
SEGMENTS = {
    "A": [76],
    "B": [123, 153, 184, 216, 246, 293, 352, 370, 439, 477, 542, 575, 620],
    "C": [1343, 1373, 1401, 1480, 1553, 1937],
    "D": [1976, 1999],
    "E": [2975, 3010, 3026, 3038, 3184, 3221, 3239],
    "F": [3310, 3363, 3394, 3419, 3486, 3559, 3638, 3708, 3724],
    "G": [3827, 3853, 3899, 3944, 3971, 4029, 4105, 4145, 4219, 4268, 4355, 4426, 4489, 4538],
    "H": [4630, 4663, 4700, 4751, 4819, 4870, 4909, 4981, 5063, 5141, 5249, 5333],
    "I": [5396, 5429, 5492],
    "J": [5631, 5673, 5716, 5771, 5823, 5912, 5975, 6067, 6156, 6234, 6345, 6402, 6529],
}
# A short label for the source line of each selected extra enemy. Missing
# events are unknown. These are sensitivity cases, not verified kill records.
EVENTS = {
    "B": {3: 161, 4: 161, 9: 382, 11: 489},
    "C": {3: 1383, 4: 1383},
    "E": {3: 3015, 4: 3015},
    "G": {3: 3857, 4: 3857, 9: 4156, 11: 4279},
    "H": {3: 4667, 4: 4667, 9: 4994, 11: 5153},
    "I": {3: 5436},
    "J": {3: 5677, 4: 5677, 9: 6076, 11: 6244},
}
# In J the right-hand life counter is fused to the denominator in every
# reading for these rounds. Remove only the manually confirmed stable suffix.
LIFE_SUFFIX = {5716: "28", 5771: "28", 5823: "28", 5912: "28", 5975: "28", 6234: "20"}


def blocks(file):
    lines = file.read_text(encoding="utf-8").splitlines()[:6553]
    if sha256("\n".join(lines).encode()).hexdigest() != PREFIX_HASH:
        raise ValueError("Reviewed log prefix differs. Do not reuse the annotations for a different log.")
    groups = []
    for i, line in enumerate(lines, 1):
        top = re.search(r"顶部横幅=(.*?) \|", line)
        if not top or "/" not in top[1]:
            continue
        if re.search("确认本局信息|选择策略|确定自选编队", top[1]):
            continue
        denom = re.search(r"/(\d+)", top[1])[1]
        if not groups or i > groups[-1][-1][0] + 4:
            groups.append([])
        groups[-1].append((i, denom))
    starts = [g[0][0] for g in groups]
    if starts != [n for seg in SEGMENTS.values() for n in seg]:
        raise ValueError(f"Unexpected battle boundaries: {starts}")
    return lines, dict(zip(starts, groups))


def count_distribution(waves, rnd):
    counts = Counter()
    for weight, acts, boss in waves.groups_by_round[rnd]:
        spawns, preview = waves._build_wave(rnd, acts, boss, 1.)
        if len(spawns) != preview.enemy_count:
            raise ValueError("Wave preview differs from expanded spawns")
        counts[len(spawns)] += weight
    return counts


def observations(file):
    lines, by_start = blocks(file)
    for segment, starts in SEGMENTS.items():
        for rnd, start in enumerate(starts, 1):
            block = by_start[start]
            numbers = [v for _, v in block]
            prefix = commonprefix(numbers)
            if start in LIFE_SUFFIX:
                suffix = LIFE_SUFFIX[start]
                if not prefix.endswith(suffix):
                    raise ValueError(f"Changed life suffix near line {start}")
                prefix = prefix[:-len(suffix)]
            clean = numbers.count(prefix)
            quality = "多帧独立" if clean >= 2 else "单帧独立" if clean else "拆分"
            kind = "极速" if segment == "F" else "首领" if rnd == 14 else "普通"
            if start == 2975:  # /57, /51, /53. No clean frame or known HP suffix.
                quality, kind, total = "不确定", "剔除", None
            else:
                total = int(prefix)
            event = EVENTS.get(segment, {}).get(rnd)
            if event and ("自动选择「" not in lines[event - 1] or event >= start):
                raise ValueError(f"Missing event before line {start}")
            yield dict(segment=segment, round=rnd, sample=kind, time=lines[start-1][1:20],
                       first=start, last=block[-1][0], frames=len(block), clean=clean, quality=quality,
                       suffixes=" ".join(f"{x}({n})" for x, n in Counter(numbers).items()),
                       hud=total, event_line=event, adjusted=total - int(bool(event)) if total else None)


def compare(rows):
    w = game(SOLO).catalog.waves
    if w.groups_by_round != game("mode_single_14").catalog.waves.groups_by_round:
        raise ValueError("Review difficulty mapping before comparing counts.")
    distributions = {r: count_distribution(w, r) for r in range(1, 16)}
    for row in rows:
        if row["sample"] not in ("普通", "首领"):
            continue
        dist = distributions[row["round"]]
        mean = sum(n * wt for n, wt in dist.items()) / sum(dist.values())
        row.update(train_min=min(dist), train_max=max(dist), train_mean=round(mean, 6),
                   hud_supported=int(row["hud"] in dist), adjusted_supported=int(row["adjusted"] in dist))
    return distributions


def client_check(cache):
    v, _, _, levels, _ = snapshot(cache, False)
    b, m = v["battleDataDict"], v["modeDataDict"]
    level14, fast = "mode_single_14", "mode_single_funny"
    if b[level14] != b[SOLO] or m[level14]["inactiveEnemyKey"] != m[SOLO]["inactiveEnemyKey"]:
        raise ValueError("Different client battle tables or exclusions for 14 and 20")
    if len(b[fast]) != 9 or not all(item["bossId"] for item in b[fast]["9"]):
        raise ValueError("Recheck fast mode.")
    if v["bandDataListDict"]["band_amedic"]["totalHp"] != 28:
        raise ValueError("Recheck the denominator / life split in segment J.")
    return {r: levels[b[SOLO][str(r)][0]["levelId"]]["options"]["maxPlayTime"] for r in range(1, 15)}


def total_counts(distributions, first, last):
    """Distribution if all these rounds play out with sample_wave's independent draws."""
    totals = {0: 1.}
    for rnd in range(first, last + 1):
        weights, new = distributions[rnd], Counter()
        scale = sum(weights.values())
        for before, prob in totals.items():
            for count, weight in weights.items():
                new[before + count] += prob * weight / scale
        totals = new
    return totals


def summary(rows, distributions):
    print("Blocks and readings", len(rows), sum(r["frames"] for r in rows))
    normal = [r for r in rows if r["sample"] == "普通"]
    for group in (normal, [r for r in normal if r["clean"] >= 2]):
        print("Ordinary / supported raw / supported adjusted / event rows",
              len(group), *(sum(r[key] for r in group) for key in ("hud_supported", "adjusted_supported")),
              sum(bool(r["event_line"]) for r in group))
    print("Outside training counts", [(r["segment"], r["round"], r["hud"], r["adjusted"]) for r in rows
                                      if r.get("hud_supported") == 0])
    for segment in ("B", "G", "J"):
        current = [r for r in normal if r["segment"] == segment]
        print(segment, "R1-13 raw / adjusted / mean", *(round(sum(r[k] for r in current), 3)
              for k in ("hud", "adjusted", "train_mean")))
    print("R14 training totals", sorted(distributions[14]))
    # The late interval is selected after reviewing the log, not a statistical test.
    for first, last in ((1, 13), (9, 12)):
        totals = total_counts(distributions, first, last)
        threshold = sum(r["adjusted"] for r in normal if r["segment"] == "J" and first <= r["round"] <= last)
        mean = sum(k * prob for k, prob in totals.items())
        tail = sum(prob for k, prob in totals.items() if k >= threshold)
        print(f"R{first}-{last} mean {mean:.3f}, P(total >= {threshold}) {tail:.6%}")

    # Only round selection consumes this stream. Reproduce the fixed 100 seeds,
    # irrespective of how an agent would perform in those encounters.
    samples = []
    for seed in range(90000, 90100):
        e = game(seed=seed)
        samples.append([len(e.current_spawns)] + [
            len(e.catalog.waves.sample_wave(i, e._wave_rng)[0]) for i in range(2, 14)])
    late = [sum(counts[8:12]) for counts in samples]
    print("Fixed seeds R9-12 min / mean / max", min(late), sum(late) / len(late), max(late))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--log", type=Path, default=LOG)
    p.add_argument("--cache", type=Path, default=Path(tempfile.gettempdir()) / ("regulation-" + REF[:8]))
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.resolve() == args.log.resolve():
        sys.exit("Output must differ from the live log.")
    print("Client time limits", client_check(args.cache))
    rows = list(observations(args.log))
    distributions = compare(rows)
    summary(rows, distributions)
    with args.out.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
