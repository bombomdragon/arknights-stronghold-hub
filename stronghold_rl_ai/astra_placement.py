"""Deterministic tactics for the 28 tile actions, with no learned parameters.

Both the live planner and the offline policy use the same unit order, guard
rails, and automatic facings. The only enemy inputs are the public preview
and the static wave catalogue. Combat rolls here are independent of the match.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import random
from typing import Any, Sequence

from env import cap_round_hp_damage
from combat_sim import (
    CombatResult, CombatUnitSpec, EnemySpawn, MapData, PlacedUnit,
    TacticalPlacer, WaveCatalog, WavePreview, can_place_unit_on_tile,
    front_cell_of, simulate_wave_combat,
)

DEFAULT_TRIALS = 72
Cell = tuple[int, int]
Board = tuple[PlacedUnit, ...]


@dataclass(frozen=True)
class RulePlan:
    placed: Board
    trials: int
    reason: str


def _features(p: WavePreview) -> tuple[float, ...]:
    # Use only the seven numeric wave features visible to a V8 policy, with
    # the same saturation. Different late waves can share the same HP cap.
    return (min(1., p.enemy_count / 40), min(1., p.total_hp / 800000),
            min(1., p.avg_def / 1500), min(1., p.avg_res / 80),
            min(1., p.max_atk / 3500), p.ranged_ratio, p.flying_ratio)


@lru_cache(maxsize=64)
def _wave_table(catalog: WaveCatalog, rnd: int):
    choices = []
    for weight, acts, boss in catalog.groups_by_round.get(rnd, ()):
        spawns, preview = catalog._build_wave(rnd, acts, boss, 1.0)
        choices.append((_features(preview), weight, spawns))
    return tuple(choices)


def predict_spawns(catalog: WaveCatalog, rnd: int, preview: WavePreview) -> tuple[EnemySpawn, ...]:
    """Approximate the wave from a public preview without sampling the match."""
    candidates = _wave_table(catalog, rnd)
    if not candidates:
        return ()
    features = _features(preview)
    return min(candidates, key=lambda c: (sum((x - y) ** 2 for x, y in zip(c[0], features)), -c[1]))[2]


@lru_cache(maxsize=64)
def _threats(catalog: WaveCatalog, rnd: int):
    """Representative alternatives for matches without an enemy readout."""
    options = _wave_table(catalog, rnd)
    waves = [w for _, _, w in options if w]
    if not waves:
        return ()
    typical = catalog.forecast_wave(rnd)[0]
    if rnd < 14:
        # A swarm, an elite ranged group and a flying group expose different
        # weaknesses. Prefer a mix of these to scoring only the typical wave.
        dense = max(waves, key=lambda w: sum(s.enemy.hp for s in w) * len(w) ** .5)
        ranged = max(waves, key=lambda w: sum(s.enemy.atk for s in w if s.enemy.attack_range and not s.enemy.flying))
        air = max(waves, key=lambda w: sum(s.enemy.hp for s in w if s.enemy.flying))
        return tuple(dict.fromkeys((typical, dense, ranged, air)))
    # Bosses differ most in survival time, attack range and damage type.
    fast = max(waves, key=lambda w: sum(s.enemy.hp * s.enemy.speed for s in w if s.enemy.is_boss))
    armor = max(waves, key=lambda w: sum(s.enemy.hp * s.enemy.defense for s in w if s.enemy.is_boss))
    ranged = max(waves, key=lambda w: sum(s.enemy.hp * s.enemy.attack_range for s in w if s.enemy.is_boss))
    air = max(waves, key=lambda w: sum(s.enemy.hp for s in w if s.enemy.flying))
    return tuple(dict.fromkeys((typical, armor, ranged, fast, air)))


def _cell(p: PlacedUnit) -> Cell:
    return p.col, p.row


def _distance(a: Cell, b: Cell) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def _score(result: CombatResult, hp: int, rnd: int) -> tuple:
    """Survival and the actual win condition take priority over coverage."""
    dead = cap_round_hp_damage(rnd, result.hp_damage) >= hp
    if result.boss_total:
        cleared = not result.boss_leaks and result.boss_killed == result.boss_total
        damage = 1. - result.boss_hp_remaining / max(1., result.boss_hp_total)
        return (int(cleared and not dead), int(cleared), damage, -result.hp_damage,
                -result.operator_deaths, -result.duration_sec)
    return (not dead, -result.hp_damage, -result.flying_leaks,
            -result.ranged_deaths, -result.operator_deaths, result.killed)


class _Planner:
    def __init__(self, board: MapData, units: Sequence[CombatUnitSpec], fixed: Board,
                 reserved: set[Cell], preview: WavePreview, rnd: int):
        self.board = board
        self.units = tuple(units)
        self.fixed = fixed
        self.reserved = reserved | {_cell(p) for p in fixed}
        self.preview = preview
        self.posture = "boss_push" if preview.is_boss else "blue_turtle"
        self.healing = any(u.is_healer for u in units) or any(p.unit.is_healer for p in fixed)
        self.rng = random.Random(3923 + 101 * rnd)
        self.lanes = [tuple((int(x // 1), int(y // 1)) for x, y in path)
                      for path in (board.lower_route, board.upper_route)]
        if rnd <= 3 or preview.is_boss:
            self.lanes = self.lanes[:1]
        self.path = frozenset(cell for lane in self.lanes for cell in lane)
        # A bend that many units can reach is preferable to the far end of a
        # straight line. Re-evaluate this for each proposed point of contact.
        self.anchors = sorted(
            (c for c in self.path if c in board.tiles and board.tiles[c].on_route),
            key=lambda c: (
                -sum(c in route for route in self.lanes),
                -sum(1 for x in board.tiles if _distance(c, x) <= 1),
                abs(board.tiles[c].dist_to_blue - 3.5), c),
        )

        if preview.is_boss:
            # Try contact points at the exit, at turns and further up the lane.
            lane = [c for c in reversed(self.lanes[0]) if c in self.anchors]
            selected = [lane[i] for i in (2, 4, 1, 6, 3, 0, 7, 5) if i < len(lane)]
            self.anchors = list(dict.fromkeys(selected + self.anchors))

    def _available(self, unit: CombatUnitSpec, taken: set[Cell]) -> list[Cell]:
        tiles = self.board.tiles
        legal = [c for c, t in tiles.items() if c not in taken and can_place_unit_on_tile(unit, t)]
        if not unit.is_melee:
            legal = [c for c in legal if not tiles[c].on_route] or legal
        elif unit.is_defender or unit.block >= 3:
            legal = [c for c in legal if tiles[c].on_route] or legal
        if not self.healing and unit.regen_flat < 50:
            legal = [c for c in legal if tiles[c].special_terrain != "infection"] or legal
        if self.posture == "blue_turtle":
            legal = [c for c in legal if c[0] < 5 or tiles[c].dist_to_blue < 6] or legal
        return legal

    def _at(self, unit: CombatUnitSpec, c: Cell, placed: list[PlacedUnit]) -> PlacedUnit:
        p = TacticalPlacer.place_unit_at_cell(self.board, unit, *c, placed, has_flying=self.preview.has_flying)
        assert p is not None
        return p

    def _value(self, p: PlacedUnit, placed: list[PlacedUnit], anchor: Cell, variant: int) -> float:
        c, u, cells = _cell(p), p.unit, p.attack_cells
        tile = self.board.tiles[c]
        route = cells & self.path
        occupied = {_cell(a) for a in placed}
        blockers = {_cell(a) for a in placed if a.unit.block and self.board.tiles[_cell(a)].on_route}
        score = {"hide": 11., "speedup": 10., "infection": 11. if self.healing else -9.,
                 "mire": -15.}.get(tile.special_terrain, 0.)
        if u.is_healer and not u.incantation_medic:
            score += 18 * len(blockers & cells) + 6 * len(cells & occupied) + 12 * (anchor in cells)
            if u.front_ally_sp_on_skill and front_cell_of(*c, p.facing) in occupied:
                score += 10
        else:
            score += 4 * len(route) + 7 * len(blockers & cells)
            score += (36 if self.preview.is_boss else 17) * (anchor in cells)
            if u.skill_range_offsets:
                score += 1.5 * len(p.skill_attack_cells & self.path) + 6 * (anchor in p.skill_attack_cells)
            if self.preview.has_flying and (u.anti_air or u.skill_anti_air):
                score += 8 * len(cells & self.board.fly_cell_set)
            if u.is_melee and u.block:
                if not blockers:
                    score += 80 * (c == anchor)
                if tile.on_route and c in self.path:
                    score += 14 if not blockers or u.is_defender or u.ursus_block_arts_ratio else 5
                    score += sum(20 for lane in self.lanes if c in lane and not blockers.intersection(lane))
                    if tile.dist_to_blue > self.board.tiles[anchor].dist_to_blue and blockers:
                        score -= 55 if self.preview.is_boss else 12
                score -= 4 * _distance(c, anchor)
        if u.skillful_aura_aspd or u.victoria_share_dur:
            score += 4 * sum(_distance(c, a) <= 1 or (max(abs(c[0] - a[0]), abs(c[1] - a[1])) == 1
                               and bool(u.skillful_aura_wide or u.victoria_share_dur)) for a in occupied)
        if not u.is_melee:
            score += 8 * tile.is_high
            if self.preview.ranged_ratio > 0 and tile.special_terrain != "hide":
                score -= 10 * max(0, c[0] - anchor[0])
        for a in placed:
            if a.unit.is_aegir and front_cell_of(a.col, a.row, a.facing) == c:
                score -= 75 if u.is_healer or not u.is_melee else 7
            if u.is_aegir and front_cell_of(*c, p.facing) == _cell(a):
                score -= 75 if a.unit.is_healer or not a.unit.is_melee else 7
        if variant:
            score += self.rng.uniform(-5, 5)
        return score

    def build(self, variant: int = 0, targets: Sequence[Cell] = ()) -> Board:
        placed = list(self.fixed)
        taken = self.reserved.copy()
        anchor = self.anchors[variant % len(self.anchors)] if self.anchors else next(iter(self.board.tiles))
        for i, u in enumerate(self.units):
            available = self._available(u, taken)
            if not available:
                continue
            if i < len(targets) and targets[i] in available:
                c = targets[i]
            else:
                candidates = (self._at(u, c, placed) for c in available)
                c = _cell(max(candidates, key=lambda p: self._value(p, placed, anchor, variant)))
            # Mirror the simulator's automatic facing and its fallback when
            # several guards conflict. Reserved live cells must stay empty.
            p = TacticalPlacer.sanitize_and_place_unit(
                self.board, u, *c, placed, posture=self.posture,
                has_flying=self.preview.has_flying, has_healer=self.healing)
            if p is None or _cell(p) in taken:
                p = self._at(u, c, placed)
            placed.append(p)
            taken.add(_cell(p))
        return tuple(placed)

    def alter(self, base: Board) -> Board:
        free = base[len(self.fixed):]
        cells = list(map(_cell, free))
        if not cells:
            return base
        i = self.rng.randrange(len(cells))
        candidates = self._available(free[i].unit, self.reserved | (set(cells) - {cells[i]}))
        partners = [j for j, p in enumerate(free) if i != j and p.unit.is_melee == free[i].unit.is_melee
                    and can_place_unit_on_tile(free[i].unit, self.board.tiles[cells[j]])
                    and can_place_unit_on_tile(p.unit, self.board.tiles[cells[i]])]
        if partners and self.rng.random() < .4:
            j = self.rng.choice(partners)
            cells[i], cells[j] = cells[j], cells[i]
        elif len(candidates) > 1:
            if cells[i] in candidates:
                candidates.remove(cells[i])
            cells[i] = self.rng.choice(candidates)
        return self.build(targets=cells)


def plan_placement(
    board: MapData, units: Sequence[CombatUnitSpec], preview: WavePreview, rnd: int,
    *, catalog: WaveCatalog, combat_kwargs: dict[str, Any], hp: int,
    fixed: Board = (), reserved: set[Cell] | None = None, trials: int = DEFAULT_TRIALS,
    uncertain: bool = False,
) -> RulePlan:
    """Plan the remaining units in placement order, preserving fixed positions.

    trials caps actual combat simulations, including the initial formation.
    A zero budget runs just the deterministic terrain and coverage heuristic.
    For an unknown enemy, compare a fixed panel of plausible waves per board.
    """
    if not units or not board.tiles:
        return RulePlan(fixed, 0, "保留已锁定位置")
    planner = _Planner(board, units, fixed, reserved or set(), preview, rnd)
    best = planner.build()
    reason = "下路集火" if len(planner.lanes) == 1 else "双路协防"
    if trials <= 0 or len(best) == len(fixed):
        return RulePlan(best, 0, reason)
    if uncertain:
        budget = trials if preview.is_boss else min(trials, 36 if rnd >= 11 else (24 if rnd >= 4 else 12))
        scenarios = _threats(catalog, rnd)[:budget]
    else:
        budget = trials if preview.is_boss else min(trials, 32 if rnd >= 11 else (14 if rnd >= 5 else 7))
        scenarios = (predict_spawns(catalog, rnd, preview),)
    if not scenarios or not scenarios[0]:
        return RulePlan(best, 0, reason)
    if len(scenarios) > 1:
        reason += f"，兼顾 {len(scenarios)} 种敌情"
    kwargs = dict(combat_kwargs)
    best_score = None
    seen = set()
    attempts = used = 0
    pool: list[tuple[tuple, Board]] = []
    seeds = 7 if preview.is_boss else 4
    while used + len(scenarios) <= budget and attempts < 3 * budget:
        if attempts == 0:
            proposal = best
        elif attempts <= seeds:
            proposal = planner.build(variant=attempts)
        elif attempts <= seeds + 2 and not (fixed or reserved):
            posture = "blue_turtle" if attempts == seeds + 1 else "boss_push"
            baseline = TacticalPlacer.place(board, list(units), posture=posture, has_flying=preview.has_flying)
            cells = {id(p.unit): _cell(p) for p in baseline.placed}
            proposal = planner.build(targets=[cells.get(id(u), (-1, -1)) for u in units])
        else:
            # Occasionally explore a runner-up, or change two slots together,
            # to escape a local optimum that cannot improve in one move.
            base = planner.rng.choice(pool)[1] if pool and attempts % 4 == 3 else best
            proposal = planner.alter(base)
            if attempts % 6 == 0:
                proposal = planner.alter(proposal)
        attempts += 1
        signature = tuple(map(_cell, proposal))
        if signature in seen or len(proposal) < len(best):
            continue
        seen.add(signature)
        kwargs["rng_seed"] = 1021 + rnd * 59
        outcomes = [_score(simulate_wave_combat(board, proposal, wave, **kwargs), hp, rnd)
                    for wave in scenarios]
        used += len(outcomes)
        if preview.is_boss and not uncertain and outcomes[0][0]:
            # Recheck boss kills with independent rolls. A kill found on
            # the final trial cannot displace an already confirmed clear.
            for offset in (7919, 17351):
                if used >= budget:
                    break
                kwargs["rng_seed"] += offset
                check = simulate_wave_combat(board, proposal, scenarios[0], **kwargs)
                used += 1
                outcomes.append(_score(check, hp, rnd))
                if not outcomes[-1][0]:
                    break
            if len(outcomes) == 1:
                outcomes[0] = (.5, .5, *outcomes[0][2:])
        score = tuple(sum(v) / len(outcomes) for v in zip(*outcomes))
        pool.append((score, proposal))
        pool.sort(key=lambda candidate: candidate[0], reverse=True)
        del pool[4:]
        if best_score is None or score > best_score:
            best_score, best = score, proposal
            if (preview.is_boss and score[0] == 1 and score[3] == 0) or (
                not preview.is_boss and score[1] == 0
            ):
                break
    return RulePlan(best, used, reason)
