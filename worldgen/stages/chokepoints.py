"""Settlements that exist because the traffic has to come through them.

The tier below the market, and the only one the organic model has room for. Markets are
sited by what a countryside can send them; nothing below that scale earns a glyph on
economic grounds, because the peasantry is already in the arithmetic as a productive
surface rather than as a list of hamlets. What does earn one is a place where the road has
no choice — a bridgehead, or a saddle the ground either side forbids going round. Oxford,
Cambridge, Frankfurt, Innsbruck: every one of them is named for its crossing.

That is why this runs *after* the roads rather than before. A chokepoint is not a good
site that happens to have traffic; it is a bad site that has traffic anyway, and only the
built network can say which crossings carry any. It also means these settlements perturb
nothing: they are on the road by construction, so no route has to be recut around them.

Two kinds, and on this terrain they are wildly unequal.

**Bridgeheads** are common, because a road crosses water constantly.

**Passes** are rare, and that is the model working rather than failing. Roads price ascent
— `slope_edge_cost` charges every metre of climb — so a router offered a way round a ridge
takes it. A pass settlement therefore appears only where the ground leaves no way round,
which on 1500 m of relief is a couple of places on a map and on flat country is none.
"""

from typing import Any

from ..core.hex import (
    SOIL_RANK,
    HexCoord,
    Settlement,
    SettlementRole,
    SettlementTier,
    SoilQuality,
)
from ..core.hex_grid import distance, hex_range, neighbors, side_hexes
from ..core.pipeline import GeneratorStage
from ..core.world_state import ROAD_TIER_RANK, RoadTier, WorldState, road_edge_key
from . import wayside
from .city_town import _assign_role
from .habitability import actual_food
from .haulage import allocate_catchments, gather, settleable, usable_fraction
from .resources import ResourceStage, reachability
from .riverside import river_index

PASS = "pass"  # noqa: S105
BRIDGE = "bridge"

# What a village the road tolls have made is called, by the toll that pays it most.
_TOLL_ROLE = {
    wayside.BRIDGE: SettlementRole.BRIDGE,
    wayside.PASS: SettlementRole.PASS,
    wayside.DESERT: SettlementRole.CARAVANSARY,
}
# Villages `ResourceStage` founded for a trade of their own, which a toll does not rename.
_RESOURCE_ROLES = (SettlementRole.MINING, SettlementRole.LUMBER)


def saddle_relief_m(coord, hexes) -> float:
    """How far the ground rises either side of a saddle, in metres. 0.0 if not a saddle.

    A saddle is the shape of a pass: low ground on two sides of you and high ground on the
    other two. On a hex grid that reads directly off the ring — walk the six neighbours in
    order and count the runs of ground standing above you. One run is a hillside, none is
    a summit or a pit, and two or more is a col.

    The figure returned is the *lesser* of the two flanks, because a pass is only as walled
    as its weaker side: if one flank is a cliff and the other a gentle rise, you walk over
    the rise and the saddle is not a chokepoint at all. And a flank, in turn, is only as
    walled as its *lowest* hex — a run of [500, 40] is crossed at the 40, whatever stands
    beside it. Scoring a flank by its highest hex called a wall with a gap in it a wall,
    which is how a hillside with one proud outcrop could read as impassable ground.
    """
    hx = hexes[coord]
    ring = [hexes.get(n) for n in neighbors(coord)]
    if any(n is None for n in ring):
        return 0.0  # the map edge; there is no ring to walk
    high = [n.elevation > hx.elevation for n in ring]
    if all(high) or not any(high):
        return 0.0
    start = next(i for i in range(6) if high[i] and not high[i - 1])
    runs: list[list[float]] = []
    current: list[float] = []
    for step in range(6):
        i = (start + step) % 6
        if high[i]:
            current.append(ring[i].elevation)
        elif current:
            runs.append(current)
            current = []
    if current:
        runs.append(current)
    if len(runs) < 2:
        return 0.0
    return min(min(run) for run in runs) - hx.elevation


def is_pass(coord, hexes, cfg) -> bool:
    """A saddle walled by ground a cart cannot cross.

    The threshold is `terrain_steep_gradient_m` rather than a setting of its own, and
    deliberately: a hex is 1 km across, so that figure is already the gradient at which
    this map calls ground STEEP — "pack animals, terraces, no wheels". Ground the flanks
    of a saddle rise at least that fast is ground a road will not climb, which is the
    entire content of the claim that the traffic must come through here. A separate knob
    could only ever disagree with the terrain bands about what counts as impassable.
    """
    return saddle_relief_m(coord, hexes) >= cfg.terrain_steep_gradient_m


def residual_surplus(hexes, cfg) -> dict[HexCoord, float]:
    """The marketable surplus the markets did not take.

    `gather` weights every hex by `usable_fraction` of the distance to its market, which
    falls to exactly zero at `market_day_radius` — so the fraction a market left behind is
    the complement of that, and ground outside every catchment was never drawn on at all.
    Reading it back this way is what stops the tier below double-counting the tier above:
    a village on a market's doorstep finds nothing left and is not founded, without any
    rule saying villages may not stand near markets.
    """
    out = {}
    for coord, hx in hexes.items():
        surplus = actual_food(hx, cfg) * cfg.marketable_surplus_fraction
        if surplus <= 0.0:
            continue
        if hx.territory is not None:
            surplus *= 1.0 - usable_fraction(hx.territory_cost, cfg.market_day_radius)
        if surplus > 0.0:
            out[coord] = surplus
    return out


class ChokepointStage(GeneratorStage):
    """Founds the village tier on bridgeheads and passes that carry real traffic."""

    def run(self, state: WorldState) -> WorldState:
        hexes = state.hexes
        cfg = self.config

        for coord in hexes:
            if is_pass(coord, hexes, cfg):
                hexes[coord].tags.add(PASS)

        self._villages(state, cfg)
        # Then the places that live on the road traffic rather than on fields: tolls at the
        # bridges, passes and desert crossings, and the crossroads. After the villages, so a
        # bridge village collects its bridge's toll; from the journeys the roads were built
        # for, so nothing here re-routes a road.
        if cfg.toll_per_journey > 0.0 and state.journeys:
            self._wayside(state, cfg)
        return state

    def _villages(self, state, cfg) -> None:
        """The bridgehead and pass villages, each on the fields it can work."""
        hexes = state.hexes
        candidates = self._candidates(state, cfg)
        if not candidates:
            return

        residual = residual_surplus(hexes, cfg)
        seats = self._plant(candidates, residual, state, cfg)
        if not seats:
            return

        # Twice, so the floor is applied to the figure it names rather than to an estimate
        # of it. Planting has to score on hex distance — the exclusive partition does not
        # exist until the seats do — but what decides whether a place is a village is the
        # draw off its real catchment, and the two differ by however rough the ground is.
        # The second pass re-partitions among the survivors, so a village is not left
        # holding the smaller catchment it had while a rejected neighbour was still in.
        draw = self._draw(hexes, seats, residual, cfg, river_index(state, cfg))
        seats = [s for s in seats if draw.get(s, 0.0) >= cfg.chokepoint_min_draw]
        if not seats:
            return
        draw = self._draw(hexes, seats, residual, cfg, river_index(state, cfg))

        state.settlements.extend(self._found(seats, draw, hexes, cfg, river_index(state, cfg)))

    # -- the road traffic ------------------------------------------------------

    def _wayside(self, state, cfg) -> None:  # noqa: C901
        """Tolls on the road journeys, and the towns they and the crossroads found (#142).

        Every journey crossing a toll point pays `toll_per_journey` food — `people_per_food`
        times that in people — to the settlement within `toll_radius` of it, half off each
        of the journey's two ends; neither end pays itself. Tolls nobody collected found a
        bridge town, a pass town or a caravansary where they bring `toll_min_draw` food
        (`ResourceStage.found_on_tolls`). Then the crossroads, best first, on what is left.
        """
        hexes = state.hexes
        rivers = river_index(state, cfg)
        per = cfg.toll_per_journey * cfg.people_per_food  # people a journey's toll keeps
        sites = wayside.toll_sites(state, cfg, rivers, lambda c: PASS in hexes[c].tags)
        by_coord = {s.coord: s for s in state.settlements}
        # A journey from gate to gate pays from outside: new people to whoever collects
        # it, not people moved off a settlement. A town's trade with a gate is the town's.
        offmap = {g.coord for g in state.gates}
        left = _offmap_left(state)
        paying = _offmap_paying(left, sites, offmap, per)
        imported = 0.0
        delta: dict[HexCoord, float] = {}
        tolls: list[list[Any]] = []
        collected: dict[tuple[HexCoord, str, HexCoord], float] = {}
        unpaid: list[list[Any]] = []
        for (site, kind), pairs in sorted(sites.items()):
            near = [(distance(site, c), c) for c in hex_range(site, cfg.toll_radius)]
            near = [x for x in near if x[1] in by_coord]
            holder = min(near)[1] if near else None
            for (a, b), n in sorted(pairs.items()):
                if holder in (a, b):
                    continue
                n *= paying.get((a, b), 1.0)  # noqa: PLW2901
                cut = n * per
                if (a, b) in left:
                    left[(a, b)] -= cut
                if holder is None:
                    for seat in _payers(a, b, offmap):
                        unpaid.append([*site, *seat, n * cfg.toll_per_journey / 2, cut / 2, kind])  # noqa: PERF401
                    continue
                delta[holder] = delta.get(holder, 0.0) + cut
                for end in _payers(a, b, offmap):
                    if end in offmap:
                        imported += cut / 2
                    else:
                        delta[end] = delta.get(end, 0.0) - cut / 2
                key = (site, kind, holder)
                collected[key] = collected.get(key, 0.0) + n
        _apply(delta, by_coord)
        if imported:
            md = state.metadata
            md["offmap_imports"] = md.get("offmap_imports", 0.0) + imported
        income: dict[HexCoord, dict[str, float]] = {}
        for (site, kind, holder), n in sorted(collected.items()):
            tolls.append(
                [*site, kind, *holder, round(n * cfg.toll_per_journey, 3), round(n * per, 3)]
            )
            income.setdefault(holder, {})
            income[holder][kind] = income[holder].get(kind, 0.0) + n * per
        if tolls:
            state.metadata["road_tolls"] = tolls
        # A village the traffic has made more of a toll station than a farm is named for what
        # pays it, and is a town once it is `port_min_population`, as a founded one would be.
        for coord, kinds in sorted(income.items()):
            s = by_coord[coord]
            if s.tier is not SettlementTier.VILLAGE or s.role in _RESOURCE_ROLES:
                continue
            if sum(kinds.values()) * 2 >= s.population:
                s.role = _TOLL_ROLE[max(sorted(kinds), key=lambda k: kinds[k])]
                if s.role is SettlementRole.BRIDGE and hexes[coord].soil is SoilQuality.UNUSABLE:
                    s.role = SettlementRole.CARAVANSARY
            if s.population >= cfg.port_min_population:
                s.tier = SettlementTier.TOWN

        founder = ResourceStage(cfg, self.rng)
        reachable = reachability(hexes, cfg)
        if unpaid and cfg.toll_min_draw > 0.0:
            founder.found_on_tolls(
                state, unpaid, reachable, cfg.toll_min_draw * cfg.people_per_food
            )

        # The crossroads: discs of `toll_radius` that no settlement's overlaps, so a
        # crossroads town is never a town's own junction and never two towns' share of one.
        if cfg.crossroads_min_draw <= 0.0:
            return
        for score, site, pairs in wayside.crossroads(state, cfg):
            if score < cfg.crossroads_min_draw:
                break
            if any(
                c in hexes and hexes[c].settlement is not None
                for c in hex_range(site, 2 * cfg.toll_radius)
            ):
                continue
            # A journey from gate to gate pays the crossroads out of what its cargo has
            # left after the tolls above and any crossroads before, and scores only that.
            paid = {pair: _capped(pair, n, left, offmap, per) for pair, n in pairs.items()}
            total = sum(pairs.values())
            if total <= 0.0 or score * sum(paid.values()) / total < cfg.crossroads_min_draw:
                continue
            rows = [
                [*site, *seat, m * cfg.toll_per_journey / 2, m * per / 2, wayside.CROSSROADS]
                for (a, b), m in sorted(paid.items())
                for seat in _payers(a, b, offmap)
            ]
            for pair, m in paid.items():
                if pair in left:
                    left[pair] -= m * per
            founder.found_on_tolls(state, rows, reachable, 0.0)

    @staticmethod
    def _draw(hexes, seats, residual, cfg, rivers) -> dict[HexCoord, float]:
        """What each seat can actually fetch off its own fields."""
        owner, cost = allocate_catchments(hexes, seats, cfg.rural_field_radius, cfg, rivers)
        return gather(residual, owner, cost, cfg.rural_field_radius)

    # -- what may be one -------------------------------------------------------

    def _candidates(self, state, cfg) -> list[HexCoord]:
        """Ground that holds a chokepoint *and* carries traffic over it.

        Both halves are needed. A bridge on a farm track is a plank, not a town; and a
        busy road crossing open country is passing through nowhere in particular.

        And the road has to be part of the network that joins settlements to each other.
        `road_tier` alone cannot say that, because the tiers are percentile cuts — a fixed
        *share* of edges is secondary however little uses them — so a short spur can hold a
        secondary road on no traffic at all. `prune_orphan_roads` keeps such a spur where it
        lands a sea leg, since a road to a harbour is a road to somewhere; but a settlement
        founded on one is a landing place, not a chokepoint, and it would be cut off from
        every other settlement by land while sharing their ground.
        """
        hexes = state.hexes
        floor = ROAD_TIER_RANK[RoadTier(cfg.chokepoint_min_road_tier)]
        carries = set()
        for (a, b), edge in state.road_edges.items():
            if ROAD_TIER_RANK[edge.tier] >= floor:
                carries.add(a)
                carries.add(b)
        carries &= self._through_network(state)

        # A bridge only holds anything if a road actually goes over it. `CrossingStage`
        # tags its bridges before any road exists — they are candidate sites, and most of
        # them are never built at. A river runs along a hexside, so a road goes over a
        # bridge exactly when it steps between the two hexes either side of a bridged side,
        # and both of those are bridgeheads: the town stands at one end or the other.
        # Without this test the tier founded villages beside phantom crossings — on one
        # 96x96 fixture, six of seven stood at bridges no road touched.
        #
        # Of the two ends, the town grows on the one with the farmland: a bridge over a
        # desert river has its village on the irrigated bank, not on the sand opposite.
        # Both ends count where the ground is as good on either.
        #
        # Neither counts where it is unusable. A village here lives on its fields, and ground
        # that feeds nobody has none — so a bridge between two banks of sand founds nothing
        # in this tier. A settlement that lives on the traffic instead is founded earlier,
        # by `ResourceStage`, on the toll the bridge collects: a caravansary where the bank
        # is unusable, and only where the toll clears `toll_min_draw` (tech-debt #142).
        bridgeheads = set()  # type: ignore[var-annotated]
        for side, rs in state.river_sides.items():
            ends = [
                h
                for h in side_hexes(side)
                if h in hexes and hexes[h].soil is not SoilQuality.UNUSABLE
            ]
            if not ends:
                continue
            if BRIDGE in rs.tags and road_edge_key(*side_hexes(side)) in state.road_edges:
                rank = {h: SOIL_RANK.get(hexes[h].soil, 0) for h in ends}
                bridgeheads.update(h for h in ends if rank[h] == max(rank.values()))

        occupied = {s.coord for s in state.settlements}
        held = set()
        for coord in carries:
            hx = hexes.get(coord)
            if hx is None:
                continue
            if PASS in hx.tags or coord in bridgeheads:
                held.add(coord)

        return sorted(held & settleable(hexes, cfg) - occupied)

    @staticmethod
    def _through_network(state) -> set[HexCoord]:
        """Road hexes on a component that already joins settlements to each other.

        A component holding fewer than two settlements carries no journey between them,
        whatever tier its edges came out at.
        """
        adj: dict[HexCoord, set[HexCoord]] = {}
        for a, b in state.road_edges:
            adj.setdefault(a, set()).add(b)
            adj.setdefault(b, set()).add(a)

        seats = {s.coord for s in state.settlements}
        through: set[HexCoord] = set()
        seen: set[HexCoord] = set()
        for start in adj:
            if start in seen:
                continue
            stack, comp = [start], set()
            while stack:
                c = stack.pop()
                if c in comp:
                    continue
                comp.add(c)
                stack.extend(adj[c] - comp)
            seen |= comp
            if len(comp & seats) >= 2:
                through |= comp
        return through

    # -- planting --------------------------------------------------------------

    def _plant(self, candidates, residual, state, cfg) -> list[HexCoord]:
        """Greedy over what is left, claiming a village's fields outright as it goes.

        A hard claim rather than the decaying share markets use, because the two are
        answering different questions. Markets compete for the same countryside, so each
        may take only a share and the rest supports the next one along; that is what makes
        market spacing follow the land. The fields around a village are not shared with
        anybody — they are walked out to and back from daily — so what one takes, the next
        does not get. There are only a few dozen candidates, so this rescores exhaustively
        rather than needing the lazy-greedy machinery.
        """
        remaining = dict(residual)
        field = int(cfg.rural_field_radius)

        def score(coord):
            """The same weighted sum `gather` uses, on hex distance rather than real cost.

            Only the ordering matters here — the floor is applied afterwards to the true
            draw — so this needs to rank candidates, not to measure them. Weighting by
            `usable_fraction` anyway keeps that ranking close to the one the real
            catchments produce: scoring the raw disc would rate a seat with distant fields
            level with one whose fields are at the gate.
            """
            total = 0.0
            for n in hex_range(coord, field):
                value = remaining.get(n)
                if value:
                    total += value * usable_fraction(distance(coord, n), cfg.rural_field_radius)
            return total

        # Existing settlements block the ground around them, so a village cannot be
        # planted in a market's gateway. The economics would mostly prevent it anyway —
        # there is no residual surplus that close to a market — but a bridge on the town's
        # own doorstep is the town's bridge whatever the arithmetic says.
        blocked = set()
        for s in state.settlements:
            blocked |= set(hex_range(s.coord, cfg.chokepoint_min_separation))

        seats: list[HexCoord] = []
        pool = list(candidates)
        while pool:
            best = max(pool, key=lambda c: (score(c), c))
            if score(best) <= 0.0:
                break  # nothing left for anybody; the rest are on ground already claimed
            pool.remove(best)
            if best in blocked:
                continue
            seats.append(best)
            blocked |= set(hex_range(best, cfg.chokepoint_min_separation))
            for n in hex_range(best, field):
                remaining.pop(n, None)
        return seats

    # -- founding --------------------------------------------------------------

    def _found(self, seats, draw, hexes, cfg, rivers) -> list[Settlement]:
        """Sized by the fields it can work, the same arithmetic as every other tier.

        What differs is only the range: `rural_field_radius`, the daily walk out to the
        fields, against the market's day-return and the city's bulk haul. A village is not
        a small market — it is a place whose reach is a morning's walk.
        """
        jitter = self.rng.uniform(0.9, 1.1, size=len(seats))
        out = []
        for i, coord in enumerate(sorted(seats)):
            hx = hexes[coord]
            population = max(1, round(draw.get(coord, 0.0) * cfg.people_per_food * jitter[i]))
            kind = PASS if PASS in hx.tags else BRIDGE
            s = Settlement(
                coord=coord,
                tier=SettlementTier.VILLAGE,
                role=_assign_role(coord, hx, hexes, cfg, rivers),
                population=population,
                name=f"{hx.biome.name.lower()}_{kind}_{i}",
            )
            hx.settlement = s
            out.append(s)
        return out


def _offmap_left(state) -> dict[wayside.Pair, float]:
    """What each journey from gate to gate has left of its cargo, in people, for road tolls.

    Through-trade pays its road tolls from outside, so nothing on the map runs short paying
    them — but it pays them out of its cargo, and a haul across the map past a bridge
    every few hexes would otherwise pay more than the cargo was worth, conjuring people.
    So each pair of gates pays, between all its tolls and crossroads, no more than its cargo
    had left once its quays and portages were paid (`metadata["offmap_trade"]`). The
    caller spends this down as it charges.
    """
    gates = {g.coord for g in state.gates}
    left: dict[wayside.Pair, float] = {}
    for oq, or_, dq, dr, _people, _kind, rest, _path in state.metadata.get("offmap_trade", []):
        if (dq, dr) not in gates:
            continue  # an import: the town it reaches pays its tolls (`_payers`)
        key = road_edge_key((oq, or_), (dq, dr))
        left[key] = left.get(key, 0.0) + rest
    return left


def _offmap_paying(
    left: dict[wayside.Pair, float], sites, offmap: set[HexCoord], per: float
) -> dict[wayside.Pair, float]:
    """The share of its toll-site tolls each journey from gate to gate can pay: at most 1.

    A pair owing more at the toll sites than its cargo has *left* pays that share of each.
    """
    owed: dict[wayside.Pair, float] = {}
    for pairs in sites.values():
        for (a, b), n in pairs.items():
            if a in offmap and b in offmap:
                owed[(a, b)] = owed.get((a, b), 0.0) + n * per
    return {pair: min(1.0, left.get(pair, 0.0) / o) for pair, o in owed.items() if o > 0.0}


def _capped(
    pair: wayside.Pair, n: float, left: dict[wayside.Pair, float], offmap: set[HexCoord], per: float
) -> float:
    """The journeys of *n* on *pair* that pay a toll of *per* people: all of them, unless the
    pair runs from gate to gate, when only as many as its cargo has *left* can pay for."""
    a, b = pair
    if not (a in offmap and b in offmap):
        return n
    if per <= 0.0:
        return n
    return min(n, max(0.0, left.get(pair, 0.0)) / per)


def _payers(a: HexCoord, b: HexCoord, offmap: set[HexCoord]) -> tuple[HexCoord, HexCoord]:
    """Who pays each half of a toll on the journey between *a* and *b*.

    Each end pays half. A journey between a gate and a town is the town's trade with the
    world beyond, whose worth the town has already been paid (`CityPromotionStage`), so
    the town pays both halves; a gate is left paying only for a journey from gate to gate.
    """
    if (a in offmap) != (b in offmap):
        town = b if a in offmap else a
        return town, town
    return a, b


def _apply(delta, by_coord) -> None:
    for coord, d in sorted(delta.items()):
        s = by_coord[coord]
        s.population = max(1, round(s.population + d))


__all__ = ["ChokepointStage", "is_pass", "residual_surplus", "saddle_relief_m"]
