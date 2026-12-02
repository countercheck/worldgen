"""Settlements that exist for something other than the farmland around them.

A market is where the countryside sells its surplus, and `MarketStage` sites every one of
them on that alone. Three kinds of place are not like that, and no amount of fertility
will put one where it belongs:

**Ports** stand where cargo changes hands. `CityPromotionStage` routes every city's
provisioning home and pays each quay on the way a share of what it handles; where no
settlement stands within reach of a busy quay, that share stayed with the city. A port is
founded there and takes it.

**Mines** stand on the ore, which is in the hills — on exactly the ground a market would
never choose — but only where the ore can get out. Worked ore was smelted at the mine and
the metal carried to the nearest river port or city, further than grain would go because a
ton of it was worth more (Pennine lead went overland to river ports such as Bawtry), but
not without limit.

**Lumber camps** stand in the big woods, on a river that will float the timber out, and
only where the timber can reach a city that wants it. Hauling timber overland was slow
and ruinous; floating it was the whole trade.

None of them grows its own food, which is the point: like a city, each is a place fed from
beyond itself. So none of them conjures people. A new workforce is drawn from the
settlements that can haul food to it — nearer ones sending more, and none more than
`resource_draw_share` of what it could — and the map's total population is unchanged.
"""

from typing import Any

from ..core.hex import (
    HexCoord,
    LandUse,
    Settlement,
    SettlementRole,
    SettlementTier,
    SoilQuality,
)
from ..core.hex_grid import distance, grade_reachable_count, hex_range, neighbors
from ..core.pipeline import GeneratorStage
from ..core.world_state import WorldState
from .haulage import bulk_routes, floatable, usable_fraction
from .riverside import river_index
from .road_cost import WATER, grade_is_under_cap

# What `_work` reports of a site it put people to work at: where, how many, and as what.
_Worked = tuple[HexCoord, int, SettlementRole]

# What a settlement founded on a toll is, by the kind of toll that paid most there.
_TOLL_ROLE = {
    "bridge": SettlementRole.BRIDGE,
    "portage": SettlementRole.PORTAGE,
    "pass": SettlementRole.PASS,
    "desert": SettlementRole.CARAVANSARY,
    "crossroads": SettlementRole.CROSSROADS,
}


def reachability(hexes, cfg):
    """`reachable(coord)`: the test every settlement passes, enough ground a cart can get
    about. Cached, since a stage asks it of the same few sites again and again."""
    reach_cache: dict[HexCoord, int] = {}

    def reachable(coord) -> bool:
        if coord not in reach_cache:
            reach_cache[coord] = grade_reachable_count(
                coord,
                hexes,
                lambda a, b: grade_is_under_cap(a, b, cfg),
                cfg.settlement_min_reachable,
            )
        return reach_cache[coord] >= cfg.settlement_min_reachable

    return reachable


class ResourceStage(GeneratorStage):
    """Founds ports at unattended quays, mines on the ore, and lumber camps in the woods."""

    def run(self, state: WorldState) -> WorldState:
        reachable = reachability(state.hexes, self.config)
        self._ports(state, reachable)
        self._tolls(state, reachable)
        worked = self._mines(state, reachable) + self._lumber(state, reachable)
        self._ship(state, worked)
        return state

    # -- ports ----------------------------------------------------------------

    def _ports(self, state, reachable) -> None:
        """A port on the busiest unattended quays, paid what the cities were keeping for them.

        Quays within `transship_radius` of each other are one waterfront, so they are pooled
        onto the busiest of them before the threshold is tested.
        """
        cfg = self.config
        hexes = state.hexes
        rows = state.metadata.pop("unhandled_quays", [])
        if not rows or cfg.port_min_population <= 0:
            return

        by_quay: dict[HexCoord, dict[str, Any]] = {}
        for q, r, sq, sr, food, people in rows:
            entry = by_quay.setdefault((q, r), {"food": 0.0, "from": {}})
            entry["food"] += food
            entry["from"][(sq, sr)] = entry["from"].get((sq, sr), 0.0) + people

        by_coord = {s.coord: s for s in state.settlements}
        founded = 0
        taken: set[HexCoord] = set()
        for quay in sorted(by_quay, key=lambda c: (-by_quay[c]["food"], c)):
            if quay in taken:
                continue
            front = [
                c for c in hex_range(quay, cfg.transship_radius) if c in by_quay and c not in taken
            ]
            owed: dict[HexCoord, float] = {}
            for c in front:
                for seat, people in by_quay[c]["from"].items():
                    owed[seat] = owed.get(seat, 0.0) + people
            taken.update(front)
            if sum(owed.values()) < cfg.port_min_population:
                continue
            hx = hexes[quay]
            if hx.settlement is not None or hx.terrain_class in WATER or not reachable(quay):
                continue

            # Work out every transfer before making any, so a port that falls short takes
            # nobody with it.
            transfers = _transfers(owed, by_coord, _gates(state))
            moved = sum(n for _, n in transfers if n > 0)
            if moved < cfg.port_min_population:
                continue
            _move(state, transfers)
            # A port that the trade alone makes a city is the entrepôt, and it is one on the
            # same terms as a town grown past `city_min_population`.
            big = 0 < cfg.city_min_population <= moved and self._may_be_city(state, quay)
            tier = SettlementTier.CITY if big else SettlementTier.TOWN
            self._found(state, quay, tier, SettlementRole.PORT, moved, "port", founded)
            if big:
                state.metadata["cities"] = sorted([*state.metadata.get("cities", []), quay])
            founded += 1

    # -- toll towns -------------------------------------------------------------

    def _tolls(self, state, reachable) -> None:
        """A town or village at the busiest tolls nobody collected (tech-debt #142).

        Toll points within `toll_radius` of each other are one crossing, pooled onto the
        busiest. If a settlement now stands within `toll_radius` of it — a port founded
        just now — that settlement collects. Otherwise one is founded there, if the toll
        brings at least `toll_min_draw` food a year: a town if that is `port_min_population`
        people, a village if fewer. `toll_min_draw` 0 founds none. It is a bridge town or a portage town after the toll
        it lives on, and a caravansary where the ground under it is unusable: a place that
        could only ever have lived on the traffic.
        """
        cfg = self.config
        rows = state.metadata.pop("unhandled_tolls", [])
        if not rows or cfg.toll_min_draw <= 0.0:
            return
        self.found_on_tolls(state, rows, reachable, cfg.toll_min_draw * cfg.people_per_food)

    def found_on_tolls(self, state, rows, reachable, floor) -> list[Settlement]:
        """Found settlements on *rows* of tolls nobody collected; return the ones founded.

        Each row is `[site q, r, seat q, r, food, people, kind]`: *people* owed to the site
        by the settlement at *seat*. Sites within `toll_radius` of each other are pooled onto
        the busiest. A settlement within `toll_radius` of the pool collects it; otherwise one
        is founded if it brings at least *floor* people. Shared with `ChokepointStage`, which
        founds on the tolls the road traffic pays.
        """
        cfg = self.config
        hexes = state.hexes
        out: list[Settlement] = []
        by_site: dict[HexCoord, dict[str, Any]] = {}
        for q, r, sq, sr, food, people, kind in rows:
            entry = by_site.setdefault((q, r), {"food": 0.0, "from": {}, "kind": {}})
            entry["food"] += food
            entry["kind"][kind] = entry["kind"].get(kind, 0.0) + people
            entry["from"][(sq, sr)] = entry["from"].get((sq, sr), 0.0) + people

        by_coord = {s.coord: s for s in state.settlements}
        founded = 0
        taken: set[HexCoord] = set()
        for site in sorted(by_site, key=lambda c: (-by_site[c]["food"], c)):
            if site in taken:
                continue
            crossing = [
                c for c in hex_range(site, cfg.toll_radius) if c in by_site and c not in taken
            ]
            owed: dict[HexCoord, float] = {}
            kinds: dict[str, float] = {}
            for c in crossing:
                for seat, people in by_site[c]["from"].items():
                    owed[seat] = owed.get(seat, 0.0) + people
                for kind, people in by_site[c]["kind"].items():
                    kinds[kind] = kinds.get(kind, 0.0) + people
            taken.update(crossing)

            near = [
                (distance(site, c), c) for c in hex_range(site, cfg.toll_radius) if c in by_coord
            ]
            holder = by_coord[min(near)[1]] if near else None
            if holder is None:
                hx = hexes[site]
                if hx.settlement is not None or hx.terrain_class in WATER or not reachable(site):
                    continue
                if sum(owed.values()) < floor:
                    continue
            transfers = [
                (src, n)
                for src, n in _transfers(owed, by_coord, _gates(state))
                if src is None or src is not holder
            ]
            moved = sum(n for _, n in transfers if n > 0)
            if holder is None and moved < floor:
                continue
            _move(state, transfers)
            if holder is not None:
                holder.population += moved
                continue
            kind = max(sorted(kinds), key=lambda k: kinds[k])
            role = _TOLL_ROLE[kind]
            # A bridge town on ground that feeds nobody is a caravansary: the traffic is the
            # only living there. A portage town keeps its name wherever it stands — the
            # falls are rock as often as not, and Aswan is on granite.
            if role is SettlementRole.BRIDGE and hexes[site].soil is SoilQuality.UNUSABLE:
                role = SettlementRole.CARAVANSARY
            kind = role.value
            big = 0 < cfg.city_min_population <= moved and self._may_be_city(state, site)
            if big:
                tier = SettlementTier.CITY
                state.metadata["cities"] = sorted([*state.metadata.get("cities", []), site])
            elif moved >= cfg.port_min_population:
                tier = SettlementTier.TOWN
            else:
                tier = SettlementTier.VILLAGE
            self._found(state, site, tier, role, moved, kind, founded)
            by_coord[site] = state.hexes[site].settlement
            out.append(by_coord[site])
            founded += 1
        return out

    def _may_be_city(self, state, quay) -> bool:
        """Whether a port founded on trade alone may be a city: farmland round it, and no
        city close by. Otherwise it is a town, however much passes through it."""
        cfg = self.config
        hexes = state.hexes
        for s in state.settlements:
            if (
                s.tier is SettlementTier.CITY
                and distance(s.coord, quay) < cfg.port_city_min_separation
            ):
                return False
        ploughed = sum(
            1
            for c in hex_range(quay, int(cfg.market_day_radius))
            if c in hexes and hexes[c].land_use is LandUse.ARABLE
        )
        return ploughed >= cfg.port_city_min_farmland

    # -- mines ----------------------------------------------------------------

    def _mines(self, state, reachable) -> list[_Worked]:
        """Ore deposits in high ground, each worked by a village or by the town beside it.

        Deposits are drawn at random over hexes with at least `ore_min_relief_m` of relief,
        weighted towards the higher, at `ore_deposits_per_1000_km2` of that ground and never
        closer than `ore_min_separation`. A deposit is worked only if its metal can reach an
        outlet — a city, or a settlement on water a boat can load at — within
        `haulage_range_land` times `ore_haul_range_mult` by bulk haulage. The size of the
        workforce is drawn around `mine_workforce`, since one seam is not like another, and
        scaled to the era by `WorldConfig.workforce_scale`.
        """
        cfg = self.config
        hexes = state.hexes
        if cfg.ore_deposits_per_1000_km2 <= 0:
            return []
        outlets = [
            s.coord
            for s in state.settlements
            if s.tier is SettlementTier.CITY
            or s.role in (SettlementRole.PORT, SettlementRole.PORTAGE)
        ]
        if not outlets:
            return []
        to_outlet, _ = bulk_routes(
            hexes,
            outlets,
            cfg,
            budget=cfg.haulage_range_land * cfg.ore_haul_range_mult,
            rivers=river_index(state, cfg),
        )

        upland = sorted(
            c
            for c, hx in hexes.items()
            if hx.terrain_class not in WATER and hx.relief >= cfg.ore_min_relief_m
        )
        if not upland:
            return []
        wanted = int(self.rng.poisson(len(upland) / 1000.0 * cfg.ore_deposits_per_1000_km2))
        weights = [hexes[c].relief for c in upland]
        total = sum(weights)
        order = self.rng.choice(
            len(upland), size=len(upland), replace=False, p=[w / total for w in weights]
        )

        # The deposits are a fact about the ground, laid down first; whether one is worked
        # is a separate question. Filtering while drawing would only move the mines to
        # workable ground and keep their number, when an ore field with no way out should
        # simply go unworked.
        deposits: list[HexCoord] = []
        for i in order:
            if len(deposits) >= wanted:
                break
            coord = upland[int(i)]
            if all(distance(coord, d) >= cfg.ore_min_separation for d in deposits):
                deposits.append(coord)

        # One workforce draw per deposit, worked or not, so whether one seam can get its
        # ore out never changes the size of the next.
        sizes = self.rng.lognormal(0.0, cfg.mine_workforce_sigma, size=len(deposits))
        worked = 0
        output: list[_Worked] = []
        for coord, size in zip(deposits, sizes, strict=True):
            if coord not in to_outlet or not reachable(coord):
                continue
            need = cfg.mine_workforce * cfg.workforce_scale() * float(size)
            done = self._work(state, coord, need, SettlementRole.MINING, "mine", worked)
            if done is not None:
                output.append(done)
            worked += 1
        return output

    # -- lumber ---------------------------------------------------------------

    def _lumber(self, state, reachable) -> list[_Worked]:
        """Camps in the big woods, on water that floats the timber out towards a city.

        A camp's worth is the woodland within `lumber_radius`, discounted by how far the
        timber has to go to reach any city by bulk haulage — timber is bulky, and it is worth
        nothing past `haulage_range_land` for the same reason grain is. Camps are placed
        best-first, `lumber_min_separation` apart, while that worth stays above
        `lumber_min_score`. Each employs `lumber_people_per_wood_hex` per wooded hex, scaled
        to the era by `WorldConfig.workforce_scale`.
        """
        cfg = self.config
        hexes = state.hexes
        cities = [s.coord for s in state.settlements if s.tier is SettlementTier.CITY]
        if not cities or cfg.lumber_min_score <= 0:
            return []
        rivers = river_index(state, cfg)
        to_city, _ = bulk_routes(hexes, cities, cfg, rivers=rivers)

        wood = {c for c, hx in hexes.items() if hx.land_use is LandUse.WOOD}

        def floats(coord) -> bool:
            return floatable(hexes[coord], cfg, rivers) or any(
                n in hexes and floatable(hexes[n], cfg, rivers) for n in neighbors(coord)
            )

        scored = []
        for coord in sorted(wood):
            if coord not in to_city or hexes[coord].settlement is not None or not floats(coord):
                continue
            mass = sum(1 for c in hex_range(coord, cfg.lumber_radius) if c in wood)
            worth = mass * usable_fraction(to_city[coord], cfg.haulage_range_land)
            if worth >= cfg.lumber_min_score:
                scored.append((-worth, coord, mass))
        scored.sort()

        # Only a camp that was founded holds its ground. A site that could not draw enough
        # people leaves its woods to the next best one rather than shutting them all.
        camps: list[HexCoord] = []
        output: list[_Worked] = []
        for _, coord, mass in scored:
            if any(distance(coord, c) < cfg.lumber_min_separation for c in camps):
                continue
            if not reachable(coord):
                continue
            need = mass * cfg.lumber_people_per_wood_hex * cfg.workforce_scale()
            done = self._work(state, coord, need, SettlementRole.LUMBER, "lumber", len(camps))
            if done is not None:
                camps.append(coord)
                output.append(done)
        return output

    # -- where the output goes ------------------------------------------------

    def _ship(self, state, worked) -> None:
        """Record where each mine's ore and each camp's timber goes, for the roads to carry.

        Raw goods go where they fetch most after carriage, as grain does: split between the
        cities in reach by size times the share that survives the haul, raised to
        `city_pull_sharpness`. Ore is carried `ore_haul_range_mult` times as far as grain;
        timber as far as grain. Volume is the workforce, in the same people-it-feeds units
        as every other freight flow. Nothing moves population here — the workforce was
        already drawn — so this is freight for `InterurbanRoadStage` and no more.
        """
        cfg = self.config
        if not worked:
            return
        hexes = state.hexes
        cities = sorted(
            (s.coord, s.population) for s in state.settlements if s.tier is SettlementTier.CITY
        )
        if not cities:
            return
        widest = cfg.haulage_range_land * max(1.0, cfg.ore_haul_range_mult)
        # One search per city, read by every mine and camp: cost of hauling there.
        rivers = river_index(state, cfg)
        to = {c: bulk_routes(hexes, [c], cfg, budget=widest, rivers=rivers)[0] for c, _ in cities}
        freight = state.metadata.setdefault("freight", [])
        for origin, people, role in worked:
            ore = role is SettlementRole.MINING
            reach = cfg.haulage_range_land * (cfg.ore_haul_range_mult if ore else 1.0)
            pull = {}
            for c, pop in cities:
                cost = to[c].get(origin)
                if c != origin and cost is not None and cost < reach:
                    pull[c] = (pop * usable_fraction(cost, reach)) ** cfg.city_pull_sharpness
            total = sum(pull.values())
            for c, p in sorted(pull.items()):
                if p > 0.0:
                    volume = people * p / total
                    freight.append([*origin, *c, round(volume, 3), "ore" if ore else "timber"])

    # -- feeding a workforce --------------------------------------------------

    def _work(self, state, coord, need, role, kind, index):
        """Put *need* people to work at *coord*, fed by whoever can haul food there.

        The town next door takes them on if there is one within `resource_attach_radius` —
        a market beside a seam is a mining town, not a market with a mining village in its
        yard. Otherwise a village is founded. Either way, only if the food that can reach it
        supports at least `resource_min_population`.
        """
        cfg = self.config
        if round(need) < cfg.resource_min_population:
            # No draw can bring more than was asked, so don't search for one.
            return None
        near = [
            (distance(coord, s.coord), s.coord, s)
            for s in state.settlements
            if distance(coord, s.coord) <= cfg.resource_attach_radius
        ]
        host = min(near, key=lambda x: (x[0], x[1]))[2] if near else None
        site = host.coord if host else coord

        people, senders = self._draw(state, site, need, exclude=host)
        if people < cfg.resource_min_population:
            # Too little food reaches it, or the era asks too few: give the people back
            # rather than found a hamlet nobody could feed, or hand a town a mine of three.
            for s, n in senders:
                s.population += n
            return None
        if host is not None:
            host.population += people
            return (host.coord, people, role)
        self._found(state, coord, SettlementTier.VILLAGE, role, people, kind, index)
        return (coord, people, role)

    def _draw(self, state, site, need, exclude=None) -> tuple[int, list[tuple[Settlement, int]]]:
        """Move up to *need* people to *site* from the settlements that can feed it.

        Each sender's weight is its population times the share of a cargo that survives the
        haul (`usable_fraction` over the bulk cost to *site*), and none gives more than
        `resource_draw_share` of that weight. Whole people, so the books balance exactly.
        Returns how many moved, and who sent how many, so a failed founding can undo it.
        """
        cfg = self.config
        cost, _ = bulk_routes(state.hexes, [site], cfg, rivers=river_index(state, cfg))
        senders = [
            (s, s.population * usable_fraction(cost[s.coord], cfg.haulage_range_land))
            for s in state.settlements
            if s is not exclude and s.coord in cost and s.coord != site
        ]
        senders = [(s, w) for s, w in senders if w > 0.0]
        weight = sum(w for _, w in senders)
        sent: list[tuple[Settlement, int]] = []
        if weight <= 0.0:
            return 0, sent
        want = min(need, weight * cfg.resource_draw_share)
        # Largest remainder, so the whole people add up to `want`. Rounding each share on
        # its own lost a small workforce spread over many senders: forty people asked of
        # sixty settlements rounded to almost nobody.
        senders.sort(key=lambda x: x[0].coord)
        quotas = [want * w / weight for _, w in senders]
        counts = [int(q) for q in quotas]
        short = round(want) - sum(counts)
        by_remainder = sorted(range(len(senders)), key=lambda i: (counts[i] - quotas[i], i))
        for i in by_remainder[: max(0, short)]:
            counts[i] += 1
        moved = 0
        for (s, _), count in zip(senders, counts, strict=True):
            n = min(count, s.population - 1)
            if n <= 0:
                continue
            s.population -= n
            moved += n
            sent.append((s, n))
        return moved, sent

    def _found(self, state, coord, tier, role, population, kind, index) -> None:
        hx = state.hexes[coord]
        biome = hx.biome.name.lower() if hx.biome is not None else "land"
        s = Settlement(
            coord=coord,
            tier=tier,
            role=role,
            population=population,
            name=f"{biome}_{kind}_{index}",
        )
        hx.settlement = s
        state.settlements.append(s)


def _gates(state) -> set[HexCoord]:
    return {g.coord for g in state.gates}


def _transfers(
    owed: dict[HexCoord, float], by_coord: dict[HexCoord, Settlement], gates: set[HexCoord]
) -> list[tuple[Settlement | None, int]]:
    """Who pays what of *owed*: `(settlement, people)`, or `(None, people)` from off the map.

    A seat that is a gate is trade from beyond the map (`offmap_trade`): it pays in full,
    out of worth from outside. A settlement never pays down below one.
    """
    out: list[tuple[Settlement | None, int]] = []
    for seat, people in sorted(owed.items()):
        if seat in gates:
            out.append((None, round(people)))
        elif seat in by_coord:
            out.append((by_coord[seat], min(round(people), by_coord[seat].population - 1)))
    return out


def _move(state, transfers: list[tuple[Settlement | None, int]]) -> None:
    """Take *transfers* off the settlements paying them, and count what came from outside."""
    imported = 0
    for src, n in transfers:
        if n <= 0:
            continue
        if src is None:
            imported += n
        else:
            src.population -= n
    if imported:
        md = state.metadata
        md["offmap_imports"] = md.get("offmap_imports", 0.0) + imported


__all__ = ["ResourceStage"]
