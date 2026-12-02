from ..core.hex import Biome, HexCoord, Settlement, SettlementRole, SettlementTier, TerrainClass
from ..core.hex_grid import distance, grade_reachable_count, hex_range, neighbors
from ..core.pipeline import GeneratorStage
from ..core.world_state import WorldState
from .riverside import river_index, waterside
from .road_cost import grade_is_under_cap


def _assign_role(coord, hx, hexes, cfg, rivers) -> SettlementRole:
    """What a settlement at *coord* is for.

    `PORT` asks whether a boat can load here, not whether there is water in sight. Almost
    every settlement this generator places stands on water — 36 of 36 cities and 143 of
    144 towns across six reference maps — because that is what pre-industrial siting does,
    and `habitability` already rewards it. A role that fired on any water would therefore
    be nearly constant and carry no information.

    It used to fire on any "river" tag or COAST hex within one step, which 43% of all land
    satisfies while only 22% lies near water a boat can use; on the seed-42 reference only
    20 of 105 river hexes float one at all. So a hamlet on a headwater brook was labelled
    the same as a coastal harbour. The test is now `navigable` — discharge, or open water —
    which is the same predicate `habitability.site_bonus` uses to award the harbour bonus.
    Sharing it means the site that was *scored* as a harbour is the settlement *labelled* a
    port; before this they could and did disagree.

    There used to be a steep-neighbour branch here too, returning `MINING` or `FORTRESS`
    on `n.elevation > 0.70`. That threshold dated from the retired [0, 1] elevation axis
    and read as seventy centimetres once the axis became metres, so every settlement beside
    steep ground came out `MINING` and `FORTRESS` was unreachable. Rather than pick a new
    altitude for two roles nothing consumed, both were retired; that ground now falls
    through to the fertility test below, which is the same question every other non-port
    settlement is asked.
    """
    nbrs = [hexes[n] for n in neighbors(coord) if n in hexes]

    if waterside(coord, hx, hexes, rivers):
        return SettlementRole.PORT

    fertile = sum(1 for n in nbrs if n.biome in (Biome.GRASSLAND, Biome.TEMPERATE_FOREST))
    if fertile >= 3:
        return SettlementRole.AGRICULTURAL

    return SettlementRole.MARKET


class CityTownStage(GeneratorStage):
    def run(self, state: WorldState) -> WorldState:  # noqa: C901
        rivers = river_index(state, self.config)
        hexes = state.hexes
        cfg = self.config

        def grade_ok(a_hx, b_hx):
            return grade_is_under_cap(a_hx, b_hx, cfg)

        reachable_cache: dict[tuple[int, int], int] = {}

        def reachable(coord):
            if coord not in reachable_cache:
                reachable_cache[coord] = grade_reachable_count(
                    coord, hexes, grade_ok, cfg.settlement_min_reachable
                )
            return reachable_cache[coord]

        land = [
            (coord, hx)
            for coord, hx in hexes.items()
            if hx.terrain_class not in (TerrainClass.OPEN_WATER, TerrainClass.INLAND_WATER)
        ]
        # Cities are sorted on the widest catchment: a capital is chosen for the
        # hinterland it can draw on, not for the hex it stands on.
        city_ranked = sorted(
            (x for x in land if x[1].habitability_city > 0),
            key=lambda x: x[1].habitability_city,
            reverse=True,
        )

        settlements: list[Settlement] = []
        city_coords: list[HexCoord] = []
        town_coords: list[HexCoord] = []

        # --- Cities ---
        city_idx = 0
        for coord, hx in city_ranked:
            if len(city_coords) >= cfg.target_city_count:
                break
            if reachable(coord) < cfg.settlement_min_reachable:
                continue
            if all(distance(coord, c) >= cfg.city_min_separation for c in city_coords):
                pop = int(self.rng.integers(10_000, 50_001))
                role = _assign_role(coord, hx, hexes, self.config, rivers)
                name = f"{hx.biome.name.lower()}_city_{city_idx}"  # type: ignore[union-attr]
                s = Settlement(
                    coord=coord,
                    tier=SettlementTier.CITY,
                    role=role,
                    population=pop,
                    name=name,
                )
                hx.settlement = s
                city_coords.append(coord)
                settlements.append(s)
                city_idx += 1

        # --- Towns ---
        # Towns are sorted on their own, narrower catchment — a market town lives off
        # the fields in walking distance, not off a province.  That score is a different
        # surface from the city one, with its own peaks, so towns no longer need the old
        # blanket halving inside 30 hexes of a city to be pushed off the capitals'
        # sites; town_min_separation does the spreading.
        town_scores = {coord: hx.habitability_town for coord, hx in hexes.items()}

        local_maxima = []
        for coord, _hx in land:
            if hexes[coord].settlement is not None:
                continue
            score = town_scores[coord]
            if score <= 0:
                continue
            nbr_scores = [town_scores.get(n, 0.0) for n in neighbors(coord) if n in hexes]
            if score > max(nbr_scores, default=0.0):
                local_maxima.append((score, coord))
        local_maxima.sort(reverse=True)

        town_idx = 0
        for _, coord in local_maxima:
            if len(town_coords) >= cfg.target_town_count:
                break
            hx = hexes[coord]
            if hx.settlement is not None:
                continue
            if reachable(coord) < cfg.settlement_min_reachable:
                continue
            if all(distance(coord, c) >= cfg.town_min_separation for c in town_coords):
                pop = int(self.rng.integers(1_000, 10_001))
                role = _assign_role(coord, hx, hexes, self.config, rivers)
                name = f"{hx.biome.name.lower()}_town_{town_idx}"  # type: ignore[union-attr]
                s = Settlement(
                    coord=coord,
                    tier=SettlementTier.TOWN,
                    role=role,
                    population=pop,
                    name=name,
                )
                hx.settlement = s
                if coord in rivers.confluence:
                    hx.tags.add("confluence_town")
                town_coords.append(coord)
                settlements.append(s)
                town_idx += 1

        # `prominent_site` was called `pass` until the organic model grew a real
        # topographic one (`chokepoints.saddle_relief_m`, a col read off the neighbour
        # ring). Nothing about this test is a pass: it finds the ROLLING hex that scores
        # highest for a town within three hexes, which is a prominent site and not a gap
        # in a ridge. Two meanings for one tag name, differing by which model ran, is a
        # trap; nothing reads either tag, so the mislabelled one is the one that moved.
        all_coords = set(city_coords + town_coords)
        for coord, hx in hexes.items():
            # Undulating ground, by measured gradient: the prominent sites, not the
            # level going and not the faces.
            if not (cfg.terrain_rolling_gradient_m <= hx.slope < cfg.terrain_steep_gradient_m):
                continue
            if coord in all_coords:
                continue
            nearby = [c for c in hex_range(coord, 3) if c in hexes and c != coord]
            if hx.habitability_town == max(
                (hexes[c].habitability_town for c in nearby if c in hexes),
                default=hx.habitability_town,
            ):
                hx.tags.add("prominent_site")

        state.settlements = settlements
        return state
