from ..core.hex import LandCover, Settlement, SettlementTier, TerrainClass
from ..core.hex_grid import distance, grade_reachable_count, neighbors
from ..core.pipeline import GeneratorStage
from ..core.world_state import WorldState
from .city_town import _assign_role
from .riverside import river_index
from .road_cost import max_grade_cap_delta

_RESISTANT = {
    LandCover.BOG,
    LandCover.MARSH,
    LandCover.BARE_ROCK,
    LandCover.ALPINE,
    LandCover.TUNDRA,
    LandCover.DESERT,
    LandCover.OPEN_WATER,
}


class VillagePlacementStage(GeneratorStage):
    def run(self, state: WorldState) -> WorldState:  # noqa: C901
        rivers = river_index(state, self.config)
        hexes = state.hexes
        cfg = self.config
        max_delta = max_grade_cap_delta(cfg)

        def grade_ok(a_hx, b_hx):
            return abs(a_hx.elevation - b_hx.elevation) < max_delta

        reachable_cache: dict[tuple[int, int], int] = {}

        def reachable(coord):
            if coord not in reachable_cache:
                reachable_cache[coord] = grade_reachable_count(
                    coord, hexes, grade_ok, cfg.settlement_min_reachable
                )
            return reachable_cache[coord]

        placed_coords = [s.coord for s in state.settlements]

        candidates = []
        weights = []
        for coord, hx in hexes.items():
            if hx.terrain_class in (TerrainClass.OPEN_WATER, TerrainClass.INLAND_WATER):
                continue
            if hx.settlement is not None:
                continue
            if hx.habitability_village <= 0:
                continue
            if hx.land_cover in _RESISTANT:
                continue
            if reachable(coord) < cfg.settlement_min_reachable:
                continue

            on_frontier = hx.cultivated and any(
                not hexes[n].cultivated
                for n in neighbors(coord)
                if n in hexes
                and hexes[n].terrain_class
                not in (TerrainClass.OPEN_WATER, TerrainClass.INLAND_WATER)
            )
            road_adjacent = bool(hx.road_connections) or any(
                hexes[n].road_connections for n in neighbors(coord) if n in hexes
            )

            if not on_frontier and not road_adjacent:
                continue

            w = hx.habitability_village
            if on_frontier:
                w *= 2.0
            if road_adjacent:
                w *= 1.5

            candidates.append(coord)
            weights.append(w)

        if not candidates:
            return state

        total_w = sum(weights)
        probs = [w / total_w for w in weights]

        u = self.rng.random(len(candidates))
        order = sorted(range(len(candidates)), key=lambda i: -(u[i] ** (1.0 / max(probs[i], 1e-9))))

        village_idx = 0
        for i in order:
            coord = candidates[i]
            hx = hexes[coord]
            if hx.settlement is not None:
                continue
            if all(distance(coord, c) >= 3 for c in placed_coords):
                pop = int(self.rng.integers(100, 1_001))
                role = _assign_role(coord, hx, hexes, self.config, rivers)
                name = f"{hx.biome.name.lower()}_village_{village_idx}"  # type: ignore[union-attr]
                s = Settlement(
                    coord=coord,
                    tier=SettlementTier.VILLAGE,
                    role=role,
                    population=pop,
                    name=name,
                )
                hx.settlement = s
                placed_coords.append(coord)
                state.settlements.append(s)
                village_idx += 1

        return state
