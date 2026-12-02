import math

import numpy as np
from scipy.ndimage import gaussian_filter

from ..core.config import season_split
from ..core.hex import HexCoord, TerrainClass
from ..core.hex_grid import corner_hexes, neighbors, side_corners, side_hexes
from ..core.pipeline import GeneratorStage
from ..core.world_state import WorldState
from .precipitation import orographic_pattern


class ClimateStage(GeneratorStage):
    def run(self, state: WorldState) -> WorldState:
        self._compute_temperature(state)
        self._compute_moisture(state)
        return state

    def _compute_temperature(self, state: WorldState) -> None:
        w, h = state.width, state.height
        cfg = self.config
        base = cfg.mean_temperature_c
        lat_range = cfg.latitude_temp_range_c
        # The lapse rate is quoted per kilometre of ascent and elevation is metres above
        # sea level, so this is a division by a thousand and nothing more.

        # Latitude is the grid *row*, which on an offset grid is the true north-south
        # axis; on an axial grid it is r, as before.
        for coord, hx in state.hexes.items():
            row = state.grid_index(coord)[1]
            row_frac = row / max(h - 1, 1)
            lat_temp = math.sin(row_frac * math.pi)
            # Subtract the mean of sin over [0, π] (= 2/π ≈ 0.637) so that
            # mean_temperature_c is the true map mean.
            temp = base + (lat_temp - 2.0 / math.pi) * lat_range  # type: ignore[operator]
            # A hex at the waterline gets no lapse, which is what makes the figure a real
            # temperature rather than one relative to the map's own lowest point.
            temp -= max(0.0, hx.elevation) / 1000.0 * cfg.lapse_rate_c_per_km
            hx.temperature = temp

        # Smooth temperature with gaussian_filter (replaces 5 manual neighbor-average passes)
        coords = [[state.coord_at(col, row) for row in range(h)] for col in range(w)]
        temp_arr = np.array([[state.hexes[c].temperature for c in column] for column in coords])
        temp_arr = gaussian_filter(temp_arr, sigma=1.0)
        for col in range(w):
            for row in range(h):
                state.hexes[coords[col][row]].temperature = float(temp_arr[col, row])

    def _compute_moisture(self, state: WorldState) -> None:  # noqa: C901
        # The wind-and-lift sweep lives in `precipitation` because HydrologyStage needs
        # it too, and needs it *before* this stage runs: a catchment in a rain shadow
        # should raise a smaller river, not merely grow a drier biome.  Sharing the one
        # function is what keeps the two from disagreeing — a map whose biomes say desert
        # while its rivers say floodplain is worse than either being wrong alone.
        for coord, precip in orographic_pattern(state, self.config).items():
            state.hexes[coord].moisture = precip

        # River-adjacency and coastal moisture bonuses
        water = (TerrainClass.OPEN_WATER, TerrainClass.INLAND_WATER)
        near_river = _near_rivers(state)
        for coord, h in state.hexes.items():
            if h.terrain_class in water:
                continue
            if self.config.moisture_bleed_passes == 0 and coord in near_river:
                h.moisture += 0.15
            for n in neighbors(coord):
                if n in state.hexes and state.hexes[n].terrain_class in water:
                    h.moisture += 0.1
                    break

        # Smear the pattern, the way the temperature field is smeared. Weather systems
        # are wide, and rain falls either side of the ridge that lifted it rather than
        # only on the hex that did the lifting.
        # Indexed by grid column/row, like the temperature smear above: `state.coord_at`
        # is what makes the field the same rectangle whichever layout the grid uses.
        #
        # Over land only, as a normalised convolution: smear the land's values and divide
        # by the smeared land mask, so each hex is a weighted mean of the land around it and
        # the sea contributes nothing (tech-debt #123). Water holds the orographic sweep's
        # *carrier* value of 1.0 at this point — the air's moisture, not rain — and smeared
        # in with the land it wetted every shore from the sea beside it, windward and lee
        # alike, which is the very effect the orographic pass exists to prevent.
        width, height = state.width, state.height
        coords = [[state.coord_at(col, row) for row in range(height)] for col in range(width)]
        arr = np.array([[state.hexes[c].moisture for c in column] for column in coords])
        land = np.array(
            [[state.hexes[c].terrain_class not in water for c in column] for column in coords],
            dtype=float,
        )
        weight = gaussian_filter(land, sigma=2.0)
        smeared = gaussian_filter(arr * land, sigma=2.0)
        arr = np.where(land > 0.0, smeared / np.maximum(weight, 1e-12), arr)
        for col in range(width):
            for row in range(height):
                state.hexes[coords[col][row]].moisture = float(arr[col, row])

        # Then put the pattern into millimetres a year.
        #
        # What the orographic pass produces is *relative* — which slopes catch the rain
        # and which sit in a shadow — and says nothing about whether the region is wet or
        # dry. Scaling so its mean lands on the climate's rainfall supplies that, and a
        # linear scale is the honest way: if a leeward valley receives a third of what the
        # windward slope does, that ratio is a fact about the terrain and should survive
        # being told how wet the region is overall.
        #
        # It used to stretch to [0, 1] and then fit a gamma to move the mean onto a
        # target. The gamma held the bounds while shifting the centre, but it warped the
        # distribution to do it, so the leeward-to-windward ratio came out different for a
        # wet region than a dry one. In millimetres there are no bounds to hold.
        land_vals = [h.moisture for h in state.hexes.values() if h.terrain_class not in water]
        if land_vals:
            mean = sum(land_vals) / len(land_vals)
            scale = (self.config.mean_precip_mm / mean) if mean > 0 else 0.0  # type: ignore[operator]
            for h in state.hexes.values():
                if h.terrain_class not in water:
                    h.moisture = max(0.0, h.moisture * scale + self.config.base_precip_mm)

        # Elevation-gated bleed: river moisture spreads to adjacent lower-or-equal hexes
        if self.config.moisture_bleed_passes > 0:
            for _ in range(self.config.moisture_bleed_passes):
                additions: dict[HexCoord, float] = {}
                for coord, h in state.hexes.items():
                    if h.terrain_class in water:
                        continue
                    best = 0.0
                    for level, flow in near_river.get(coord, ()):
                        if level >= h.elevation - 1e-6 and flow > best:
                            best = flow
                    additions[coord] = best
                for coord, h in state.hexes.items():
                    if h.terrain_class not in water:
                        # No ceiling: moisture is millimetres a year now, and a river
                        # valley in a wet region genuinely does receive more than the
                        # old normalised 1.0 would have allowed.
                        h.moisture = (
                            h.moisture
                            + self.config.moisture_bleed_strength  # type: ignore[operator]
                            * self.config.mean_precip_mm
                            * additions[coord]
                        )
            # No renormalising after the bleed. It used to stretch back to [0, 1], which
            # would now throw away the rainfall the scaling above established — the bleed
            # adds water to river valleys, and that extra water is the point.

        # Standing water is not short of it. Left at the raw carrier value of 1.0 these
        # would read as the driest hexes on the map wherever moisture is drawn or scored.
        for h in state.hexes.values():
            if h.terrain_class in water:
                h.moisture = self.config.mean_precip_mm  # type: ignore[assignment]

        # Then say when it falls. The year's rain is what the pattern above decides; the
        # region's climate decides how it divides between the four seasons, and every hex
        # divides the same way — the orographic pattern says where rain falls, not in
        # which months. Last, so the four seasons always sum to the year.
        shares = self.config.season_shares
        for h in state.hexes.values():
            h.season_precip_mm = season_split(h.moisture, shares)  # type: ignore[arg-type]


def _near_rivers(state: WorldState) -> dict[HexCoord, list[tuple[float, float]]]:
    """Every land hex near a river, with the level and flow of each river near it.

    A river runs along a hexside, and the ground it waters is the four hexes at that side's
    two corners: the two banks and the hex at either end.  *level* is the water's own
    height, the lower of its banks, since moisture spreads down to ground at or below the
    river and not up the far slope.
    """
    hexes = state.hexes
    water = (TerrainClass.OPEN_WATER, TerrainClass.INLAND_WATER)
    out: dict[HexCoord, list[tuple[float, float]]] = {}
    for side, rs in state.river_sides.items():
        banks = [h for h in side_hexes(side) if h in hexes]
        if not banks:
            continue
        level = min(hexes[h].elevation for h in banks)
        around = {h for c in side_corners(side) for h in corner_hexes(c)}
        for h in around:
            if h in hexes and hexes[h].terrain_class not in water:
                out.setdefault(h, []).append((level, rs.flow))
    return out
