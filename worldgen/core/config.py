import json
import math
import os
from dataclasses import asdict, dataclass, fields
from typing import TYPE_CHECKING, Any

from .hex_grid import GRID_LAYOUTS

if TYPE_CHECKING:
    from .hex import Biome

# How an imported image is read.  See `WorldConfig.heightmap_mode`.
HEIGHTMAP_MODES = ("elevation", "coastline")

# The settlement and road models the pipeline can run.  See `WorldConfig.model`.
# Defined here rather than in `worldgen.stages` because the config is the record of
# what a world is, and core must not import from stages to validate itself.
MODELS = ("classic", "organic")

# The shapes `elevation_profile` names: the most common land height and the median one, in
# metres. Each is a log-normal — a bell skewed low, with a long tail up to the peaks.
ELEVATION_PROFILES: dict[str, tuple[float, float]] = {
    # England: coastal plain and vale, most land under 150 m, a few hills above 500.
    "lowland": (50.0, 150.0),
    # More hill country than plain.
    "rolling": (100.0, 250.0),
    # About the Earth's land as a whole; little plain.
    "upland": (200.0, 450.0),
}
ELEVATION_PROFILE_CHOICES = (*ELEVATION_PROFILES, "custom", "none")


# The four seasons, as quarters of the calendar year: March to May, June to August,
# September to November, December to February. A season's place in this tuple is its index
# in `ClimateContext.season_shares`, `WorldConfig.season_shares` and `Hex.season_precip_mm`.
# Northern-hemisphere names, as every preset is named after northern places. A monsoon
# region reads them as the same months: summer is June to August, the south-west monsoon's
# peak, and autumn is September to November, its retreat and the north-east monsoon.
SEASONS = ("spring", "summer", "autumn", "winter")


@dataclass(frozen=True)
class ClimateContext:
    """The climate of the region as a whole.

    `base_temperature` and `moisture_target` set where the region sits on the temperature
    and moisture axes; `palette` is the set of biomes that can occur there.  The palette
    is what keeps a region coherent: an arid region varies from desert to steppe to
    alpine with altitude, but never produces jungle three valleys over.
    """

    mean_temperature_c: float
    mean_precip_mm: float
    palette: "frozenset[Biome]"
    # Each season's share of the year's rain, in `SEASONS` order, summing to 1: an even
    # (0.25, 0.25, 0.25, 0.25) is a year without seasons. `WorldConfig.season_shares` says
    # what reads it and where each climate's figures come from.
    season_shares: tuple[float, float, float, float]
    # The season or seasons the crops grow in, by name. See `WorldConfig.growing_seasons`.
    growing_seasons: tuple[str, ...]


def _palette(*names: str) -> "frozenset[Biome]":
    from .hex import Biome

    return frozenset(getattr(Biome, n) for n in names)


# Biomes every region can produce regardless of climate, because they are made by
# terrain rather than by climate: bare peaks, the treeless ground below them, and
# waterlogged ground beside rivers.  TUNDRA belongs here for the same reason ALPINE does
# — it is what stands above the treeline, and every region has a treeline somewhere.
_ALWAYS = ("ALPINE", "TUNDRA", "WETLAND", "OCEAN")

CLIMATE_CONTEXTS: dict[str, ClimateContext] = {
    # Mean annual temperature at sea level, in degrees Celsius — real figures for the
    # regions these name, rather than positions on an abstract 0-1 axis. The last two are
    # the four seasons' shares of the year's rain (spring, summer, autumn, winter) and the
    # seasons the crops grow in. `WorldConfig.season_shares` and
    # `WorldConfig.growing_seasons` give the places and history behind each figure.
    "boreal": ClimateContext(
        1.0,
        450.0,
        _palette("BOREAL", "GRASSLAND", *_ALWAYS),
        (0.15, 0.40, 0.28, 0.17),
        ("summer",),
    ),
    "temperate": ClimateContext(
        10.0,
        800.0,
        _palette("TEMPERATE_FOREST", "GRASSLAND", "BOREAL", "SHRUBLAND", *_ALWAYS),
        (0.22, 0.24, 0.28, 0.26),
        ("spring", "summer"),
    ),
    "mediterranean": ClimateContext(
        16.0,
        550.0,
        _palette("SHRUBLAND", "GRASSLAND", "TEMPERATE_FOREST", *_ALWAYS),
        (0.22, 0.06, 0.32, 0.40),
        ("spring", "summer"),
    ),
    "arid": ClimateContext(
        21.0,
        200.0,
        _palette("DESERT", "SHRUBLAND", "GRASSLAND", *_ALWAYS),
        (0.22, 0.02, 0.20, 0.56),
        ("spring", "summer"),
    ),
    "tropical": ClimateContext(
        26.0,
        2000.0,
        _palette("TROPICAL", "GRASSLAND", "SHRUBLAND", *_ALWAYS),
        (0.15, 0.44, 0.37, 0.04),
        ("summer", "autumn"),
    ),
}


def season_split(annual_mm: float, shares: tuple[float, ...]) -> tuple[float, float, float, float]:
    """A year's rain divided by four season shares. The last season takes what is left,
    so the four always sum to the year."""
    a = annual_mm * shares[0]
    b = annual_mm * shares[1]
    c = annual_mm * shares[2]
    return (a, b, c, annual_mm - a - b - c)


def halves_as_seasons(
    wet_share: float, regional_climate: str = "temperate"
) -> tuple[tuple[float, float, float, float], tuple[str, str], tuple[str, str]]:
    """#145's wet and dry half-years, as four seasons.

    Each half is split evenly over two seasons. The wet half takes the two seasons the
    region's preset makes wettest (a tie goes to the earlier season), so a temperate or
    mediterranean wet half lands on autumn and winter and a tropical one on summer and
    autumn. Returns the four shares, then the wet pair and the dry pair by name, each in
    `SEASONS` order. Soil reads these exactly as it read the two halves (`rainfall_soil`),
    which is how an old config or world keeps its meaning.
    """
    preset = CLIMATE_CONTEXTS.get(regional_climate, CLIMATE_CONTEXTS["temperate"])
    ranked = sorted(range(4), key=lambda i: (-preset.season_shares[i], i))
    wet, dry = sorted(ranked[:2]), sorted(ranked[2:])
    shares = [0.0] * 4
    for i in wet:
        shares[i] = wet_share / 2.0
    for i in dry:
        shares[i] = (1.0 - wet_share) / 2.0
    return (
        (shares[0], shares[1], shares[2], shares[3]),
        (SEASONS[wet[0]], SEASONS[wet[1]]),
        (SEASONS[dry[0]], SEASONS[dry[1]]),
    )


@dataclass
class WorldConfig:
    """All tunable parameters for world generation."""

    width: int = 200
    height: int = 200
    # How width x height are laid out on the hex grid:
    #   "axial"   q in [0, width), r in [0, height).  The flat-top pixel transform
    #             shears that rhombus, so the drawn map is a leaning parallelogram.
    #   "offset"  odd-q offset column/row.  The drawn map is a rectangle; odd columns
    #             sit half a hex lower than even ones, so the north and south edges are
    #             ragged.  A square needs height about 0.87 * width, since hex columns
    #             are spaced 1.5 hex-sizes apart and rows sqrt(3).
    grid_layout: str = "offset"
    # Which settlement and road model the pipeline runs.  "classic" ranks hexes on
    # habitability and places configured counts; "organic" derives the hierarchy from
    # haulage economics and the count falls out.  A config field rather than only a CLI
    # flag, for two reasons that are really one: a saved world must say which model made
    # it — the reproduction record is seed plus config, and the model changes everything
    # after the terrain — and the organic-only knobs must not be silently ignored because
    # the flag defaulted to classic on the replay.  The CLI flag overrides this.
    model: str = "organic"
    # Sea level is the datum: elevation is metres above it, so it is zero by
    # definition and is no longer a setting. What the map looks like is set by how
    # high the land stands and how deep the sea lies, below.

    # Elevation
    noise_octaves: int = 6
    noise_persistence: float = 0.5
    noise_lacunarity: float = 2.0
    noise_scale: float = 3.0
    domain_warp_strength: float = 0.3
    continent_falloff: bool = True
    continent_shelf_hexes: int = 10
    # Which map edges the sea comes in from.  An edge left out of this list gets no
    # shelf, so the land simply runs off the map there — the world continues past the
    # border rather than ending in a coast.
    continent_falloff_edges: tuple[str, ...] = ("north", "south", "east", "west")
    continent_shelf_variance: float = 0.35
    # The highest ground on the map, in metres above sea level. This is the map's
    # vertical scale and the single most consequential setting for what kind of
    # country it is: 2400 gives real uplands with a little ground above the treeline,
    # 1200 gives downland and hills, 4000 gives an Alpine massif. How much of the map
    # ends up under water follows from this and seabed_depth_m rather than being set
    # directly, which is the honest way round.
    max_elevation_m: float = 1500.0
    # How much of the land lies at each height. The noise is a bell around half the range,
    # with as much ground at 700 m as at 70 m; real land is lopsided, mostly low with a
    # long tail of high ground. Before erosion, the land is ranked by height and each hex
    # given the height at its rank in a log-normal, so every map has these proportions
    # whatever its noise did: lowland, rolling or upland (see ELEVATION_PROFILES), custom
    # (the two settings below), or none to keep the noise as it is. Generated terrain only.
    elevation_profile: str = "lowland"
    # The shape `custom` uses: the most common land height and the median, in metres.
    # Both are of the log-normal before it is cut off at max_elevation_m; a median near
    # the ceiling comes out lower, as the cut trims the tail.
    elevation_profile_mode_m: float = 50.0
    elevation_profile_median_m: float = 150.0
    # How deep the sea floor lies at the map edge, in metres below sea level. A
    # continental shelf, not an abyss — the falloff blends the border down to this,
    # and a shallow shelf makes a gentler coast than a plunge would.
    seabed_depth_m: float = 200.0
    # Land no higher than this beside the sea is coast: the beach, the marsh, the harbour
    # flat. Metres above sea level, so it means the same on any map.
    coast_max_elevation_m: float = 100.0
    # A directional tilt across the whole map, in metres: [east, south]. Positive east
    # raises the eastern edge, positive south the southern one.
    elevation_gradient_m: tuple[float, float] = (0.0, 0.0)

    # Elevation from an image.  Setting a path swaps ImageElevationStage in for
    # ElevationStage, so the terrain comes from the picture rather than from noise.
    # A relative path resolves against the working directory, as `--config` does.
    #   "elevation"  the image is a greyscale heightmap: luminance maps linearly onto
    #                the elevation range, black at the sea floor and white at
    #                max_elevation_m.
    #   "coastline"  the image is only a land/sea stencil.  Heights still come from the
    #                noise, shaped so that land sits above sea level and sea below it,
    #                which makes the drawn coastline the coastline.
    heightmap_path: str | None = None
    heightmap_mode: str = "elevation"
    # Coastline mode only.  Alpha decides land where the image has a meaningful alpha
    # channel; otherwise luminance is compared against this threshold.
    heightmap_land_threshold: float = 0.5
    heightmap_invert: bool = False  # True: the darker side of the threshold is the land
    # Coastline mode only.  The stencil is authoritative by default, so land drawn
    # running off the edge stays land.  Set true to also apply the rectangular edge
    # falloff, which rings the map with sea and guarantees rivers a coast to reach.
    heightmap_coast_falloff: bool = False

    # Terrain classification — bands of gradient, in metres of rise per kilometre.
    # Absolute, not a fraction of the elevation range: the old fractional thresholds moved
    # with the map's vertical scale, so what counted as a mountain was 120 m/km at a
    # 3000 m span and 20 m/km on a 500 m map, where it called rolling downland a peak.
    #   under 30    FLAT        level going: plough it, cart across it
    #   30 to 100   ROLLING     undulating; farmed, and a laden cart manages
    #   100 to 250  STEEP       pack animals, terraces, no wheels
    #   over 250    ESCARPMENT  a break of slope; on foot and with effort
    terrain_rolling_gradient_m: float = 30.0
    terrain_steep_gradient_m: float = 100.0
    terrain_escarpment_gradient_m: float = 250.0

    # Erosion
    # Droplets run per land hex, not per map. A flat count is a different amount of
    # weather depending on map size — at the old 15000 a 32x32 map got 14.6 per hex and a
    # 128x128 got 0.9, which is most of why small maps came out mountainous and the
    # default map came out as barely-touched noise.
    #
    # The dose is what decides whether the map has valleys. Below about one per hex the
    # rivers only scratch a line into the noise: there is no floodplain, and the ground
    # beside a trunk river climbs at a constant 12 m per km with no break of slope. It is
    # also non-monotonic at the low end, because erosion incises before it fills — half a
    # droplet per hex leaves the map *rougher* than none at all.
    # 3.0 is chosen against two things that pull opposite ways. Valleys want erosion:
    # the floodplain appears between 1 and 2 droplets per hex, where the rise beside a
    # trunk river falls from 27 m per km to 4 m. Rain shadow wants relief: the orographic
    # term lifts on elevation above sea level, so wearing the high ground down flattens
    # the moisture contrast — measured windward-to-leeward it falls from 0.37 at the old
    # dose to 0.13 at 15 per hex, taking the dry biomes with it. 3.0 has the floodplains
    # and keeps about three quarters of the shadow; going higher buys level ground at the
    # cost of the map having any dry country at all.
    erosion_droplets_per_hex: float = 3.0
    erosion_inertia: float = 0.05
    erosion_capacity: float = 4.0
    erosion_deposition: float = 0.3
    erosion_erosion_rate: float = 0.3
    erosion_channel_affinity_gain: float = 0.5
    erosion_affinity_update_interval: int = 500
    erosion_delta_min_load: float = 0.15
    # Sediment brought in by a river entering from off the map (tech-debt #119).  The rain
    # droplets start empty on this map's land, so an imported river arrived with the
    # discharge of the catchment it drained beyond the border and none of its load.
    # How much it brings: this depth of its imported catchment's ground (`river_inflow_volume`
    # x land area, in km2), in metres, delivered as sediment.  0 disables.
    erosion_inlet_yield_m: float = 0.4
    # The share of what it still carries that it lays on the floodplain at each reach of
    # its course, a reach being a corner of the drainage, about half a kilometre.  A fixed
    # share, so the load falls away down the course instead of piling where the river first
    # slackens; what is left at the sea fans out beyond the mouth.
    erosion_inlet_drop_fraction: float = 0.01
    # How far out from the mouth the fan may spread, in hexes (1 hex = 1 km).  It fills
    # the nearest water first, up to just under its surface; what does not fit within this
    # is carried out to deep water and recorded in metadata["inlet_sediment_to_deep_m_km2"].
    erosion_inlet_fan_radius: int = 10

    # Channel incision.  The droplets above cut in proportion to slope alone: each carries
    # one unit of water whatever country it drains, which is stream power with the area
    # term set to zero.  Nothing then distinguishes a trunk from the hillslope beside it,
    # so no valley ever deepens below its surroundings, so no channel ever captures its
    # neighbour — and the map comes out as a crowd of unbranched threads running side by
    # side.  Measured before this existed: no seed's network reached third order, and
    # first-order streams outnumbered second by 7 to 1 and worse against Horton's 3 to 5.
    #
    # The fix is the missing term.  Lowering per pass is K * A^m * S^n with A the upstream
    # area in km2 (one hex is one km2) and S the drop to the receiver over one km.  K is
    # not set directly — it is derived from how far a *reference* channel should cut, so
    # the dial below is in metres rather than in a coefficient whose magnitude changes
    # whenever an exponent does.
    erosion_incision_m_per_pass: float = 12.0
    # The exponent that creates the effect.  It is the contrast between what a trunk cuts
    # and what a hillslope cuts, and hence whether capture happens at all: at the default
    # a 500 km2 channel lowers about 22 times as fast as the 1 km2 ground beside it.
    # Zero reproduces the old behaviour of eroding by slope alone.
    erosion_incision_area_exponent: float = 0.5
    # m/n of 0.5 is the textbook concavity.  n = 1 also makes the step linear in
    # elevation, which is what lets the floor against the receiver serve as an exact
    # stability guard; other values can overshoot and need a timestep instead.
    erosion_incision_slope_exponent: float = 1.0
    erosion_incision_reference_km2: float = 500.0  # A_ref: a mid-sized trunk on a 64x64 map
    erosion_incision_reference_slope: float = 0.01  # S_ref: 10 m/km
    # The gap kept above the receiver, in metres.  Incision walks outlets first, so the
    # receiver has already dropped when a cell is reached and this floor never prevents
    # deepening — it only prevents flow being turned back on itself, which is what keeps
    # the surface free of new sinks for hydrology to refill.
    erosion_incision_min_gradient_m: float = 0.01
    # Cap on one cell's lowering in one pass, in metres.  A guard against an inherited
    # cliff, not a parameter of normal operation.
    erosion_incision_max_cut_m: float = 40.0
    # How far a droplet may cut past its own receiver, in metres.  Zero — the droplets'
    # job is transport and roughening, and incision is what deepens valleys.  Non-zero
    # makes droplets punch pits the sink fill then has to span, which buys no capture:
    # capture needs a sustained trunk-to-hillslope contrast, which a point process cannot
    # deliver.  Kept as a knob because the question comes up.
    erosion_droplet_overcut_m: float = 0.0
    # Width of the blur applied after the droplets and before the carve loop, in cells.
    # It takes the per-cell speckle off the droplet field so incision cuts into a clean
    # surface; running before rather than after is what keeps it from damping the notches.
    erosion_smoothing_sigma: float = 0.5

    # Valley widening.  Droplets only incise — each cuts along its own path — so the model
    # carves narrow V-notches and nothing ever widens them.  Real valleys get their width
    # from the channel migrating sideways over geological time, planing the floor flat
    # between bluffs: the Mississippi's floor is tens of km across, the Nile's ten to
    # twenty, and neither was cut by water going straight down.
    #
    # Carving and drainage decide each other — widening a valley moves the water into it —
    # so this runs as a short convergence loop rather than a single pass, recomputing the
    # flow network after each cut.  `valley_width_max` of 0 disables the whole thing.
    valley_carve_passes: int = 3
    valley_width_max: float = 6.0  # Cap on valley half-width, in hexes (1 hex = 1 km)
    valley_width_exponent: float = 0.6  # Discharge -> width; 0.5 is the textbook root
    # The catchment, in km2, at which a valley's half-width reaches `valley_width_max`
    # (1 hex = 1 km, and catchment is counted in hexes, as the incision reference is).
    # Smaller rivers get `valley_width_max * (A / this) ** valley_width_exponent`, and
    # anything larger is held at the cap.  A fixed figure rather than the largest river
    # on the map, because a river's floodplain depends on its own discharge — not on its
    # neighbours', and not on how big a map it was drawn on.  Measured against the
    # largest instead, one river entering from off the map, or one big native trunk on a
    # larger map, narrowed every other belt on the map or took it away altogether.
    valley_width_reference_km2: float = 150.0
    # Rise per hex away from the channel, in metres.  Small but not zero: a floodplain
    # drains toward its river rather than ponding.
    valley_floor_slope_m: float = 2.5
    # How much height the river can plane away per pass, in metres.  This is what stops a
    # valley eating the landscape: a channel cuts a floodplain out of ground near its own
    # level but cannot take down a bluff standing well above it, so anything higher is
    # valley wall and stays.  The fill stops there rather than passing through, which
    # makes valleys self-limiting — pinched in a gorge, broad where the ground is already
    # low.
    valley_max_relief_m: float = 100.0
    # What fraction of the land counts as channel, by discharge.  These are the cells
    # valleys are planed outward from.
    valley_channel_fraction: float = 0.02

    # Alluvium — the loose sediment the erosion model already moves and used to throw
    # away.  Every droplet that deposits is laying down silt somewhere, and where that
    # silt ends up is the difference between farmland and the rock it washed off; the
    # quantity was being computed and discarded on the same line.  Recorded as a depth in
    # [0, 1] relative to the map's own richest ground, since nothing here carries real
    # soil units.
    #
    # `alluvium_floodplain_gain` is the second source and the larger one: ground planed
    # flat by a wandering channel is floored with what that channel left behind, which is
    # why floodplains are farmed and the hills above them are grazed.  Vertical deposition
    # alone misses it entirely — a meander belt is built by the river moving sideways, and
    # the net elevation change over a pass can be nil.  0 leaves only droplet deposition.
    alluvium_floodplain_gain: float = 1.0
    # Blur applied before normalising, in cells.  Droplet deposition is a point process
    # and lands speckled; soil is not.  0 disables.
    alluvium_smoothing: float = 1.0
    # Applies to the droplet term only, which arrives in elevation units and has to be
    # brought onto the same [0, 1] as the belts before the two are added.  This is the
    # depth treated as full — a quantile rather than the maximum, which is a single cell
    # at the front of one delta and would flatten every floodplain on the map against it.
    alluvium_quantile: float = 0.98

    # Hydrology
    # A channel forms where enough water passes to keep one open. Discharge is
    # catchment area times runoff depth, so this is in km2 x mm — the product of the
    # two. It replaced a threshold that was really a rank: the top 5% of land by
    # accumulation, which gave every map the same 5.6% of its land under channel
    # whether it was desert or rainforest.
    #
    # This is also the dial that decides whether the drainage *network* is a network at
    # all, which is not obvious from the name.  A basin can only show as many Strahler
    # orders as its area will divide into channel-sized pieces, so the ratio of basin to
    # threshold sets the branching, and at 20,000 (42 km2 at temperate runoff) the ratio
    # on a 64 km map was about five: no seed's network reached third order and first-order
    # streams outnumbered second by nine to one, against Horton's three to five.  The map
    # came out as unbranched threads running seaward side by side.
    #
    # 6,000 is 12.5 km2, which by the humid-temperate regional curve (W = 2.5 * A^0.4) is
    # a channel about 7 m across and knee deep — a watercourse a cart has to ford, not a
    # ditch.  It is the largest value that puts every seed at third order with N1/N2 back
    # inside Horton's band, and it leaves 88% of the land dry.  The old default was not
    # drawing big rivers either: 42 km2 is 11 m across, and the largest river a 64 km map
    # raises drains 204 km2 and runs 21 m wide.
    channel_min_discharge: float = 6000.0
    # How water picks its way downhill. Each hex drains to one of its lower neighbours at
    # random, weighted by the drop to it raised to this power: 0 is any downhill neighbour
    # alike, 1 in proportion to the drop, and 8 or more is all but always the steepest.
    # Pure steepest descent drew the rivers across flat ground as ranks of straight
    # parallel lines, because on a flat every hex agrees on which way is down; a little
    # chance lets neighbouring streams wander into each other and join.
    river_wander_exponent: float = 1.0
    # How high a corner stands between its three hexes. Water runs corner to corner, and a
    # corner sits at the floor — the lowest of its hexes — plus this share of the way to
    # their mean. At 0 all six corners of a valley-floor hex sit at the floor's height, so
    # a level lane runs a hex out from every river and a tributary follows it for miles
    # beside the trunk instead of joining it: a fifth of all tributaries ran more than 5 km
    # within 2 km of their trunk. 0.25 lifts the corners against the valley side and
    # halves that, leaving mostly the parallel drainage of broad plains, which is real.
    corner_floor_blend: float = 0.25
    # Rain the ground and its plants take before anything runs off. Evapotranspiration
    # rises with temperature — that is most of what it is — so it is expressed as a base
    # plus a rate per degree rather than a flat figure. A flat one gave a boreal region
    # the same runoff as a desert, when cold country in fact sheds nearly all its rain;
    # that is why the taiga is full of rivers on modest rainfall.
    #   boreal      1 C   ->  80 mm taken of 450  ->  370 mm runs off
    #   temperate  10 C   -> 350 mm taken of 800  ->  450 mm
    #   arid       21 C   -> 680 mm taken of 200  ->  nothing but the floor
    evapotranspiration_base_mm: float = 50.0
    evapotranspiration_per_c_mm: float = 30.0
    # A floor on runoff, so even a desert drains its largest valleys after a storm
    # rather than having no watercourses at all.
    min_runoff_mm: float = 25.0
    # Runoff above which flat ground beside a river waterlogs into bog or marsh. A
    # runoff test rather than a rainfall one: peat forms in cold country on modest rain,
    # because so little of it evaporates away again.
    wetland_min_runoff_mm: float = 300.0

    # How much the rain shadow shapes the rivers.  The wind drops its moisture climbing a
    # range and arrives dry on the far side, and this decides whether the water reflects
    # that: 0 rains evenly on every hex, 1 takes the orographic pattern at its word, so a
    # catchment behind mountains raises smaller rivers and a lake there is likelier to
    # evaporate away than to overflow.  The map's total rainfall does not change with this
    # — only where it falls.  Below 1 because the pattern only models rain wrung out by
    # lift, and taken literally it leaves every plain a desert.
    rain_shadow_strength: float = 0.5

    # Rivers that enter from off the map.  The grid is a region, not a world, so a river
    # may well have gathered its water beyond the border.  An inlet is a border land hex
    # whose own terrain already descends inland; it is seeded with a catchment it did not
    # earn on this map, which makes it arrive already wide instead of starting as a
    # trickle at the edge.  0 disables, and the map drains outward only.
    river_inflow_count: int = 2
    # Size of that off-map catchment, as a fraction of the map's own land area.  Relative
    # rather than absolute so the same value means the same thing on any grid size: 0.15
    # is a river carrying half again what the largest wholly-on-map river would.
    river_inflow_volume: float = 0.15
    # Minimum spacing between inlets, in hexes.  Without it the best few candidates are
    # usually the same valley mouth, and the map gets one river drawn three times.
    river_inflow_min_separation: int = 6
    # Which edges water may arrive from.  Narrowing it puts the off-map highlands on a
    # chosen side: ("west",) means every river from beyond the border enters in the west.
    river_inflow_edges: tuple[str, ...] = ("north", "south", "east", "west")
    # How strongly to prefer an inlet whose water then crosses the map, over one that
    # ducks back off it a few hexes later.  Exponent on the length of the course an inlet
    # would take, so 0 ignores length entirely and higher values concentrate the choice
    # on the longest course available.
    river_inflow_length_bias: float = 2.0
    # Shortest course worth importing a river for, as a fraction of the longer map
    # dimension.  Weighting alone still leaves stubs, because the separation rule can
    # leave nothing but stubs to choose from once the first inlet is placed — and a river
    # that enters the map and leaves it four hexes later reads as a mistake rather than as
    # geography.  A map that offers nothing longer gets fewer rivers than
    # `river_inflow_count` asks for, which is the honest outcome; 0 disables the floor.
    river_inflow_min_length: float = 0.1
    river_flow_continuous: bool = False  # True: river_flow on all draining land hexes
    moisture_bleed_passes: int = 0  # 0 = flat river bonus (default); >0 = elevation-gated bleed
    moisture_bleed_strength: float = 0.3

    # Lake drainage
    lake_chaining: bool = True  # Let a lake spill into a strictly lower lake, not only the sea
    endorheic_marsh_radius: int = 1  # Shore band (hexes) turned to wetland around a closed basin
    # A closed hollow on land — ground that water can only leave by filling it to its lowest
    # rim — holds a lake when it is at least `lake_min_hexes` across and `lake_min_depth_m`
    # deep at the rim, and the region sheds at least `lake_min_runoff_mm` a year to fill it.
    # The lake stands at the rim, so it overflows there and a river leaves it. Without this
    # the hollow was filled flat for routing only, and every river crossing it ran in a
    # straight line to the one exit.
    lake_min_hexes: int = 20
    lake_min_depth_m: float = 5.0
    lake_min_runoff_mm: float = 50.0
    # A hollow too small or shallow for a lake, but at least this deep, is tagged `hollow`
    # and waterlogs to wetland where the closed-basin marsh rule allows (rain and treeline).
    hollow_wetland_min_depth_m: float = 1.0
    # Below this much annual rainfall a closed basin evaporates to a salt pan rather
    # than holding a marshy shore.
    endorheic_marsh_min_precip_mm: float = 300.0
    # Whether a basin is closed is a water balance, not a shape: it overflows when the
    # rivers reaching it plus the rain on its surface exceed what evaporates off that
    # surface.  Evaporation is the potential evapotranspiration the runoff model already
    # computes from the region's temperature, which is why no separate per-climate figure
    # is needed here; this scales it.  Above 1 closes more basins, and 0 makes every basin
    # with any inflow at all overflow.
    #
    # It replaced a test that was not a water balance at all: a basin was called closed
    # when path-finding happened to fail to route it to the sea, so a dry basin with an
    # easy saddle drained while a wet one ringed by hills did not — backwards on both
    # counts.
    endorheic_evaporation_scale: float = 1.0

    # Climate
    # The map is a region, not a world: 500 km at 1 hex = 1 km is about 4.5 degrees of
    # latitude, some 3 C of mean annual temperature.  Altitude does far more than that
    # over the same distance — 3000 m of relief is nearly 20 C — and rain shadow more
    # again.  So the region has one climate, named here, and the variety inside it comes
    # from terrain: elevation via the lapse rate, and moisture via the orographic term.
    # This is what stops the biome mix from being an accident of the average elevation.
    regional_climate: str = "temperate"
    wind_direction: tuple[float, float] = (1.0, 0.0)
    # Mean annual temperature at sea level, in degrees Celsius. None takes it from
    # regional_climate. Real degrees rather than a 0-1 axis, so a threshold set against it
    # means what it says and cannot shift when the axis is reinterpreted.
    mean_temperature_c: float | None = None
    # Degrees between the pole-ward and equator-ward edges. Negligible across a region:
    # 128 km is about a degree of latitude, worth a few tenths of a degree.
    latitude_temp_range_c: float = 0.0
    # The environmental lapse rate: how fast air cools with height. 6.5 C/km is the
    # standard figure, and being a real rate it stays right whatever the map's relief.
    lapse_rate_c_per_km: float = 6.5
    orographic_strength: float = 2.0
    # How much of its moisture deficit the air makes back over each kilometre it travels,
    # by evaporation from the ground it crosses. Without it the orographic sweep is a
    # one-way drying and the far side of the map gets no rain at all: a rain shadow would
    # extend from the first hill to the border rather than being the local feature it is.
    # At 0.08 the air is most of the way recovered after twenty kilometres or so.
    moisture_resupply_per_hex: float = 0.08
    # A flat bias in millimetres a year, added after the pattern is anchored. Positive
    # wets the whole region, negative dries it.
    base_precip_mm: float = 0.0
    # Mean annual precipitation over land, in millimetres. None takes it from
    # regional_climate. The orographic pass gives a relative wet/dry pattern — which
    # slopes catch the rain and which sit in a shadow — and this says what that pattern
    # is worth in real rainfall.
    mean_precip_mm: float | None = None
    # Each season's share of the year's rain, in `SEASONS` order (spring, summer, autumn,
    # winter: March to May, June to August, September to November, December to February).
    # Four figures of at least 0 that sum to 1. None takes them from regional_climate.
    # Annual rainfall says how much water a place gets and this says when, which for farming
    # decides as much as how much. ClimateStage splits each hex's rain into the four
    # (`Hex.season_precip_mm`), and soil reads them against a quarter of the annual rainfall
    # bands: the dry arm — is there water enough for a crop? — reads the seasons the crops
    # grow in (`growing_seasons`), and the wet arm — is the ground leached and waterlogged?
    # — reads the wettest season. At an even 0.25 each, every season is a quarter of the
    # year and soil reads exactly the annual bands, so a year without seasons comes out as
    # it did before seasons existed.
    #
    # Each climate's figures are three-month totals from the long-run monthly normals of
    # the places it is named after, rounded, and the history is why they matter:
    #
    #   temperate      .22 .24 .28 .26  Atlantic Europe: London, Paris, the Low Countries.
    #                                   Rain in every month with a mild autumn-winter peak.
    #                                   No season is short of water, which is how the open
    #                                   fields ran a winter and a spring crop side by side
    #                                   and kept stock on the meadow all summer.
    #   mediterranean  .22 .06 .32 .40  Athens (.20 .05 .32 .43) and Seville (.23 .03 .33
    #                                   .41), with Rome (.24 .11 .37 .27) wetter in summer
    #                                   and autumn. Winter wet, summer all but rainless. The
    #                                   winter wheat and barley grow on the winter rain, but
    #                                   the summer drought burns off the pasture and
    #                                   anything sown in spring, so arable was a thin
    #                                   biennial fallow and the flocks walked to the hills
    #                                   for summer grass: the transhumance of the Castilian
    #                                   Mesta, the Apulian tratturi and the Provencal
    #                                   drailles.
    #   arid           .22 .02 .20 .56  The winter-rain desert c. 1800 Europe traded across:
    #                                   the Maghreb, Egypt and the Levant. Amman's year is
    #                                   .22 .00 .15 .63; the little rain there is comes in
    #                                   the cool months and none in the heat. That is why
    #                                   the desert margin is herded rather than ploughed.
    #   tropical       .15 .44 .37 .04  The monsoon, and the one preset that is one: rain
    #                                   bunched into two ADJACENT seasons, then a long dry.
    #                                   Saigon (.15 .46 .36 .03) and Bangkok (.22 .39 .37
    #                                   .02), whose 1,750-2,000 mm a year is this preset's
    #                                   mean: mainland South-East Asia, the rice country of
    #                                   the Mekong and the Chao Phraya. The south-west
    #                                   monsoon breaks in May, peaks through the summer and
    #                                   is still raining hard in September and October; the
    #                                   dry north-east monsoon follows from December. India
    #                                   is the same shape bunched harder (all India near
    #                                   .11 .62 .24 .03, Bombay .01 .82 .17 .00), and so is
    #                                   West Africa's savanna. The rains are the growing
    #                                   season and they leach the ground as they come. The
    #                                   other monsoon shape is two OPPOSITE rainy seasons:
    #                                   East Africa's long rains (March to May) and short
    #                                   rains (October to December), Nairobi near .47 .07
    #                                   .24 .22 with crops in spring and autumn. Set that
    #                                   here, or an equatorial rainforest's even year.
    #   boreal         .15 .40 .28 .17  Continental taiga rains in summer (Yakutsk .14 .50
    #                                   .23 .12), Scandinavia less sharply (Oslo .18 .31 .33
    #                                   .18). The cold caps boreal soil at MARGINAL whatever
    #                                   falls.
    #
    # Which seasons the crops grow in is the other half of the question, and it is
    # `growing_seasons`.
    season_shares: tuple[float, float, float, float] | None = None
    # The season or seasons the crops grow in, by name from `SEASONS`. None takes them from
    # regional_climate. The dry arm of the soil rule reads the rain of these seasons: where
    # they are dry ones, the drought falls on the crop; where they are wet ones, the dry
    # season is the cool or fallow one, when nothing is in the ground to fail.
    #
    #   mediterranean  spring, summer   The spring the winter cereal fills its grain in, and
    #                                   the summer the pasture and anything sown in spring
    #                                   must last through on the winter's water banked in
    #                                   the ground (`soil_water_carryover`). That is why it
    #                                   came out a country of biennial fallow and
    #                                   transhumance.
    #   temperate      spring, summer   Crops grow and ripen in the summer half, which in
    #                                   Atlantic Europe is the slightly drier one. It makes
    #                                   little difference: no season is short.
    #   arid           spring, summer   The winter-rain desert's rain is gone by the heat. A
    #                                   Sahel-type desert, with its rain in a summer monsoon
    #                                   the millet is sown into, wants its shares moved to
    #                                   summer and autumn and its crops with them.
    #   tropical       summer, autumn   The main rice crop is transplanted into the rains in
    #                                   June and July and harvested as they end, in November
    #                                   (India's kharif crop keeps the same calendar). The
    #                                   dry season is the winter and spring, when the fields
    #                                   stand empty, so its drought costs no crop.
    #   boreal         summer           The taiga's crop season is June to August; its winter
    #                                   falls as snow that lies until spring and melts into
    #                                   the ground the crop is sown in. Read the snow months
    #                                   here and a subarctic map loses its markets to a
    #                                   drought that is really a snowpack.
    #
    # The ground banks some of the wettest season's water and gives it back in the driest
    # (`soil_water_carryover`), so a growing season that is the driest reads with that
    # water added: the Mediterranean summer lives on the winter. A crop growing in the rains
    # reads them as they fell, so at equal rain a climate that grows in its wettest seasons
    # never ploughs worse than one that grows in its driest.
    growing_seasons: tuple[str, ...] | None = None

    # ---- Haulage economics -------------------------------------------------
    # The ranges the settlement hierarchy is built on.  Each is a *travel-cost* budget,
    # not a distance, so terrain shortens it: at 1 hex = 1 km these are calibrated to give
    # the historical figure on flat ground, and less across hills.
    #
    #   rural_field_radius  ~2 km   the daily walk out to the fields.  Chisholm: cropping
    #                               intensity falls off past ~1 km, land past 3-4 km is
    #                               grazing or waste, and by ~5 km founding a daughter
    #                               settlement beats continuing to walk.
    #   market_day_radius   ~10 km  out to market, business done, and home inside a day.
    #                               Bracton held markets should stand 6 2/3 miles apart,
    #                               being a third of a twenty-mile day out and a third
    #                               back; English market towns do cluster at 10-15 km.
    #   haulage_range_land  ~40 km  bulk grain overland before the team has eaten the
    #                               cargo.  The softest number here — what is actually
    #                               well attested is the ratio below, not this absolute.
    haulage_range_land: float = 40.0
    # Diocletian's Price Edict prices land carriage at 28-56x sea and 6-11x river for the
    # same tonne-kilometre (Duncan-Jones: sea 1, river 4.9, wagon 28, pack animal 56).  This multiplier is why large pre-industrial cities sit on
    # navigable water and inland ones stay small: nothing gates a city, water simply
    # extends what can feed it.
    haulage_range_water_mult: float = 15.0
    # What it costs to get a cargo onto the water and off again, charged once at each
    # land-water transition and expressed in the same units as `haulage_range_land`.
    #
    # Without it the sea is a teleport. Water at a fifteenth the cost per hex means that
    # once a cargo is afloat it can cross the whole map for almost nothing, so every
    # coastal market reaches every other one and the tier flattens: 55 of 74 markets
    # reachable from each, and no port distinguishable from any other. A quay is real
    # capital — wharfage, lighters, the risk — and charging it is what makes a short hop
    # not worth the trouble while a long haul plainly is. That asymmetry is the shape of
    # pre-industrial trade, and it is why a few great ports emerge rather than a coastline
    # of equals.
    haulage_transship_cost: float = 4.0
    # The same charge where the water is a navigable river or a lake: a barge ties up at a
    # bank, where a sea-going ship wants a harbour. A cataract portage is two of these. At
    # 1.0 portage trade runs 2-6 times what it does at the sea charge on seeds 42/7/3.
    haulage_river_transship_cost: float = 1.0
    # river_flow at or above which a river floats a boat. Below it a river is something
    # you ford, not something you ship grain down.
    # Discharge at which a river will float a boat, in the same km2 x mm as
    # channel_min_discharge. Well above it: most of a drainage net is wadeable
    # headwater, and only the trunk carries cargo.
    # Discharge at which a watercourse floats a barge, in km2 of catchment times mm of
    # runoff. 150,000 admitted only the top 1% of river hexes on a 128x128 map — 25 of 887 —
    # so "navigable river" was effectively a synonym for "the last few hexes before the
    # sea", and a river port could not exist. Real lowland rivers are navigable a long way
    # up: the Thames some 200 km, the Severn and the Rhine further. 60,000 is about the
    # upper quartile of river discharge here and gives 236 navigable hexes, which is a trunk
    # navigable through the lower half of its length rather than at its mouth alone.
    navigable_min_discharge: float = 60000.0
    # Metres a barge-sized river falls through one hex before it is a cataract: no boat
    # passes, cargo portages round it, and the fall drives mills. 20 m/km is a 2% gradient,
    # strong rapids at a kilometre to the hex; about 15% of barge-sized river hexes on a
    # temperate map reach it once `elevation_hypsometry_exponent` has laid the lowland flat.
    # 0 turns cataracts off.
    cataract_min_drop_m: float = 20.0
    # White water on a smaller river: a river draining at least rapids_min_catchment_km2
    # that falls rapids_min_drop_m or more through one hex is tagged `rapids` and drawn as
    # white water. Only drawn; boats and crossings are unaffected. 0 turns rapids off.
    rapids_min_drop_m: float = 10.0
    rapids_min_catchment_km2: float = 200.0
    # What leaves the farm: not only what the household sells, but the rent, the tithe and
    # the dues, all of which end up feeding somebody in a town. Sizing markets off the
    # *surplus* rather than the production is why the tier ratios come out right without
    # target counts anywhere.
    #
    # It became load-bearing when the countryside got a population of its own, because it
    # is now the one number setting the ratio between the two:
    #
    #     town  = s       * sum(food * haulage weight) * people_per_food
    #     rural = (1 - s) * sum(food)                  * people_per_food
    #
    # so `rural / town = (1 - s) / (s * mean weight)`, and the mean haulage weight over a
    # catchment is about 0.31. The default 0.40, with `yield_multiplier` 1.7, is England
    # c. 1800: 25% of the people in market towns of any size, against 27.5% in towns over
    # 5,000 in the 1801 census (Wrigley). 0.32 is England c. 1300, 16% against ~15% (Dyer);
    # 0.20 gave 7%, too rural for any period, and it could not be fixed with
    # `people_per_food` because that scales both sides at once. It also plants markets,
    # since siting counts surplus: 0.40 gives ~104 on a 128x128 map against ~85 at 0.32.
    marketable_surplus_fraction: float = 0.40
    # Naismith's rule: this many metres of ascent cost as much as one hex of level
    # ground. Catchments are walked, not engineered, so they use this rather than
    # road_delta_elevation_per_hex, which prices a graded road and is five times stricter than a
    # walker has any reason to be.
    travel_ascent_per_hex: float = 125.0

    # ---- River crossings ---------------------------------------------------
    # A river is not uniformly crossable. Most of its length is an obstacle; a few places
    # are not, and those places are why towns sit where they do. Crossings are settled
    # before anything is built, so a bridging point can be the reason a market grows there
    # rather than a consequence of one.
    #
    # Fords are physical and free: shallow braided water anyone can wade. What makes a
    # reach shallow is small discharge over a slack bed — a steep reach of the same river
    # is a gorge, and a large one is deep whatever its bed is doing.
    # Catchment area, in km2, at or below which the water can be waded. A physical
    # figure and comparable between maps, unlike river_flow, which is normalised against
    # the largest accumulation present and so is a rank rather than a quantity. A stream
    # draining a few tens of km2 is ankle deep and a step across; one draining thousands
    # is not.
    ford_max_catchment_km2: float = 60.0
    # Local relief, in metres, that doubles how hard a reach is to get across. Fast water
    # takes your feet from under you whatever its depth, and at a kilometre to the hex it
    # is the approaches rather than the span that defeat a bridge — both scale with how
    # steep the ground is, so relief makes a reach behave like a bigger river for fording
    # and for building alike. A floodplain has a few metres of it; a gorge has hundreds.
    crossing_relief_m: float = 60.0
    # A bridge is capital, so it appears only where enough traffic will use it: the
    # surplus a site needs within reach, per multiple of the widest wadeable span. A river
    # twice that width needs twice the traffic to be worth the structure. This is
    # road_river_crossing_base's idea doing its proper work — a threshold a particular
    # site either clears or does not, rather than a toll charged along every watercourse.
    # Nobody bridges to nowhere.
    bridge_pressure_per_span: float = 3.0
    crossing_pressure_radius: int = 6  # how far either bank is searched for that surplus
    crossing_min_separation: int = 4  # nobody builds two bridges within sight of each other
    # A ford makes a bridge within `crossing_min_separation` needless only over water at
    # least this fraction of its own catchment: a brook's ford gets nobody over the trunk.
    ford_serves_bridge_fraction: float = 0.5
    # The rare slack reach of a river too big to wade that can be waded all the same: any
    # side up to this span (1.0 is the wading limit) is a ford, the easiest first, never
    # two within `rare_ford_separation` hexes. 1.0 turns them off.
    rare_ford_max_span: float = 1.6
    rare_ford_separation: int = 15
    # Getting across away from a crossing, per multiple of the wadeable span, charged once
    # on the step across a river side. Deliberately has no fixed term, unlike
    # road_river_crossing_base: that base is the capital of building a bridge, and somebody
    # walking to market pays no capital — what stops them is how much water is in the way.
    # Both are twice what they were when a river filled a hex and a walker paid going in and
    # again coming out.
    travel_ford_cost: float = 16.0
    crossing_use_cost: float = 1.0  # using an existing ford or bridge

    # Biome thresholds
    # The mean annual temperature at which trees stop, in Celsius. The treeline is not a
    # height — it is a temperature, and the height it happens to fall at follows from how
    # warm the region is and how fast air cools with altitude. That is why it stands at
    # about 1800 m in temperate country, some 500 m in the subarctic, and above 4000 m in
    # the tropics. A fixed altitude could not say any of that, and a fraction of the
    # elevation range said the opposite: it gave every map the same share of alpine ground
    # however low its hills.
    #
    # -2 C rather than the 1 C first set here, for two reasons. It is the better figure:
    # treelines sit near -1 to -2 C mean annual in the Alps and in Scandinavia, and
    # Siberian larch grows a great deal colder than that, so 1 C put the line too low
    # everywhere. And 1 C collided exactly with the boreal region's own mean of 1 C, which
    # put its treeline at sea level — the alpine test runs before every temperature rule,
    # so a boreal map came out as bare rock from shore to shore with no boreal forest
    # anywhere in it, and supported five settlements on 16 000 hexes.
    biome_treeline_temp_c: float = -2.0
    # The mean annual temperature at which continuous plant cover stops, in Celsius —
    # the snowline, the second of the two lines that divide cold country. Between the two
    # is tundra: treeless, but vegetated, and it is most of what stands above the treeline
    # in the subarctic. Only above the snowline is ground actually barren, and that is
    # ALPINE.
    #
    # -8 C is about where the climatic snowline falls in the Alps and in Scandinavia,
    # near 3000 m. It is deliberately colder than anything 1500 m of relief can reach, so
    # a default map has no permanent snow on it at all — which is correct, since a
    # temperate range 1500 m high has no glaciers either. Raise max_elevation_m towards
    # 2400 and bare peaks appear on their own.
    biome_snowline_temp_c: float = -8.0
    # Mean annual temperature bounding the cold and warm biome bands, in Celsius. Taiga
    # gives way to broadleaf woodland around 5 C; the warm band begins where subtropical
    # vegetation takes over, around 18 C.
    biome_cold_temp_c: float = 5.0
    biome_warm_temp_c: float = 18.0
    # Annual rainfall bounding the dry and wet biome bands, in millimetres. Below about
    # 400 mm you get steppe and desert; above about 1000 mm, closed wet forest.
    biome_dry_precip_mm: float = 400.0
    biome_wet_precip_mm: float = 1000.0
    # Annual rainfall at which ground is drowned for farming — leached, waterlogged, and
    # worth nothing. The wet arm of the agricultural curve falls to zero here. It used to
    # fall away to a normalised 1.0, which was the ceiling of the old moisture scale
    # rather than anything about growing food.
    food_drowned_precip_mm: float = 3000.0

    # Settlements — the classic model (ranked placement against fixed counts)
    city_min_separation: int = 20
    town_min_separation: int = 8
    target_city_count: int = 6
    target_town_count: int = 24

    # ---- Settlements: the haulage model ------------------------------------
    # Counts here are emergent, not configured.  What is set is how far people travel and
    # how poor a site may be before nobody bothers; the map decides how many result.

    # The rural surface. The countryside is a continuous productive surface rather than a
    # list of hamlets: a market's draw is the surplus of its catchment, and integrating
    # over the food field gives the same number as enumerating ~900 hamlets on a 128x128
    # map, almost none of which would carry military or administrative weight.
    rural_field_radius: float = 2.5  # the daily walk to the fields; sets cultivated extent
    # People fed per unit of food, and now the one scale factor for the whole population of
    # the map — settlements and countryside alike, which is what makes the two reconcile by
    # construction rather than by calibration.
    #
    # Set from the rural side, because that is where there is a figure to hit: 80 puts a
    # temperate 128x128 map at 58-59 people per km2 at the 1.7 default yield_multiplier
    # (seeds 42 and 7), against 59 in England and Wales's 1801 census, and at 32 at 1.0;
    # England in 1290 was 31-36 (Campbell 2008; Broadberry et al. 2015), or 38-46 on the
    # older 5-6M estimates. The 96x96 mainland `test_land_use` builds reads 54.
    #
    # It is the density control, and the only one: it moves every population in proportion
    # and nothing else — not the market count, not the clearing, not the rural share. That
    # is why it, and not a separate rural figure, is what was retuned when siting moved
    # onto the day-reach (#117) and markets came to clear more of the land: a rural-only
    # scale would have pushed the towns' share of the people past what any pre-industrial
    # census shows, and broken the reconciliation below. It was 145 before that move, 180
    # until `elevation_hypsometry_exponent` laid most of the land low — flat ground farms
    # better, and density rose by a quarter — and 400 when it sized settlements alone and
    # nothing else read it, when the countryside came out at 88 per km2, which is Belgium
    # in 1900.
    #
    # The market towns that follow have a median near 1,100 and a largest of 20,000-30,000
    # on that 128x128 map. Most English market towns were smaller: England had some 1,750
    # market grants by 1300 (Letters' Gazetteer) and most were villages with a charter, at
    # 300-1000 people. The map counts fewer, larger markets than that, so its median sits
    # above theirs.
    people_per_food: float = 80.0

    # Market centres. A market goes where it can gather the most surplus inside a day's
    # return — central-place logic with a real transport cost rather than an abstract one.
    market_day_radius: float = 10.0
    # A suppression disc only, to stop two markets sharing a hexside. Real spacing comes
    # from competition for surplus, which is what makes it dense on rich ground and sparse
    # on poor — a fixed separation cannot express that.
    market_min_separation: int = 5
    # The one density knob, replacing target_city_count and target_town_count both: stop
    # planting once the best remaining site scores below this. Calibrated to ~70-85 markets
    # at 128x128 (first set against ~700 English markets in ~130,000 km2, an eighth of which
    # is ~87; Letters' Gazetteer puts market grants by 1300 nearer 1,750, though many never
    # traded, so the true count is uncertain and this may run sparse): on a temperate map with continent_falloff_edges = ("south",), seeds 42/7/3/11/19
    # give 74-81 markets — one per ~205 km2 of land, which is a 15 km lattice, with each
    # market about 10 km from its nearest neighbour. Those two figures bracket Bracton's
    # 6 2/3-mile rule read as a third of a day out and back, and observed English market
    # clustering at 10-15 km. They differ because markets cluster on good ground rather
    # than tiling evenly, so quote whichever one the question is actually about.
    #
    # It is an absolute threshold on gathered surplus, not a target, so density follows the
    # land with no further machinery: the same 14.0 yields 9 markets on an arid map and 74 on
    # a temperate one, monotone in mean food per land hex, while median market population
    # stays flat across every climate.  Fertility decides how *many* markets a region carries,
    # not how big each one grows.
    # Raised from 14.0 with `habitability_harbour_bonus`, then to 24.0 with the soil model:
    # planting scores are surplus, so they scale with `marketable_surplus_fraction`, and
    # that went 0.20 to 0.32.
    #
    # Lowered to 20.8 when siting moved onto the day-reach (#117). A site is now scored on
    # the ground its catchment actually walks, at the weight it will be sized on, rather
    # than on a plain ring disc that ran about four times the real gather — so the number
    # changed units. Every acceptance test passes from 19.9 to 21.3. The bottom edge is
    # `test_wood_survives_between_the_markets` on the 96x96 mainland (9.8% wooded at 19.8,
    # against a 10% floor); the top is the arid village on `test_chokepoints`' thin-country
    # map. 20.8 rather than the middle of that, because the five-climate reference counts
    # boreal above tropical (4 or 3 against 2) from 19.9 to 20.65 — inside the tie tolerance
    # `test_market_count_tracks_the_surplus_on_offer` allows, but an inversion all the same
    # — and are strictly in order of food from 20.7 up. Rural density bounded the bottom
    # until `people_per_food` was recalibrated from 145 to 80; it no longer binds anywhere
    # in the window. A terrain change that moves either end will want it re-swept.
    # On a temperate 128x128 map with continent_falloff_edges = ("south",) it plants
    # 115-125 markets across seeds 42/7/3/11/19, against 30 on an arid one.
    #
    # One consequence worth knowing, because it is a real feedback and not a rounding
    # effect: lowering this raises the *rural* population as well as the count, and thins
    # the wood. More markets mean more catchments, more catchments mean more ground
    # cleared, and cleared ground feeds more people than the wood it replaced — 54.4 per
    # km2 and 11.5% wood at 20.8 against 56.2 and 9.8% at 19.8 on the 96x96 test mainland.
    # Settlement improves the land, which is what the assarting centuries actually did.
    market_viability_floor: float = 20.8

    # Chokepoints: the tier below the market, founded on bridgeheads and passes that carry
    # real traffic. Which road counts as real. A bridge on a farm track is a plank, not a
    # town — the capital that builds a village at a crossing is only laid out where enough
    # traffic uses it, which is the same argument `crossing_min_pressure` makes about the
    # bridge itself one tier down.
    chokepoint_min_road_tier: str = "secondary"
    # A suppression disc, and it also holds these off existing settlements: a bridge on a
    # market town's doorstep is the town's bridge whatever the arithmetic says.
    chokepoint_min_separation: int = 2
    # The smallest village worth founding, in food units — the same shape as
    # `market_viability_floor` one tier up, an absolute threshold on gathered surplus
    # rather than a target count. Multiply by `people_per_food` to read it as people: 0.30
    # is 24, and the floor is applied to the real catchment draw so that relation holds
    # exactly.
    #
    # That is hamlet scale rather than village scale, and deliberately, because it is what
    # a bridgehead settlement was. It also has to be, for a reason worth recording: this
    # tier lives on *residual* surplus, and the residual thinned when the soil model raised
    # the market count from 65 to 76 on the same map. Denser markets leave less behind. At
    # a floor of 0.55 — a hundred people, the figure this used to mean — a temperate map
    # grows exactly one village, and a tier with one member is not a tier.
    #
    # What is gathered here is *residual* surplus — what the markets did not take — over
    # `rural_field_radius` rather than the market day return, so the number is not
    # comparable with the floor above it. Reading the residual is what stops the tier
    # double-counting the one above: a village on a market's doorstep finds nothing left
    # and is not founded, with no rule anywhere saying villages may not stand near markets.
    #
    # It is not the density knob the market floor is, and cannot be. `chokepoint_min_road_
    # tier` decides how many candidates there are at all, and on a temperate map only about
    # twenty ground features clear it; this only says which of those are worth a glyph.
    chokepoint_min_draw: float = 0.30

    # How much *other markets'* surplus must be able to reach a town before it is a city.
    # The one density knob for the tier above the market, and the same shape as the floor
    # below it: an absolute threshold on what can be gathered, not a target count, so a rich
    # coast grows several cities and a landlocked desert grows none.
    #
    # Distinct from `market_viability_floor` in what it measures. A market gathers a
    # countryside inside a day's cart; a city gathers *markets*, over `haulage_range_land`
    # with water counting fifteen times — which is why the number is not comparable to the
    # floor and has to be calibrated on its own.
    #
    # It is *not* scale-free, and unlike `market_viability_floor` it was never going to be.
    # A market's catchment is bounded at `market_day_radius` whatever the map, so the same
    # floor means the same thing at any size. A city's reach runs along water, and a bigger
    # map has more coastline inside it: the best draw goes 30.8 at 64x64, 39.2 at 96, 97.7
    # at 128 and 179.0 at 192, because the markets within bulk reach go 15, 14, 31, 51. That
    # is right rather than convenient — a port on a long coast commands more trade than one
    # on a small island — but it means a small map grows no cities at this value, and that
    # this figure belongs to a 128x128 world.
    city_min_draw: float = 40.0
    # Share of its surplus a market ships to the cities, split between them by pull (below).
    # It also caps what a candidate counts towards promotion, nearest markets first: at 1.0
    # the first city promoted claimed half the map and the rest were sized on leftovers.
    city_draw_share: float = 0.7
    # How hard the best-paying city pulls a market's grain away from the others. Each city's
    # pull is its size times the share of the cargo that survives the haul, and a market
    # splits its shipment in proportion to pull raised to this power: very high sends it all
    # to the best-paying city, 0 splits it evenly.
    city_pull_sharpness: float = 1.25
    # Rounds of that split, each pulling with the sizes the last produced: pull follows size
    # and size follows pull, which is how a capital comes to dominate. 1 pulls with the
    # founding sizes alone, when every candidate is a market of a few hundred.
    city_pull_rounds: int = 4
    # Manufactured goods between the cities: each puts this share of its people's worth
    # into trade, split between the cities in reach by size and haul, and the shipments pay
    # transship_share at every quay and toll_portage_share at every portage on the way — the
    # trade entrepôts and portage towns lived on. 0 turns it off.
    manufactured_trade_share: float = 0.1
    # Manufactures are worth more per ton than grain, so they go this many times further.
    manufactured_range_mult: float = 3.0
    # Long-haul trade down the rivers (tech-debt #125): every town or city on a navigable
    # reach and off the coast ships this share of its people's worth downstream to the
    # coastal town it reaches most cheaply, paying transship_share at every quay and
    # toll_portage_share at every portage. This is the trade the portage towns
    # lived on: Egypt's grain coming down past Aswan to Alexandria, the Ohio valley's
    # flour, pork and whiskey carried past the Falls at Louisville to New Orleans, the
    # tobacco and wheat landed at the fall-line towns. Provisioning is too short-haul and
    # manufactures avoid the falls, so without it the portage towns stayed small. 0 turns
    # it off; measured on eight worlds, 0.2 grows the portage towns about a tenth and the
    # other towns lose about one per cent.
    river_trade_share: float = 0.2
    # How many times haulage_range_land the downriver trade reaches. A boat going down
    # rides the current, and the cargoes were the staples a region exported: flatboats on
    # the Ohio and Mississippi ran 2,000 km to New Orleans and were broken up there for
    # their timber, since taking them back up was not worth it. Twice manufactures' reach.
    river_trade_range_mult: float = 6.0
    # Trade from beyond the map (tech-debt #149). The map is a region, not a world: its
    # roads and sea lanes run on off it, and the trade that came in along them — the
    # caravans that watered at Palmyra, the mule trains over the Alpine passes, the
    # shipping into a port from overseas — began and ended far away. Gates on every edge
    # in `offmap_trade_edges` carry it: a land gate where a road leaves the map, a sea
    # gate where ships sail in. One land gate per `offmap_land_gate_spacing` hexes of land
    # border, one sea gate per `offmap_sea_gate_spacing` of sea border, each edge with
    # any of either getting at least one.
    offmap_trade_edges: tuple[str, ...] = ("north", "south", "east", "west")
    offmap_land_gate_spacing: int = 40
    offmap_sea_gate_spacing: int = 60
    # A land gate stands on the cheapest ground: the border hex from which getting
    # `offmap_gate_depth` hexes into the map costs least — a valley mouth or a low pass,
    # not a cliff. A sea gate stands where open water comes nearest a coast.
    offmap_gate_depth: int = 10
    # Gates crowd each other out softly. Candidates are ranked on their edge, 0 for the
    # cheapest way in and 1 for the dearest, and each chosen gate within
    # `offmap_gate_crowding_radius` adds penalty x (1 - d / radius) to that: at 1, the hex
    # beside a gate is as poor a site as the worst ground on the edge. 0 turns it off.
    offmap_gate_crowding_radius: int = 25
    offmap_gate_crowding_penalty: float = 1.0
    # How much trade comes in, as a share of the people in the map's towns and cities,
    # split evenly between the gates. It is worth from outside, so unlike every other
    # flow it is not conserved: what it brings is new people, at the towns it reaches and
    # at the quays and tolls it pays on the way, and the total is kept in
    # metadata["offmap_imports"]. 0 turns off-map trade off.
    offmap_trade_share: float = 0.05
    # Share of each gate's trade that only passes through, to a gate on another edge;
    # the rest is imported to the towns and cities it reaches. Through-traffic is what
    # pays the pass towns and the caravanserais on a crossing.
    offmap_transit_share: float = 0.5
    # How far off-map trade reaches from its gate, as a multiple of haulage_range_land,
    # and how much further again the through-trade goes to reach the far side.
    offmap_trade_range_mult: float = 3.0
    offmap_transit_range_mult: float = 2.0
    # Transshipment: every change in how a city's cargo travels — cart to boat, barge to
    # ship — leaves this share of the people it feeds with the settlement handling that
    # quay, the nearest within `transship_radius`. Conserved: the handlers eat out of the
    # cargo, off the city's gain. Only the places between source and city are paid. 0.2
    # turns a quay town with next to no hinterland into a trade town of 3-5k on seeds
    # 42/7/3, one of which passes city_min_population; 0 turns it off.
    transship_share: float = 0.2
    transship_radius: int = 2
    # Tolls at chokepoints (tech-debt #142): where a cargo has no way round, the place that
    # holds the way takes a share of it. Every flow — provisioning, manufactures and the
    # river trade — is charged at each point on its route, each to the settlement nearest
    # it within `toll_radius`; neither end of the flow pays its own toll. Conserved like a
    # quay: the share is taken off what the flow moves, never added to it. Where nobody
    # stands, `ResourceStage` founds a bridge town, a portage town or a caravansary.
    #
    # The shares are of the people a cargo feeds, not of its price. A toll proper was
    # small — the Sound Dues ran about 1-5% of a cargo's value, a medieval pontage pennies a
    # cart — but a bridge town lived on everything the traffic needed as well: the inns,
    # the smiths, the carters and the guard. So the share is what the crossing feeds, of
    # which the toll itself is the least part.
    #
    # A bridge over water too big to wade (a side `CrossingStage` bridged rather than
    # forded): London Bridge, Bridgnorth, Pont-Saint-Esprit. A carter goes round by a ford
    # when the detour is cheaper than the toll, and since a cargo loses value linearly to
    # nothing at `haulage_range_land`, a toll of this share weighs as much as this share of
    # that range: the bulk step over a tolled bridge costs that much more, with no knob of
    # its own. Bridge traffic is small in the bulk model — a cargo reaching a big river
    # boards it rather than crossing — so on seven test worlds bridge tolls move a few
    # hundred people at most. 0 turns bridge tolls off.
    toll_bridge_share: float = 0.1
    # A portage round a cataract pays this share once, at the portage, in place of the
    # landing above the falls and the loading below (two quays at `transship_share`): one
    # charge, so the walk round is not paid three times. Aswan at the First Cataract,
    # Louisville at the Falls of the Ohio, the fall-line towns of the American east coast.
    # 0.4 is what the two landings took together. Against keeping the two landings, on the
    # four test worlds with portages it makes the median portage town larger on two (by
    # half), level on a third and smaller on the fourth: one town collects what two shared. 0 makes the landings ordinary quays again, and with
    # `toll_bridge_share` also 0 the world is exactly as it was before tolls.
    toll_portage_share: float = 0.4
    # How far from a toll point, in hexes, the settlement that collects it may stand: the
    # same reach as a quay's. At 4, existing markets collect at more of the portages
    # instead of portage towns being founded there.
    toll_radius: int = 2
    # The least toll income, in food units like `chokepoint_min_draw`, that founds a
    # settlement at a toll point nobody holds (× people_per_food for people: 12 is 960).
    # A town (`port_min_population`) if it brings that many; a village below. On ground
    # that feeds nobody (UNUSABLE soil) this is the only thing that can found one: the
    # caravansary, which lives on the traffic alone. 0 founds none.
    #
    # About what a median market town's countryside gives it, and deliberately: a place
    # with no fields of its own is worth founding only where the traffic does for it what
    # a countryside does for a market. Below that the toll-keeper, the inn and the smithy
    # stand in the nearest village and the traffic pays no one a place on the map. Every
    # toll a road or a cargo pays is charged either way — this decides only where it founds
    # a settlement. Founded toll towns are therefore market-town-sized or larger, which is
    # what the bridge towns and caravan cities were; measured at 1, the floor founded a
    # long tail of toll hamlets of 80-400 that the map had no use for.
    toll_min_draw: float = 12.0
    # Tolls on the road traffic (tech-debt #142): every journey `InterurbanRoadStage`
    # routed over a bridge, through a pass, or across a desert stretch longer than a day's
    # march (`market_day_radius` hexes, watering at the oasis nearest the road) leaves this
    # much food — `people_per_food` times it in people — with the settlement within
    # `toll_radius`, half off each end of the journey. The bulk freight is cargo that goes
    # by water where it can; what bridge towns, pass towns and caravan cities lived on was
    # this: travellers, droves and carts, charged at the bridge by the cart and the head,
    # and fed, stabled and shod there. A journey is a sampled unit (`road_travellers_per_pop`
    # and the freight rates), so this is a calibration rather than a price: at 0.03 the
    # wayside economy — tolls and crossroads — holds 3-15% of the urban population on the
    # test worlds, the scale of England's carriers, carters, ostlers and innkeepers around
    # 1800. 0 turns road tolls and crossroads off.
    toll_per_journey: float = 0.03
    # A crossroads town is founded on a road hex where three or more busy roads meet, at
    # least 2 × `toll_radius` from any settlement, if the passing trade there (food, at
    # `toll_per_journey` a journey) times the number of roads meeting reaches this. 36 is
    # `toll_min_draw` at a junction of three: a crossroads of more roads is founded on less
    # traffic, since every road is custom. 0 founds none.
    crossroads_min_draw: float = 36.0
    # A town that grows past this becomes a city whatever it draws: the entrepôt, which
    # handles a hinterland's trade rather than eating its food. 0 turns it off.
    city_min_population: int = 5000

    # Resource settlements (`ResourceStage`): places fed from beyond themselves, like a
    # city, founded on something other than farmland. Every workforce is drawn from the
    # settlements that can haul food to it, none giving more than `resource_draw_share` of
    # its haulage-weighted population, so the map's total is unchanged.
    # A port is founded at an unattended quay whose trade supports at least this many.
    port_min_population: int = 250
    # A port whose trade alone would make it a city (city_min_population) is one only if
    # no other city stands within port_city_min_separation hexes and at least
    # port_city_min_farmland ploughed hexes lie within market_day_radius; otherwise it is a
    # town. A portage at a cataract in a bog, a morning's walk from the city it serves, is
    # a busy landing, not a second city.
    port_city_min_separation: int = 12
    port_city_min_farmland: int = 20
    # Ore lies in the hills: deposits are drawn over ground with this much relief, at this
    # many per 1000 km2 of it, weighted towards the higher, and this far apart.
    ore_min_relief_m: float = 200.0
    ore_deposits_per_1000_km2: float = 5.0
    ore_min_separation: int = 8
    # Smelted ore is worth more per ton than grain, so it is carried further overland to an
    # outlet (a city, or a settlement a boat can load at): this many times
    # `haulage_range_land`. A deposit with no outlet in reach goes unworked. About 1 suits
    # iron and coal, which needed water; 3 or more suits lead, tin and silver, which went by
    # packhorse to the nearest river port.
    ore_haul_range_mult: float = 2.0
    # People a seam employs, drawn lognormally around the mean with this sigma.
    mine_workforce: float = 400.0
    mine_workforce_sigma: float = 0.5
    # Lumber camps: woodland counted within `lumber_radius`, discounted by the bulk haul to
    # the nearest city, must reach `lumber_min_score`; camps this far apart, employing this
    # many per wooded hex around them.
    # Discharge, in km2 x mm, a river needs to float logs: below `navigable_min_discharge`,
    # because timber was driven down rivers far too small for a barge, but not down a brook.
    timber_float_min_discharge: float = 15000.0
    lumber_radius: int = 4
    lumber_min_score: float = 35.0
    lumber_min_separation: int = 10
    lumber_people_per_wood_hex: float = 3.0
    # The era `mine_workforce` and `lumber_people_per_wood_hex` are stated for, as
    # `yield_multiplier` x `people_per_food`: 136 is the default, England c. 1800. Both
    # workforces scale by this config's product over it, so a seam employs fewer in Roman
    # Britain (0.5 x 50, about a fifth) and more in Belgium c. 1830 (4.0 x 80, about 2.4x),
    # as the country's density does. 0 turns the scaling off. tech-debt #115.
    workforce_era_density: float = 136.0
    # A workforce joins a settlement this close instead of founding a village beside it.
    resource_attach_radius: int = 1
    resource_draw_share: float = 0.25
    # A village that the food within reach cannot bring to this size is not founded.
    resource_min_population: int = 30

    # Cultivation radii — also the catchment each tier is scored on by HabitabilityStage
    cultivation_city_radius: int = 8
    cultivation_town_radius: int = 4
    cultivation_village_radius: int = 2

    # Soil — what the ground could yield, by quality class. This is the productive
    # statement of the model, and it is about the *land*: the old version keyed on land
    # cover, which said a hex was fertile because grass grew on it. That is backwards.
    # Grass on temperate lowland is what you get after clearing or on thin soil; the best
    # ground in northern Europe carried wildwood until somebody assarted it.
    #
    # Water and wetland keep values of their own rather than a soil class, because neither
    # is ploughland: the sea is a fishery and a bog is a bog. Water is deliberately
    # non-zero — scoring it at nothing penalised coastal sites twice over.
    food_prime_value: float = 1.4
    food_arable_value: float = 1.0
    food_marginal_value: float = 0.55
    food_grazing_value: float = 0.35
    food_wetland_value: float = 0.15
    food_water_value: float = 0.4
    # What deep alluvium adds to a hex's food value, as a multiple of its soil's base.
    # A floodplain is the best farmland there is and the reason river valleys are where
    # people are: silt renews the soil faster than cropping strips it, so the same soil
    # and the same rainfall feed appreciably more on alluvium than on the hillside it
    # washed off.  Multiplicative, so it lifts good ground and does not turn bare rock or
    # desert into a granary — dry silt is still dry, and `soil_value` is already zero for
    # UNUSABLE ground, which no multiplier can lift off the floor.
    food_alluvium_bonus: float = 0.5
    # The dry-farming limit: annual rainfall below which no crop is grown without
    # irrigation, whatever the ground is like. About 250 mm is the figure the literature
    # settles on and it is what separates steppe from desert in practice.
    #
    # It is the only new threshold the soil rules need. Everything else is read off
    # settings that already exist and already mean the right thing —
    # `terrain_rolling_gradient_m`, `terrain_steep_gradient_m`,
    # `terrain_escarpment_gradient_m`, `biome_dry_precip_mm`, `biome_wet_precip_mm`,
    # `food_drowned_precip_mm`, `biome_cold_temp_c` and `ford_max_catchment_km2`. A second
    # copy of any of them could only drift from the first.
    soil_dry_farming_min_precip_mm: float = 250.0
    # How much of the wettest season's surplus over the driest the ground holds and gives
    # back in the driest, as a share of that surplus. Soil reads each season against a
    # quarter of the annual bands (`season_shares`), and without this a mediterranean year
    # would be read as if the crop saw only the summer's rain — 550 mm with 6% of it in
    # summer is a desert's worth, where the real country grew wheat. What it grew it on was
    # the winter's water stored in the soil: a loam holds 100-200 mm a plant can draw, the
    # winter rains fill it, and the crop ripens on it into the dry months. That is what the
    # Mediterranean's bare fallow was for — a year of it banks a second winter's rain for
    # the next crop. The carried water leaves the wettest season too, so it eases leaching
    # by as much as it eases drought, and the seasons still sum to the year. 0 reads each
    # season bare; 0.5 evens the wettest and driest seasons out entirely, as if the ground
    # were a perfect store.
    soil_water_carryover: float = 0.3
    # Oases: groundwater surfacing in the desert. The same lever as `soil_water_carryover`
    # — water added to what soil's dry arm reads for the growing season — but from below,
    # on a few hexes, and from an aquifer rather than from last winter's rain. Kharga,
    # Dakhla and Siwa in the Egyptian desert, the Fezzan, Tafilalt under the Atlas, the
    # Ghouta at Damascus: each a spring or a line of wells where the water table meets the
    # surface, carrying date palms, barley and a caravan town on rain that grows nothing.
    #
    # Sited where groundwater does surface — in depressions (a `hollow` or the rim of a
    # closed basin first, then ground lying below its surroundings, which takes in the
    # foot of an upland) — and only on DESERT, so a region whose palette has no desert has
    # none. How many: `oasis_per_1000_km2` of desert, rounded; zero turns them off.
    oasis_per_1000_km2: float = 2.0
    # Groundwater an oasis gives the crop, in millimetres over a half-year of growing season
    # (a quarter-year season gets half of it), as #145 set it. 250
    # lifts a desert hex at 200 mm a year well into the arable band.
    oasis_groundwater_mm: float = 250.0
    # How far the water reaches, in hexes: 0 is a single well, 1 the spring and the six
    # hexes round it — some 7 km², about a small oasis of the Western Desert.
    oasis_radius: int = 1
    # What ground yields relative to its soil, by what is done with it. Cleared land under
    # the plough is the full value; wood on the same soil feeds far fewer people, which is
    # what gives clearing economic weight and makes assarting visible on the map.
    yield_arable: float = 1.0
    yield_pasture: float = 0.55
    yield_wood: float = 0.30
    # Farming technology, as one multiplier on the arable and pasture yields. The default
    # 1.7 is England c. 1800, after the clover and turnip rotations and before guano and
    # chemical fertiliser: 58-63 people per km2 against the 1801 census's 59. 1.0 is
    # England c. 1300. See the era table in worldgen.yaml.
    yield_multiplier: float = 1.7
    # Where clearing stops, as a fraction of the best rent the settlement can reach.
    # Relative rather than absolute, and that is the substance of it: a market with a
    # floodplain has a high bar and leaves its hillsides to sheep, while a market on
    # uniformly thin ground has a low bar and ploughs the scrub. The worse the land, the
    # more pressure to use bad land — the extensive margin set against the best
    # alternative available, which is what rent theory actually says.
    clearing_margin: float = 0.35
    # The same test for grazing: ploughable ground within a catchment whose rent falls short
    # of clearing_margin but reaches this fraction of the best is cleared to pasture; below
    # it, the parish keeps it as woodland. At or above clearing_margin it does nothing.
    pasture_margin: float = 0.15
    # How far round a city its own ground is cleared — gardens, orchards, paddocks — in
    # hexes. Every town and village clears the hex it stands on. See SettledGroundStage.
    settled_clear_radius_city: int = 1

    # Habitability — weight on the catchment mean, plus flat site bonuses
    habitability_agri_weight: float = 0.40
    habitability_river_bonus: float = 0.25
    habitability_coast_bonus: float = 0.25
    # Access to water that will float a barge — sea, lake, or a river above
    # `navigable_min_discharge`. Distinct from the coast bonus above, which is amenity: a
    # beach to land a boat on and fish from. This one is about *bulk*, and it is the largest
    # site bonus there is because it is the largest thing about a site. A town on navigable
    # water can be provisioned from fifteen times the distance, which is the whole reason
    # cities exist in this model.
    #
    # It has to be this big to be visible at all. A site on the coast loses about a fifth of
    # its day-range catchment to sea, which scores 0.4 against farmland's 1.0 — so on
    # agriculture alone a harbour site is worth about 22% less than an inland one, and
    # inland sites outnumber it nine to one. Before this term, not one of 74 markets on the
    # reference map stood on navigable water.
    habitability_harbour_bonus: float = 0.60
    habitability_hill_bonus: float = 0.15
    # Relief at which the overlooking bonus is paid in full — how far a site must stand
    # above the ground beside it to command the view completely, in metres.  Below this
    # the bonus is scaled down, so a knoll and a bluff are not worth the same.  It used to
    # be paid flat to anything the terrain classifier called a hill, which is how a level
    # floodplain beside a bluff collected it.
    habitability_hill_relief_m: float = 75.0
    habitability_confluence_bonus: float = 0.10
    # A site beside a cataract has water power for a mill.
    habitability_mill_bonus: float = 0.15

    # World scale
    hex_size_m: float = 1000.0  # metres per hex

    # Roads — base terrain costs.  There is no steepness surcharge here: grade is priced
    # per edge by `road_delta_elevation_per_hex`, from the actual climb between the two
    # hexes, and a per-hex band on top of that billed the same ascent twice — once by how
    # far the road rose, once by which side of a threshold the ground fell.  The
    # categorical charge was also wrong where the two disagreed, taxing a level floodplain
    # beside a bluff at escarpment rates.
    road_flat_cost: float = 1.0

    # Roads — traveller simulation
    #
    # Travellers come from population, not from tier. A flat count per tier meant a town of
    # 6,200 and one of 900 each sent the same hundred people, so population entered the
    # model only on the destination side of the gravity term and a large market wore no
    # deeper a road out of its own gates than a small one did.
    #
    # 0.04 keeps the total near what the tier counts produced on a 128x128 map (about 8,000
    # travellers over 74 markets), so it is a redistribution rather than a change of dose.
    road_travellers_per_pop: float = 0.04
    # A cap, so one large city cannot drown the map. Reached only by a settlement above
    # 12,500 people, which on these maps means a real city rather than a market town.
    road_travellers_max: int = 500
    # Journeys a freight flow puts on its route per person it feeds, alongside the
    # travellers. Raw goods (provisioning, ore) were bulk that went short or by water and
    # wear the spokes into a city; manufactures between cities were the carrier trade the
    # main roads carried, and are weighted to match. 0 leaves that kind off the roads.
    road_raw_freight_per_person: float = 0.01
    road_goods_freight_per_person: float = 0.2
    # How sharply a destination's appeal falls with distance: weight is pop / d**this.
    #
    # 2.5 rather than the 1.5 a modern gravity model would use, because a laden cart is not
    # a lorry. At 1.5 a traveller was nearly as likely to make for a town forty kilometres
    # off as the one ten kilometres away, so 72% of every possible pair of settlements
    # ended up with a road of its own and the network came out a mat rather than a
    # hierarchy. Pre-industrial traffic is overwhelmingly local; the exponent is what says
    # so.
    road_gravity_exponent: float = 2.5
    road_pheromone_factor: float = 0.1

    # Roads — water bodies (oceans + lakes treated as traversable)
    road_water_cost: float = 0.05
    road_embark_cost: float = 8.0
    road_disembark_cost: float = 8.0

    # Roads — river crossings, charged once on a step across the side a river runs
    # along: base + flow x the river's flow there.  Twice what they were when a river
    # occupied a hex and a crossing paid on entering it and again on leaving.
    road_river_crossing_base: float = 8.0
    road_river_crossing_flow: float = 24.0
    # Metres of *delta elevation* that cost as much as one hex of level going.
    #
    # Delta, not ascent, and the name matters: the cost is the absolute height difference
    # between two hexes, so it is charged the same going down as going up. A walker pays
    # for the climb alone (Naismith, `travel_ascent_per_hex`); a road is cut-and-fill, and
    # a steep descent needs braking and washes out. `RoadEdge.delta_elevation_m` records
    # the signed value so a reader can still tell which way is uphill.
    #
    # This is the switchback, priced. At 1 hex = 1 km a road climbing 200 m is not a
    # straight ramp — it is several kilometres of zigzag folded inside that one hex — and
    # this is the exchange rate that says so: at 25, a 200 m climb costs eight hexes of
    # level going, which is about what the real road would measure.
    #
    # Anchored on `travel_ascent_per_hex` (125, Naismith's rule for a walker), divided by
    # about five because a laden cart is far more sensitive to gradient than a traveller on foot.
    # Symmetric in up and down, unlike the walker's: a road pays for both, being cut-and-
    # fill, and a steep descent needs braking and washes out.
    #
    # It replaces `road_slope_cost`, `road_slope_free_pct` and `road_slope_cap_mult`. That
    # curve was free below 3% and saturated at ten times base above 25%. The free band was
    # indefensible on its own terms — 3% is exactly `terrain_rolling_gradient_m`, the FLAT
    # boundary, so every flat edge was free and tied — and the saturation was worse: a road
    # met a 65% face, paid a flat 20 for it, and went straight up. On a 4000 m map the
    # steepest road grade was 64.8%; with this it is 24.4%, at the cap where it belongs.
    road_delta_elevation_per_hex: float = 25.0
    road_slope_cap_pct: float = 25.0  # grade % at which cost saturates
    # A road edge at or above this grade is tagged "switchback" on both its hexes, so a
    # reader of the map knows the crossing is slow — the zigzag is priced but not otherwise
    # visible at this scale.
    road_switchback_grade_pct: float = 10.0
    # What a road pays to pass a settlement at one hex without entering it — an edge whose
    # two ends both neighbour the same seat. The cost-model half of the rule that
    # `route_through_settlements` applies afterwards, and the half that can actually shift
    # a route at one hex: a *discount* on the town cannot, because the direct route and the
    # detour both pay for the same two ring hexes, so the detour's extra cost is exactly
    # what the town costs. Drive that to zero and the detour ties; it never wins. Making
    # the skirt dear is what breaks the tie.
    #
    # Modest at 4.0, roughly four hexes of level going. The point is to shift a road that
    # was indifferent, not to drag one over a mountain to call at a village.
    road_settlement_skirt_cost: float = 4.0
    # A road passing a settlement at one hex is bent through it instead, because a road
    # that skirts a town at the width of a field is a motor-age idea. This is what the
    # detour may cost, as a multiple of the edge it replaces.
    #
    # 2.0 is free: the detour is two legs where there was one, so on even ground it costs
    # exactly double by construction. What this bounds is the ground *beyond* that — the
    # town on the far bank of a river, up an escarpment, or above a cliff. Those are
    # caught together because they are all simply dear, which a grade cap would miss: the
    # worst case measured on a 128x128 map cost 31 times its bypass at a grade of 4%,
    # having been hauled onto a river channel rather than up anything.
    #
    # The slope cap still refuses outright what a laden cart cannot climb at all; this
    # decides what is merely not worth it.
    road_settlement_detour_max_mult: float = 4.0
    road_min_traffic: int = 3
    road_river_traffic_min: int = 1
    road_primary_pct: float = 0.10
    road_secondary_pct: float = 0.30
    road_track_pct: float = 0.60
    # Tiers are cut per edge, so where traffic splits across two neighbouring hexes for a
    # step a trunk road dips a class and comes back. `fill_tier_gaps` promotes a lower-class
    # stretch of at most this many edges running from an end of a class to another piece of
    # it. 0 turns it off. 12 covers the longest gap measured on seeds 3, 7 and 42: 11 edges,
    # two land joins meeting at a stray one-edge lane between two primary ends.
    road_tier_gap_max_edges: int = 12

    # Settlement placement
    settlement_min_reachable: int = 100  # min hexes reachable below cap grade

    # Naming. Settlements are named for what their site is — a ford, a marsh, a mine — in
    # languages invented from the seed, one per culture region, and the big rivers by an
    # older people whose names the newcomers kept. 0 cultures turns naming off and leaves
    # the placeholder names the stages found settlements with.
    naming_cultures: int = 3
    # Whether an older people named the rivers before the present ones arrived, as Celtic
    # river names outlived Celtic speech across England. False: each river is named by
    # whoever holds its mouth.
    naming_substrate: bool = True
    # Culture packs for the regions, by key, in order: the first region speaks the first
    # pack, and so on; regions past the end of the list get invented languages. At most
    # naming_cultures. The built-in packs are the YAML files in worldgen/naming/packs/;
    # see docs/CULTURE_PACKS.md to write another.
    naming_packs: tuple[str, ...] = ()
    # A pack for the older people who named the rivers, in place of an invented language:
    # "welsh" under "english" is England. Empty for an invented one.
    naming_substrate_pack: str = ""
    # Folders of your own culture pack YAML files, read after the built-in ones, in order.
    # A pack whose key is already taken replaces the earlier one, so copying a built-in
    # pack's file into a folder here and editing it overrides it. Relative paths are from
    # the working directory.
    naming_pack_dirs: tuple[str, ...] = ()
    # Culture regions spread from their homelands at a cost, so frontiers fall where
    # crossing is hard. Metres of climb that cost as much as a hex of level going.
    naming_region_climb_m: float = 150.0
    # What crossing a great river adds to a culture's spread, in hexes of level going.
    naming_region_river_cost: float = 8.0
    # What each hex of open or inland water adds, in hexes of level going.
    naming_region_water_cost: float = 2.0
    # Catchment above which a river is a great river: a frontier between peoples, and a
    # name a town would take. 1,000 km2 is about the top 3% of rivers on a 128x128 map.
    naming_great_river_km2: float = 1000.0
    # Rivers draining at least this much are named. 200 km2 names about a quarter of the
    # rivers on a 128x128 map — every one a reader would trace.
    naming_river_min_catchment_km2: float = 200.0
    # How far apart any two names on the map must be, in single-letter edits. 2 refuses
    # Tharnos beside Tharnas; 1 only refuses exact repeats.
    naming_min_edit_distance: int = 2
    # Longest word, in letters, a settlement's name may have before another is drawn — a
    # word, so Villeneuve-sur-Lot passes and a twenty-letter run-on compound does not. The
    # whole name may run to twice this.
    naming_max_letters: int = 12
    # Metres of command over the ground below at which a site is a hill and can be named
    # for one. 100 is about the top 15% of settlement sites on a 128x128 map.
    naming_hill_relief_m: float = 100.0
    # Elevation above which a site can be called high.
    naming_high_elevation_m: float = 800.0
    # A place can be named for the side of a bigger one it lies on — Norton, Sutton — when
    # that bigger place is within this many hexes.
    naming_direction_radius: int = 12
    # How often a name is a founder's rather than the ground's, against a weight of about
    # 1-2 for a site's strongest feature.
    naming_founder_weight: float = 0.4
    # How strongly a town on a named river takes the river's name — Avonmouth, Stratford-
    # on-Avon — against the same scale.
    naming_river_weight: float = 3.0

    # Validation last, after every field it validates.  It used to sit in the middle
    # of the field list, ahead of 89 of the settings it checks — legal, because the
    # dataclass machinery assigns every field before calling this, but it read as
    # though those settings did not exist yet and it put a 350-line method between
    # two halves of one list.
    def __post_init__(self) -> None:  # noqa: C901
        if self.grid_layout not in GRID_LAYOUTS:
            raise ValueError(
                f"unknown grid_layout {self.grid_layout!r}; choose from {', '.join(GRID_LAYOUTS)}"
            )
        if self.model not in MODELS:
            raise ValueError(f"unknown model {self.model!r}; choose from {', '.join(MODELS)}")
        self.wind_direction = _coerce_pair("wind_direction", self.wind_direction)
        self.elevation_gradient_m = _coerce_pair("elevation_gradient_m", self.elevation_gradient_m)
        if self.erosion_incision_m_per_pass < 0:
            raise ValueError(
                f"erosion_incision_m_per_pass must be >= 0, got {self.erosion_incision_m_per_pass}"
            )
        if self.erosion_incision_area_exponent < 0:
            raise ValueError(
                "erosion_incision_area_exponent must be >= 0, got "
                f"{self.erosion_incision_area_exponent}"
            )
        if self.erosion_incision_slope_exponent < 0:
            raise ValueError(
                "erosion_incision_slope_exponent must be >= 0, got "
                f"{self.erosion_incision_slope_exponent}"
            )
        if self.erosion_incision_reference_km2 <= 0:
            raise ValueError(
                "erosion_incision_reference_km2 must be > 0 — it is a divisor, got "
                f"{self.erosion_incision_reference_km2}"
            )
        if self.erosion_incision_reference_slope <= 0:
            raise ValueError(
                "erosion_incision_reference_slope must be > 0 — it is a divisor, got "
                f"{self.erosion_incision_reference_slope}"
            )
        if self.erosion_incision_min_gradient_m < 0:
            raise ValueError(
                "erosion_incision_min_gradient_m must be >= 0, got "
                f"{self.erosion_incision_min_gradient_m}"
            )
        if self.erosion_incision_max_cut_m < 0:
            raise ValueError(
                f"erosion_incision_max_cut_m must be >= 0, got {self.erosion_incision_max_cut_m}"
            )
        for name in ("erosion_inlet_yield_m", "erosion_inlet_fan_radius"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be >= 0, got {getattr(self, name)}")
        if not 0.0 <= self.erosion_inlet_drop_fraction <= 1.0:
            raise ValueError(
                "erosion_inlet_drop_fraction must be in [0, 1], got "
                f"{self.erosion_inlet_drop_fraction}"
            )
        if self.erosion_droplet_overcut_m < 0:
            raise ValueError(
                f"erosion_droplet_overcut_m must be >= 0, got {self.erosion_droplet_overcut_m}"
            )
        if self.erosion_smoothing_sigma < 0:
            raise ValueError(
                f"erosion_smoothing_sigma must be >= 0, got {self.erosion_smoothing_sigma}"
            )
        if self.valley_carve_passes < 0:
            raise ValueError(f"valley_carve_passes must be >= 0, got {self.valley_carve_passes}")
        if self.valley_width_max < 0:
            raise ValueError(f"valley_width_max must be >= 0, got {self.valley_width_max}")
        if self.valley_width_exponent < 0:
            raise ValueError(
                f"valley_width_exponent must be >= 0, got {self.valley_width_exponent}"
            )
        if self.valley_width_reference_km2 <= 0:
            raise ValueError(
                "valley_width_reference_km2 must be > 0 — it is a divisor, got "
                f"{self.valley_width_reference_km2}"
            )
        if self.valley_floor_slope_m < 0:
            raise ValueError(f"valley_floor_slope_m must be >= 0, got {self.valley_floor_slope_m}")
        if self.valley_max_relief_m < 0:
            raise ValueError(f"valley_max_relief_m must be >= 0, got {self.valley_max_relief_m}")
        for name in ("alluvium_floodplain_gain", "alluvium_smoothing"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be >= 0, got {getattr(self, name)}")
        if not (0.0 < self.alluvium_quantile <= 1.0):
            raise ValueError(f"alluvium_quantile must be in (0, 1], got {self.alluvium_quantile}")
        if not (0.0 < self.valley_channel_fraction <= 1.0):
            raise ValueError(
                f"valley_channel_fraction must be in (0, 1], got {self.valley_channel_fraction}"
            )
        if not (0.0 <= self.rain_shadow_strength <= 1.0):
            raise ValueError(
                f"rain_shadow_strength must be in [0, 1], got {self.rain_shadow_strength}"
            )
        if self.river_inflow_count < 0:
            raise ValueError(f"river_inflow_count must be >= 0, got {self.river_inflow_count}")
        if self.river_inflow_volume < 0:
            raise ValueError(f"river_inflow_volume must be >= 0, got {self.river_inflow_volume}")
        if self.river_inflow_min_separation < 0:
            raise ValueError(
                f"river_inflow_min_separation must be >= 0, got {self.river_inflow_min_separation}"
            )
        if self.river_inflow_length_bias < 0:
            raise ValueError(
                f"river_inflow_length_bias must be >= 0, got {self.river_inflow_length_bias}"
            )
        if self.river_inflow_min_length < 0:
            raise ValueError(
                f"river_inflow_min_length must be >= 0, got {self.river_inflow_min_length}"
            )
        if self.endorheic_evaporation_scale < 0:
            raise ValueError(
                f"endorheic_evaporation_scale must be >= 0, got {self.endorheic_evaporation_scale}"
            )
        if self.habitability_hill_relief_m <= 0:
            raise ValueError(
                f"habitability_hill_relief_m must be > 0, got {self.habitability_hill_relief_m}"
            )
        if self.channel_min_discharge < 0:
            raise ValueError(
                f"channel_min_discharge must be >= 0, got {self.channel_min_discharge}"
            )
        if self.evapotranspiration_base_mm < 0 or self.evapotranspiration_per_c_mm < 0:
            raise ValueError(
                "evapotranspiration terms must be >= 0, got "
                f"{self.evapotranspiration_base_mm} and {self.evapotranspiration_per_c_mm}"
            )
        if self.wetland_min_runoff_mm < 0:
            raise ValueError(
                f"wetland_min_runoff_mm must be >= 0, got {self.wetland_min_runoff_mm}"
            )
        if self.min_runoff_mm < 0:
            raise ValueError(f"min_runoff_mm must be >= 0, got {self.min_runoff_mm}")
        if self.navigable_min_discharge < self.channel_min_discharge:
            raise ValueError(
                "navigable_min_discharge must be at least channel_min_discharge — a river "
                "cannot float a boat where there is not enough water for a channel, got "
                f"{self.navigable_min_discharge} and {self.channel_min_discharge}"
            )
        if not (0.0 <= self.moisture_resupply_per_hex <= 1.0):
            raise ValueError(
                f"moisture_resupply_per_hex must be in [0, 1], got {self.moisture_resupply_per_hex}"
            )
        if self.moisture_bleed_passes < 0:
            raise ValueError(
                f"moisture_bleed_passes must be >= 0, got {self.moisture_bleed_passes}"
            )
        self.continent_falloff_edges = _coerce_edges(
            self.continent_falloff_edges, "continent_falloff_edges"
        )
        self.river_inflow_edges = _coerce_edges(self.river_inflow_edges, "river_inflow_edges")
        self.offmap_trade_edges = _coerce_edges(self.offmap_trade_edges, "offmap_trade_edges")
        for name in ("offmap_land_gate_spacing", "offmap_sea_gate_spacing"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be >= 1, got {getattr(self, name)}")
        if not 0.0 <= self.offmap_transit_share <= 1.0:
            raise ValueError(
                f"offmap_transit_share must be in [0, 1], got {self.offmap_transit_share}"
            )
        if not (0.0 <= self.continent_shelf_variance <= 1.0):
            raise ValueError(
                f"continent_shelf_variance must be in [0, 1], got {self.continent_shelf_variance}"
            )
        if self.continent_shelf_hexes < 1:
            raise ValueError(
                f"continent_shelf_hexes must be >= 1, got {self.continent_shelf_hexes}"
            )
        if self.max_elevation_m <= 0.0:
            raise ValueError(f"max_elevation_m must be above sea level, got {self.max_elevation_m}")
        if self.coast_max_elevation_m < 0.0:
            raise ValueError(
                f"coast_max_elevation_m must be >= 0, got {self.coast_max_elevation_m}"
            )
        if self.seabed_depth_m <= 0.0:
            raise ValueError(
                "seabed_depth_m is a depth below sea level and must be positive, got "
                f"{self.seabed_depth_m}"
            )
        if self.heightmap_path is not None:
            # A programmatic caller reaches for a Path; everything downstream, including
            # the JSON and YAML dumps, wants a plain string.
            if isinstance(self.heightmap_path, os.PathLike):
                self.heightmap_path = os.fspath(self.heightmap_path)
            if not isinstance(self.heightmap_path, str):
                raise ValueError(
                    f"heightmap_path must be a path or None, got {type(self.heightmap_path).__name__}"
                )
            if not self.heightmap_path:
                raise ValueError("heightmap_path must not be empty; use null to disable it")
        if self.heightmap_mode not in HEIGHTMAP_MODES:
            raise ValueError(
                f"unknown heightmap_mode {self.heightmap_mode!r}; "
                f"choose from {', '.join(HEIGHTMAP_MODES)}"
            )
        if not (0.0 <= self.heightmap_land_threshold <= 1.0):
            raise ValueError(
                f"heightmap_land_threshold must be in [0, 1], got {self.heightmap_land_threshold}"
            )
        if self.lake_min_hexes < 1:
            raise ValueError(f"lake_min_hexes must be >= 1, got {self.lake_min_hexes}")
        for name in ("lake_min_depth_m", "lake_min_runoff_mm", "hollow_wetland_min_depth_m"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be >= 0, got {getattr(self, name)}")
        if self.endorheic_marsh_radius < 0:
            raise ValueError(
                f"endorheic_marsh_radius must be >= 0, got {self.endorheic_marsh_radius}"
            )
        if self.endorheic_marsh_min_precip_mm < 0.0:
            raise ValueError(
                "endorheic_marsh_min_precip_mm must be >= 0, "
                f"got {self.endorheic_marsh_min_precip_mm}"
            )
        if not (0.0 <= self.moisture_bleed_strength <= 1.0):
            raise ValueError(
                f"moisture_bleed_strength must be in [0, 1], got {self.moisture_bleed_strength}"
            )
        if self.regional_climate not in CLIMATE_CONTEXTS:
            raise ValueError(
                f"unknown regional_climate {self.regional_climate!r}; "
                f"choose from {', '.join(sorted(CLIMATE_CONTEXTS))}"
            )
        context = CLIMATE_CONTEXTS[self.regional_climate]
        if self.mean_temperature_c is None:
            self.mean_temperature_c = context.mean_temperature_c
        if self.mean_precip_mm is None:
            self.mean_precip_mm = context.mean_precip_mm
        if self.season_shares is None:
            self.season_shares = context.season_shares
        if self.growing_seasons is None:
            self.growing_seasons = context.growing_seasons
        self.season_shares = _check_season_shares(self.season_shares)
        self.growing_seasons = _check_growing_seasons(self.growing_seasons)
        for name in ("oasis_per_1000_km2", "oasis_groundwater_mm", "oasis_radius"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be >= 0, got {getattr(self, name)}")
        if not (0.0 <= self.soil_water_carryover <= 0.5):
            raise ValueError(
                "soil_water_carryover must be in [0, 0.5]: past half, the ground would "
                f"make the dry season the wetter one, got {self.soil_water_carryover}"
            )
        if not (0.0 < self.mean_precip_mm <= 12000.0):
            raise ValueError(
                "mean_precip_mm must be a plausible annual rainfall in millimetres, "
                f"got {self.mean_precip_mm}"
            )
        if self.food_drowned_precip_mm <= self.biome_wet_precip_mm:
            raise ValueError(
                "food_drowned_precip_mm must be above biome_wet_precip_mm, got "
                f"{self.food_drowned_precip_mm} and {self.biome_wet_precip_mm}"
            )
        if self.biome_dry_precip_mm >= self.biome_wet_precip_mm:
            raise ValueError(
                "biome_dry_precip_mm must be below biome_wet_precip_mm, got "
                f"{self.biome_dry_precip_mm} and {self.biome_wet_precip_mm}"
            )
        if not (-60.0 <= self.mean_temperature_c <= 50.0):
            raise ValueError(
                "mean_temperature_c must be a plausible mean annual temperature in "
                f"Celsius, got {self.mean_temperature_c}"
            )
        if self.latitude_temp_range_c < 0.0:
            raise ValueError(
                f"latitude_temp_range_c must be >= 0, got {self.latitude_temp_range_c}"
            )
        if self.lapse_rate_c_per_km < 0.0:
            raise ValueError(f"lapse_rate_c_per_km must be >= 0, got {self.lapse_rate_c_per_km}")
        if self.chokepoint_min_separation < 0:
            raise ValueError(
                f"chokepoint_min_separation must be >= 0, got {self.chokepoint_min_separation}"
            )
        if self.chokepoint_min_draw < 0.0:
            raise ValueError(f"chokepoint_min_draw must be >= 0, got {self.chokepoint_min_draw}")
        _road_tiers = ("primary", "secondary", "track")
        if self.chokepoint_min_road_tier not in _road_tiers:
            raise ValueError(
                "chokepoint_min_road_tier must be one of "
                f"{', '.join(_road_tiers)}, got {self.chokepoint_min_road_tier!r}"
            )
        if self.biome_snowline_temp_c >= self.biome_treeline_temp_c:
            raise ValueError(
                "biome_snowline_temp_c must be below biome_treeline_temp_c — the ground "
                "goes bare above the treeline, not below it, got "
                f"{self.biome_snowline_temp_c} and {self.biome_treeline_temp_c}"
            )
        if self.biome_treeline_temp_c > self.biome_cold_temp_c:
            raise ValueError(
                "biome_treeline_temp_c must be at or below biome_cold_temp_c — trees stop "
                "above the treeline, so it cannot be warmer than the cold band, got "
                f"{self.biome_treeline_temp_c} and {self.biome_cold_temp_c}"
            )
        if self.biome_cold_temp_c >= self.biome_warm_temp_c:
            raise ValueError(
                "biome_cold_temp_c must be below biome_warm_temp_c, got "
                f"{self.biome_cold_temp_c} and {self.biome_warm_temp_c}"
            )
        if self.erosion_delta_min_load < 0:
            raise ValueError(
                f"erosion_delta_min_load must be >= 0, got {self.erosion_delta_min_load}"
            )
        if self.erosion_affinity_update_interval < 1:
            raise ValueError(
                "erosion_affinity_update_interval must be >= 1, "
                f"got {self.erosion_affinity_update_interval}"
            )
        if self.erosion_channel_affinity_gain < 0:
            raise ValueError(
                f"erosion_channel_affinity_gain must be >= 0, "
                f"got {self.erosion_channel_affinity_gain}"
            )
        if self.hex_size_m <= 0:
            raise ValueError(f"hex_size_m must be > 0, got {self.hex_size_m}")

        if self.road_delta_elevation_per_hex <= 0:
            raise ValueError(
                f"road_delta_elevation_per_hex must be > 0, got {self.road_delta_elevation_per_hex}"
            )
        if not 0 < self.road_switchback_grade_pct <= self.road_slope_cap_pct:
            raise ValueError(
                "road_switchback_grade_pct must be above 0 and no more than "
                f"road_slope_cap_pct ({self.road_slope_cap_pct}), got "
                f"{self.road_switchback_grade_pct}"
            )
        if self.haulage_transship_cost < 0:
            raise ValueError(
                f"haulage_transship_cost must be >= 0, got {self.haulage_transship_cost}"
            )
        for name in (
            "port_city_min_separation",
            "port_city_min_farmland",
            "settled_clear_radius_city",
        ):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be >= 0, got {getattr(self, name)}")
        if not 0.0 <= self.pasture_margin <= 1.0:
            raise ValueError(f"pasture_margin must be in [0, 1], got {self.pasture_margin}")
        for name in ("rapids_min_drop_m", "rapids_min_catchment_km2"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be >= 0, got {getattr(self, name)}")
        if not (0.0 <= self.corner_floor_blend <= 1.0):
            raise ValueError(f"corner_floor_blend must be in [0, 1], got {self.corner_floor_blend}")
        if self.river_wander_exponent < 0:
            raise ValueError(
                f"river_wander_exponent must be >= 0, got {self.river_wander_exponent}"
            )
        if self.elevation_profile not in ELEVATION_PROFILE_CHOICES:
            raise ValueError(
                f"unknown elevation_profile {self.elevation_profile!r}; choose from "
                f"{', '.join(ELEVATION_PROFILE_CHOICES)}"
            )
        if self.elevation_profile == "custom" and not (
            0
            < self.elevation_profile_mode_m
            < self.elevation_profile_median_m
            < self.max_elevation_m
        ):
            raise ValueError(
                "a custom elevation_profile needs 0 < elevation_profile_mode_m < "
                "elevation_profile_median_m < max_elevation_m, got "
                f"{self.elevation_profile_mode_m}, {self.elevation_profile_median_m}, "
                f"{self.max_elevation_m}"
            )
        if self.yield_multiplier <= 0:
            raise ValueError(f"yield_multiplier must be > 0, got {self.yield_multiplier}")
        if not 0.0 <= self.transship_share <= 0.5:
            raise ValueError(f"transship_share must be in [0, 0.5], got {self.transship_share}")
        if self.transship_radius < 0:
            raise ValueError(f"transship_radius must be >= 0, got {self.transship_radius}")
        for name in ("toll_bridge_share", "toll_portage_share"):
            if not 0.0 <= getattr(self, name) <= 0.5:
                raise ValueError(f"{name} must be in [0, 0.5], got {getattr(self, name)}")
        for name in (
            "toll_radius",
            "toll_min_draw",
            "toll_per_journey",
            "crossroads_min_draw",
            "port_min_population",
            "ore_deposits_per_1000_km2",
            "ore_min_separation",
            "ore_haul_range_mult",
            "city_pull_sharpness",
            "haulage_river_transship_cost",
            "city_pull_rounds",
            "manufactured_trade_share",
            "manufactured_range_mult",
            "river_trade_share",
            "river_trade_range_mult",
            "offmap_gate_depth",
            "offmap_gate_crowding_radius",
            "offmap_gate_crowding_penalty",
            "offmap_trade_share",
            "offmap_trade_range_mult",
            "offmap_transit_range_mult",
            "road_raw_freight_per_person",
            "road_goods_freight_per_person",
            "cataract_min_drop_m",
            "habitability_mill_bonus",
            "timber_float_min_discharge",
            "mine_workforce",
            "mine_workforce_sigma",
            "lumber_radius",
            "lumber_min_score",
            "lumber_min_separation",
            "lumber_people_per_wood_hex",
            "workforce_era_density",
            "resource_attach_radius",
            "resource_min_population",
        ):
            # Not `< 0`, which NaN passes; it would reach the stage as a scale nobody can
            # round to whole people.
            if not getattr(self, name) >= 0:
                raise ValueError(f"{name} must be >= 0, got {getattr(self, name)}")
        if not 0.0 < self.resource_draw_share <= 1.0:
            raise ValueError(
                f"resource_draw_share must be in (0, 1], got {self.resource_draw_share}"
            )
        if self.city_min_population < 0:
            raise ValueError(f"city_min_population must be >= 0, got {self.city_min_population}")
        if not 0.0 < self.city_draw_share <= 1.0:
            raise ValueError(f"city_draw_share must be in (0, 1], got {self.city_draw_share}")
        if self.city_min_draw <= 0:
            raise ValueError(f"city_min_draw must be > 0, got {self.city_min_draw}")
        if self.road_settlement_skirt_cost < 0:
            raise ValueError(
                f"road_settlement_skirt_cost must be >= 0, got {self.road_settlement_skirt_cost}"
            )
        if self.road_travellers_per_pop <= 0:
            raise ValueError(
                f"road_travellers_per_pop must be > 0, got {self.road_travellers_per_pop}"
            )
        if self.road_travellers_max < 1:
            raise ValueError(f"road_travellers_max must be >= 1, got {self.road_travellers_max}")
        # Below 2.0 the rule can never fire: a detour is two legs where there was one.
        if self.road_tier_gap_max_edges < 0:
            raise ValueError(
                f"road_tier_gap_max_edges must be >= 0, got {self.road_tier_gap_max_edges}"
            )
        if self.road_settlement_detour_max_mult < 2.0:
            raise ValueError(
                "road_settlement_detour_max_mult must be >= 2.0 (a detour is two legs "
                f"where there was one), got {self.road_settlement_detour_max_mult}"
            )
        if self.settlement_min_reachable < 1:
            raise ValueError(
                f"settlement_min_reachable must be >= 1, got {self.settlement_min_reachable}"
            )
        if self.naming_cultures < 0:
            raise ValueError(f"naming_cultures must be >= 0, got {self.naming_cultures}")
        # Which packs exist is only known once their folders are read, so a pack name is
        # checked when the naming stage loads them, not here.
        self.naming_packs = tuple(self.naming_packs)
        self.naming_pack_dirs = tuple(self.naming_pack_dirs)
        if len(set(self.naming_packs)) != len(self.naming_packs):
            raise ValueError(f"naming_packs names a pack twice: {list(self.naming_packs)}")
        if len(self.naming_packs) > self.naming_cultures:
            raise ValueError(
                f"naming_packs lists {len(self.naming_packs)} packs for "
                f"{self.naming_cultures} naming_cultures; raise naming_cultures or drop a pack"
            )
        if self.naming_min_edit_distance < 1:
            raise ValueError(
                f"naming_min_edit_distance must be >= 1, got {self.naming_min_edit_distance}"
            )
        if self.naming_direction_radius < 0:
            raise ValueError(
                f"naming_direction_radius must be >= 0, got {self.naming_direction_radius}"
            )
        if self.naming_max_letters < 4:
            raise ValueError(f"naming_max_letters must be >= 4, got {self.naming_max_letters}")
        for name in (
            "naming_region_climb_m",
            "naming_region_river_cost",
            "naming_region_water_cost",
            "naming_great_river_km2",
            "naming_river_min_catchment_km2",
            "naming_hill_relief_m",
            "naming_high_elevation_m",
            "naming_founder_weight",
            "naming_river_weight",
        ):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be >= 0, got {getattr(self, name)}")
        for name in (
            "cultivation_city_radius",
            "cultivation_town_radius",
            "cultivation_village_radius",
        ):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be >= 0, got {getattr(self, name)}")
        for name in (
            "food_prime_value",
            "food_arable_value",
            "food_marginal_value",
            "food_grazing_value",
            "food_wetland_value",
            "food_water_value",
            "food_alluvium_bonus",
            "soil_dry_farming_min_precip_mm",
            "yield_arable",
            "yield_pasture",
            "yield_wood",
            "clearing_margin",
            "habitability_agri_weight",
            "habitability_hill_relief_m",
            "habitability_river_bonus",
            "habitability_coast_bonus",
            "habitability_hill_bonus",
            "habitability_confluence_bonus",
        ):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be >= 0, got {getattr(self, name)}")
        for name in (
            "terrain_rolling_gradient_m",
            "terrain_steep_gradient_m",
            "terrain_escarpment_gradient_m",
            "haulage_range_land",
            "rural_field_radius",
            "market_day_radius",
            "travel_ascent_per_hex",
            # Divisors, both of them. At zero these did not degrade — they crashed the
            # run mid-pipeline with a bare ZeroDivisionError from deep inside a stage.
            "crossing_relief_m",
        ):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be > 0, got {getattr(self, name)}")
        # The regime ordering is the model's central claim: a farmer's daily walk is
        # shorter than a day's return to market, which is shorter than the distance bulk
        # grain survives overland. Invert any of these and the hierarchy stops meaning
        # anything, so it is checked rather than assumed.
        if not (self.rural_field_radius < self.market_day_radius < self.haulage_range_land):
            raise ValueError(
                "haulage ranges must increase: rural_field_radius < market_day_radius < "
                f"haulage_range_land, got {self.rural_field_radius} < "
                f"{self.market_day_radius} < {self.haulage_range_land}"
            )
        if self.haulage_range_water_mult < 1.0:
            raise ValueError(
                "haulage_range_water_mult must be >= 1 (water cannot carry bulk less far "
                f"than land), got {self.haulage_range_water_mult}"
            )
        if not (0.0 < self.marketable_surplus_fraction <= 1.0):
            raise ValueError(
                "marketable_surplus_fraction must be in (0, 1], got "
                f"{self.marketable_surplus_fraction}"
            )
        if self.road_water_cost < 0:
            raise ValueError(f"road_water_cost must be >= 0, got {self.road_water_cost}")
        if self.road_embark_cost < 0:
            raise ValueError(f"road_embark_cost must be >= 0, got {self.road_embark_cost}")
        if self.road_disembark_cost < 0:
            raise ValueError(f"road_disembark_cost must be >= 0, got {self.road_disembark_cost}")
        if self.road_river_crossing_base < 0:
            raise ValueError(
                f"road_river_crossing_base must be >= 0, got {self.road_river_crossing_base}"
            )
        if self.road_river_crossing_flow < 0:
            raise ValueError(
                f"road_river_crossing_flow must be >= 0, got {self.road_river_crossing_flow}"
            )
        if self.road_river_traffic_min < 0:
            raise ValueError(
                f"road_river_traffic_min must be >= 0, got {self.road_river_traffic_min}"
            )

    def treeline_m(self) -> float:
        """The altitude the treeline falls at, in metres above sea level.

        Derived rather than set: it is where the lapse rate has cooled the region's mean
        annual temperature down to the point trees stop. About 1400 m in temperate
        country, at sea level in the subarctic, near 4000 m in the tropics — all from one
        temperature and one rate, none of it configured per map.

        Reported rather than used. `BiomeStage` tests each hex's own temperature against
        `biome_treeline_temp_c` directly, which is the same line but drawn per hex, so it
        bends with latitude and does not care that this figure is computed at the map's
        mean. This is the number to quote when asking how high a region's treeline stands.
        """
        if self.lapse_rate_c_per_km <= 0.0:
            return float("inf")
        drop = self.mean_temperature_c - self.biome_treeline_temp_c  # type: ignore[operator]
        return max(0.0, drop / self.lapse_rate_c_per_km * 1000.0)

    def pet_mm(self, temp_c: float | None = None) -> float:
        """Potential evapotranspiration: how much water a year's warmth could lift.

        The same term `runoff_mm` takes off the top of the rain, exposed on its own
        because a basin's water balance needs it directly — what evaporates off open
        water is the potential itself, there being no shortage of water to evaporate.
        """
        if temp_c is None:
            temp_c = self.mean_temperature_c
        return self.evapotranspiration_base_mm + self.evapotranspiration_per_c_mm * max(0.0, temp_c)  # type: ignore[operator, type-var]

    @property
    def growing_season_indices(self) -> tuple[int, ...]:
        """`growing_seasons` as places in `SEASONS`, for indexing `Hex.season_precip_mm`."""
        return tuple(SEASONS.index(s) for s in self.growing_seasons)  # type: ignore[union-attr]

    def runoff_mm(self, precip_mm: float, temp_c: float | None = None) -> float:
        """How much of a year's rain runs off, rather than returning to the air.

        What is left after evapotranspiration, floored so even a desert drains its
        largest valleys after a storm. This is the term that makes drainage far more
        climate-sensitive than rainfall alone, in both directions: the ground takes its
        share off the top, and how big that share is depends on how warm it is. A cold
        region sheds nearly everything that falls on it, which is why the taiga is full of
        rivers on rainfall a Mediterranean hillside would call meagre.

        Pike's curve rather than a plain subtraction, and the difference matters at the
        dry end. Subtracting the evaporative *demand* zeroes every climate whose demand
        exceeds its rain — mediterranean and arid both fell to `min_runoff_mm` and drew
        identical rivers, though one gets nearly three times the rain of the other. Real
        ground cannot evaporate water it never received: actual evaporation approaches the
        demand only where rain is plentiful, and approaches the rain itself where it is
        not, which is exactly what `P / sqrt(1 + (P/PET)^2)` says. The wet end barely
        moves (temperate 450 -> 479), the dry end becomes a spectrum again.
        """
        if temp_c is None:
            temp_c = self.mean_temperature_c
        return max(self.min_runoff_mm, self._pike_runoff_mm(precip_mm, self.pet_mm(temp_c)))

    def seasonal_runoff_mm(
        self, precip_mm: float | None = None, temp_c: float | None = None
    ) -> float:
        """A year's runoff worked out season by season, from `season_shares`.

        This is the figure every consumer turns a catchment into discharge with. Pike's
        curve is non-linear, so applying it to the year's average rain gets the wrong
        answer whenever the rain is bunched: a mediterranean winter or a monsoon summer
        runs off far more than the same rain spread evenly over the year (tech-debt #120).
        Each season's rain is read as an annual rate, put through the curve, and a quarter
        of the result is kept. An even year comes out the same as `runoff_mm`.

        PET is held at the annual figure, because seasons do not carry a temperature yet.
        That understates a climate whose rain falls in the cool half of the year.

        The `min_runoff_mm` floor applies once, to the year. Applied season by season it
        would be four quarter-floors, and a season with no rain would earn runoff it never
        had.
        """
        if precip_mm is None:
            precip_mm = self.mean_precip_mm
        if temp_c is None:
            temp_c = self.mean_temperature_c
        pet = self.pet_mm(temp_c)
        year = sum(
            self._pike_runoff_mm(precip_mm * share * len(SEASONS), pet) / len(SEASONS)  # type: ignore[misc, operator]
            for share in self.season_shares  # type: ignore[union-attr]
        )
        return max(self.min_runoff_mm, year)

    def workforce_scale(self) -> float:
        """How many times its stated size a mine or lumber camp's workforce is in this era.

        Density on the era table is close to linear in `yield_multiplier` x `people_per_food`,
        so a workforce follows the same product, relative to `workforce_era_density`. Exactly
        1.0 at the defaults, and when the scaling is off.
        """
        if self.workforce_era_density <= 0.0:
            return 1.0
        return self.yield_multiplier * self.people_per_food / self.workforce_era_density

    @staticmethod
    def _pike_runoff_mm(precip_mm: float, pet: float) -> float:
        """Pike's curve, unfloored: rain less what the ground and plants give back."""
        if pet <= 0.0 or precip_mm <= 0.0:
            return max(0.0, precip_mm)
        return precip_mm - precip_mm / math.sqrt(1.0 + (precip_mm / pet) ** 2)

    @classmethod
    def from_json(cls, path: str) -> "WorldConfig":
        """Load config from JSON file."""
        with open(path) as f:
            data = json.load(f)
        _coerce_tuples(data)
        return _construct(cls, data)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "WorldConfig":
        """Build a config from a mapping, such as the one a world.json keeps under
        `metadata.config`: tuples arrive as lists, and old keys are carried over as a file's
        would be."""
        data = dict(data)
        _coerce_tuples(data)
        return _construct(cls, data)

    def to_json(self, path: str) -> None:
        """Save config to JSON file."""
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=2)

    @classmethod
    def from_yaml(cls, path: str) -> "WorldConfig":
        """Load config from YAML file. An 'export:' section is ignored."""
        import yaml

        with open(path) as f:
            data = yaml.safe_load(f)
        if data is None:
            data = {}
        if not isinstance(data, dict):
            raise ValueError("YAML config root must be a mapping/object.")
        data.pop("export", None)
        _coerce_tuples(data)
        return _construct(cls, data)

    def to_yaml(self, path: str) -> None:
        """Save config to YAML file."""
        import yaml

        d = asdict(self)
        # Every tuple field, not just the numeric pairs: yaml.dump writes a bare tuple
        # as !!python/tuple, which safe_load then refuses to read back.
        for key, value in d.items():
            if isinstance(value, tuple):
                d[key] = list(value)
        with open(path, "w") as f:
            yaml.dump(d, f, default_flow_style=False, sort_keys=False)


_TUPLE_FIELDS = ("wind_direction", "elevation_gradient_m")
_EDGES = ("north", "south", "east", "west")

# Settings that used to exist. A key here is dropped with a warning naming what replaced
# it, so a config written against an older version still loads instead of crashing.
_RETIRED_FIELDS: dict[str, str] = {
    "elevation_hypsometry_exponent": (
        "it bent heights after erosion, which flattened the coastal plain to nothing; use "
        "elevation_profile (lowland, rolling, upland, custom or none), which sets the share "
        "of land at each height before erosion"
    ),
    "base_temperature": (
        "temperature is in degrees Celsius now, not on a 0-1 axis; use mean_temperature_c "
        "(temperate is 10.0)"
    ),
    "latitude_temp_range": (
        "temperature is in degrees Celsius now; use latitude_temp_range_c, the spread in "
        "degrees between the map's pole-ward and equator-ward edges"
    ),
    "altitude_lapse_rate": (
        "the lapse rate is a real rate now; use lapse_rate_c_per_km (6.5 is standard)"
    ),
    "food_fertile_value": (
        "food is keyed on soil quality now, not on what is growing there — a hex is not "
        "fertile because grass grows on it. Use food_arable_value (try 1.0), or "
        "food_prime_value (1.4) for the alluvium that used to score the same as a chalk down"
    ),
    "biome_cold_temp": (
        "biome temperature bands are in Celsius now; use biome_cold_temp_c (try 5.0)"
    ),
    "biome_warm_temp": (
        "biome temperature bands are in Celsius now; use biome_warm_temp_c (try 18.0)"
    ),
    "base_moisture": (
        "moisture is measured in millimetres of annual rainfall now; use base_precip_mm"
    ),
    "regional_moisture": (
        "moisture is measured in millimetres of annual rainfall now; use mean_precip_mm "
        "(temperate is 800)"
    ),
    "biome_dry_moist": (
        "biome moisture bands are in millimetres of annual rainfall now; use "
        "biome_dry_precip_mm (try 400)"
    ),
    "biome_wet_moist": (
        "biome moisture bands are in millimetres of annual rainfall now; use "
        "biome_wet_precip_mm (try 1000)"
    ),
    "endorheic_marsh_min_moisture": (
        "moisture is measured in millimetres of annual rainfall now; use "
        "endorheic_marsh_min_precip_mm (try 300)"
    ),
    "river_flow_threshold": (
        "channels are decided by discharge now, not by taking the top fraction of land by "
        "accumulation; use channel_min_discharge (catchment km2 times runoff mm)"
    ),
    "navigable_river_flow": (
        "navigability is decided by discharge now; use navigable_min_discharge"
    ),
    "sea_level": (
        "elevation is metres above sea level now, so sea level is zero by definition; "
        "set max_elevation_m and seabed_depth_m instead"
    ),
    "continent_seabed": (
        "elevation is metres above sea level now; use seabed_depth_m, a depth in metres"
    ),
    "elevation_gradient": (
        "elevation is metres now; use elevation_gradient_m, a tilt in metres across the map"
    ),
    "biome_alpine_elev": (
        "the treeline is a temperature now, not a height: trees stop where it is too cold "
        "for them, and the altitude that happens at follows from the region's warmth and "
        "the lapse rate. Use biome_treeline_temp_c (try 1.0)"
    ),
    "road_elev_range_m": (
        "elevation is metres throughout, so nothing needs converting from a 0-1 range any "
        "more; max_elevation_m sets the map's vertical scale"
    ),
    "road_slope_cost": (
        "slope is priced continuously now, as metres of climb exchanged for hexes of "
        "level going; use road_delta_elevation_per_hex, and road_slope_cap_pct for the "
        "grade at which an edge is refused outright"
    ),
    "road_slope_free_pct": (
        "slope is priced continuously from the first metre of climb now, with no free "
        "band; road_delta_elevation_per_hex sets the exchange rate"
    ),
    "road_slope_cap_mult": (
        "the slope curve no longer saturates — above road_slope_cap_pct the edge is "
        "refused outright rather than charged a capped price"
    ),
    "road_river_hex_cost": (
        "rivers run along hexsides now, so a road never stands in one; crossing is priced "
        "on the side, by road_river_crossing_base and road_river_crossing_flow"
    ),
    "road_ferry_max_hop": (
        "a river along a hexside is always crossable at a price, so it never cuts the land "
        "into pieces a ferry has to join"
    ),
    "road_bank_discount": (
        "retired outright: rivers carve real valleys now, so the valley floor is already "
        "the cheap way through and a discount for hugging the bank double-counted it"
    ),
    "road_bank_discount_min_flow": (
        "retired with road_bank_discount: the valley was doing the work all along"
    ),
    "road_travellers_city": (
        "travellers are emitted per head of population now, so a big town sends more "
        "than a small one; use road_travellers_per_pop (and road_travellers_max caps it)"
    ),
    "road_travellers_town": (
        "travellers are emitted per head of population now; use road_travellers_per_pop"
    ),
    "road_travellers_village": (
        "travellers are emitted per head of population now; use road_travellers_per_pop"
    ),
    "erosion_iterations": (
        "erosion is now dosed per land hex so it means the same thing at any map size; "
        "use erosion_droplets_per_hex (try 8.0, which is 15000 droplets on a 48x48 map)"
    ),
    "terrain_hill_gradient": (
        "terrain classes are now bands of absolute gradient; use "
        "terrain_rolling_gradient_m, in metres of rise per kilometre"
    ),
    "terrain_mountain_gradient": (
        "terrain classes are now bands of absolute gradient; use "
        "terrain_steep_gradient_m, in metres of rise per kilometre"
    ),
    "road_mountain_cost": (
        "steepness is charged per edge by its actual grade now, so a per-hex surcharge "
        "billed the same climb twice; tune road_delta_elevation_per_hex instead"
    ),
    "road_hill_cost": (
        "steepness is charged per edge by its actual grade now, so a per-hex surcharge "
        "billed the same climb twice; tune road_delta_elevation_per_hex instead"
    ),
    "road_rolling_cost": (
        "steepness is charged per edge by its actual grade now, so a per-hex surcharge "
        "billed the same climb twice; tune road_delta_elevation_per_hex instead"
    ),
    "road_steep_cost": (
        "steepness is charged per edge by its actual grade now, so a per-hex surcharge "
        "billed the same climb twice; tune road_delta_elevation_per_hex instead"
    ),
    "road_escarpment_cost": (
        "steepness is charged per edge by its actual grade now, so a per-hex surcharge "
        "billed the same climb twice; tune road_delta_elevation_per_hex instead"
    ),
    "market_kernel_decay": (
        "market siting scores the ground a catchment actually walks now, each hex at its "
        "usable_fraction haulage weight over market_day_radius, so there is no separate "
        "depletion kernel to shape"
    ),
    "habitability_hill_bonus_flat": (
        "the overlooking bonus is scaled by measured relief now; use "
        "habitability_hill_relief_m, the drop a site must command to be paid in full"
    ),
}

# Settings that were renamed rather than dropped. The value carries over, so a config
# written against an older version keeps working and keeps meaning what it meant.
_RENAMED_FIELDS: dict[str, str] = {}


def _construct(cls: type, data: dict[str, Any]) -> "WorldConfig":
    """Build a config from a loaded mapping, with a readable error for a bad key.

    Without this an unknown key reaches the dataclass constructor and raises `TypeError`,
    which the CLI's `except ValueError` handlers do not catch — so a single typo in a YAML
    file surfaced as a raw traceback rather than a message. Every other config error is a
    `ValueError`; this makes an unrecognised key one too.
    """
    import warnings

    _carry_over_halves(data)
    for old in sorted(set(data) & set(_RENAMED_FIELDS)):
        new = _RENAMED_FIELDS[old]
        warnings.warn(
            f"Config setting {old!r} has been renamed to {new!r}; carrying the value over.",
            DeprecationWarning,
            stacklevel=3,
        )
        data.setdefault(new, data.pop(old))
        data.pop(old, None)

    for name in sorted(set(data) & set(_RETIRED_FIELDS)):
        warnings.warn(
            f"Config setting {name!r} has been retired: {_RETIRED_FIELDS[name]}",
            DeprecationWarning,
            stacklevel=3,
        )
        data.pop(name)

    known = {f.name for f in fields(cls)}
    unknown = sorted(set(data) - known)
    if unknown:
        plural = "s" if len(unknown) > 1 else ""
        listed = ", ".join(repr(name) for name in unknown)
        suggestions = "; ".join(
            f"{name!r}: did you mean {close!r}?"
            for name in unknown
            if (close := _closest(name, known)) is not None
        )
        message = f"Unknown config setting{plural}: {listed}."
        if suggestions:
            message += f" {suggestions}"
        raise ValueError(message)

    return cls(**data)


def _closest(name: str, known: set[str]) -> str | None:
    """The nearest known setting name, if one is close enough to be worth suggesting."""
    import difflib

    matches = difflib.get_close_matches(name, sorted(known), n=1, cutoff=0.7)
    return matches[0] if matches else None


def _coerce_edges(value: Any, key: str = "continent_falloff_edges") -> tuple[str, ...]:
    """Normalise an edge list, keeping a stable order and rejecting typos."""
    if isinstance(value, str):
        value = [part.strip() for part in value.split(",") if part.strip()]
    try:
        given = list(value)
    except TypeError as exc:
        raise ValueError(f"{key} must be a list of edge names, got {value!r}") from exc
    lowered = []
    for edge in given:
        if not isinstance(edge, str):
            raise ValueError(f"{key} entries must be strings, got {edge!r}")
        name = edge.strip().lower()
        if name not in _EDGES:
            raise ValueError(f"unknown edge {edge!r} in {key}; choose from {', '.join(_EDGES)}")
        lowered.append(name)
    # Deduplicate but keep _EDGES order so the value is canonical and comparable.
    return tuple(e for e in _EDGES if e in set(lowered))


def _coerce_pair(key: str, value: Any) -> tuple[float, float]:
    """Normalize a 2D vector-like value into a 2-float tuple."""
    if isinstance(value, str) or value is None:
        raise ValueError(f"{key} must be an iterable of two numbers, got {value!r}")
    try:
        pair = tuple(value)
    except TypeError as exc:
        raise ValueError(f"{key} must be an iterable of two numbers, got {value!r}") from exc
    if len(pair) != 2:
        raise ValueError(f"{key} must have exactly two values, got {len(pair)}")
    # bool is a subclass of int; reject True/False so accidental flags do not
    # silently become numeric vector components (1.0/0.0).
    if not all(isinstance(v, int | float) and not isinstance(v, bool) for v in pair):
        raise ValueError(f"{key} must contain only numbers, got {pair!r}")
    return (float(pair[0]), float(pair[1]))


def _coerce_tuples(data: dict[str, Any]) -> None:
    for key in _TUPLE_FIELDS:
        if key in data:
            data[key] = _coerce_pair(key, data[key])


def _check_season_shares(value: Any) -> tuple[float, float, float, float]:
    """Four shares of at least 0 summing to 1, as a tuple. A sum within rounding of 1 is
    accepted and rescaled, so shares typed to two places that sum to 0.99 still load."""
    if isinstance(value, str) or value is None:
        raise ValueError(f"season_shares must be four numbers, got {value!r}")
    try:
        shares = tuple(value)
    except TypeError as exc:
        raise ValueError(f"season_shares must be four numbers, got {value!r}") from exc
    if len(shares) != 4 or not all(
        isinstance(v, int | float) and not isinstance(v, bool) for v in shares
    ):
        raise ValueError(
            f"season_shares must be four numbers, one for each of {', '.join(SEASONS)}; "
            f"got {value!r}"
        )
    if any(v < 0 for v in shares):
        raise ValueError(f"season_shares cannot be negative, got {shares!r}")
    total = float(sum(shares))
    if abs(total - 1.0) > 0.011:
        raise ValueError(
            f"season_shares are shares of the year's rain, so must sum to 1; got {total:g}"
        )
    # Rescaled only when visibly off, so a saved config reads back exactly as written.
    scale = 1.0 if abs(total - 1.0) < 1e-9 else total
    a, b, c, d = (float(v) / scale for v in shares)
    return (a, b, c, d)


def _check_growing_seasons(value: Any) -> tuple[str, ...]:
    """One or more season names, in `SEASONS` order and without repeats."""
    names = [value] if isinstance(value, str) else list(value)
    unknown = [n for n in names if n not in SEASONS]
    if unknown or not names:
        raise ValueError(
            f"growing_seasons must name one or more of {', '.join(SEASONS)}; got {value!r}"
        )
    return tuple(s for s in SEASONS if s in names)


def _carry_over_halves(data: dict[str, Any]) -> None:
    """Read #145's two half-years as four seasons, in a config written before them.

    `wet_season_share` and `crops_grow_in_wet_season` named a wet and a dry half-year. Each
    half becomes two seasons with half its rain (`halves_as_seasons`), and the crops grow in
    the pair the flag named, which soil reads exactly as it read the halves. A setting given
    in the new form wins over the old one.
    """
    import warnings

    if "wet_season_share" not in data and "crops_grow_in_wet_season" not in data:
        return
    warnings.warn(
        "Config settings 'wet_season_share' and 'crops_grow_in_wet_season' are now four "
        "seasons: 'season_shares' and 'growing_seasons'. Carrying the half-years over as "
        "two seasons each.",
        DeprecationWarning,
        stacklevel=4,
    )
    climate = data.get("regional_climate", "temperate")
    share = data.pop("wet_season_share", None)
    in_wet = data.pop("crops_grow_in_wet_season", None)
    if share is not None and not (0.5 <= float(share) <= 1.0):
        raise ValueError(
            "wet_season_share is the wetter half-year's share of the rain, so must be "
            f"in [0.5, 1], got {share}"
        )
    # Which seasons are the wet pair is the region's either way; the share only sets how
    # much of the year they hold.
    shares, wet, dry = halves_as_seasons(0.5 if share is None else float(share), climate)
    if share is not None and data.get("season_shares") is None:
        data["season_shares"] = shares
    if in_wet is not None and data.get("growing_seasons") is None:
        data["growing_seasons"] = wet if in_wet else dry
