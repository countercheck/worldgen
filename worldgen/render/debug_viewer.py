import math
from pathlib import Path

import matplotlib as mpl

from ..core.hex import (
    DEFAULT_TERRAIN_BANDS,
    Biome,
    LandCover,
    LandUse,
    SettlementTier,
    SoilQuality,
    TerrainClass,
    TerrainLabel,
    terrain_label,
)
from ..core.hex_grid import Corner, axial_to_pixel, corner_to_pixel, road_polylines
from ..core.world_state import RoadTier, WorldState
from . import glyphs

# The plates every model can fill, in the order they are drawn.
DEBUG_LAYERS = (
    "elevation",
    "terrain_class",
    "river_flow",
    "drainage",
    "alluvium",
    "temperature",
    "moisture",
    "biome",
    "habitability_city",
    "habitability_town",
    "habitability_village",
    "settlements",
    "roads",
    "land_cover",
    "cultivation",
    "territory",
)

# The plates only the haulage (organic) model can fill. Under classic every hex would come
# out the fallback grey, which reads as a bug rather than as an empty layer.
HAULAGE_LAYERS = ("soil", "land_use", "rural_population")

# Degrees Celsius spanned by the temperature ramp. Fixed rather than per-map so two
# worlds can be compared by eye.
TEMPERATURE_RAMP_C = (-20.0, 35.0)

# Millimetres of annual rainfall spanned by the moisture ramp — desert to rainforest.
# Fixed for the same reason as the temperature ramp: so two maps can be compared.
PRECIP_RAMP_MM = (0.0, 2500.0)

# Ground nobody has observed, on a partial map exported by the campaign layer.
#
# A masked world keeps every hex — dropping them would break `WorldState.from_dict`, which
# requires six fields on each, and would resize the canvas differently for every faction —
# so an unseen hex is present but blank, carrying `elevation: 0`, no biome, and the `fog`
# tag. Without a branch for that tag it draws as flat land at sea level, which is a lie
# that looks exactly like a map: green plains where there might be a mountain range.
#
# Near-black rather than grey. It has to read as absent rather than as another kind of
# terrain, and grey is a colour this palette already uses for steep ground and alpine.
FOG_TAG = "fog"
FOG_COLOR = (0.09, 0.09, 0.11)

# Keyed on the map *label* rather than on the terrain class, because the class no longer
# carries steepness — the bands are derived from measured slope at draw time.
TERRAIN_COLORS = {
    TerrainLabel.OCEAN: (0.2, 0.4, 0.8),
    TerrainLabel.LAKE: (0.35, 0.6, 0.85),
    TerrainLabel.COAST: (0.9, 0.8, 0.4),
    # Four bands of gradient, darkening as the ground steepens, so the relief reads as a
    # ramp rather than as four unrelated categories.
    TerrainLabel.FLAT: (0.4, 0.8, 0.4),
    TerrainLabel.ROLLING: (0.7, 0.6, 0.3),
    TerrainLabel.STEEP: (0.5, 0.5, 0.5),
    TerrainLabel.ESCARPMENT: (0.32, 0.29, 0.28),
}

BIOME_COLORS = {
    Biome.OCEAN: (0.2, 0.4, 0.8),
    Biome.TUNDRA: (0.9, 0.95, 0.95),
    Biome.BOREAL: (0.3, 0.5, 0.3),
    Biome.TEMPERATE_FOREST: (0.2, 0.6, 0.2),
    Biome.GRASSLAND: (0.6, 0.8, 0.3),
    Biome.SHRUBLAND: (0.8, 0.7, 0.3),
    Biome.DESERT: (0.95, 0.9, 0.6),
    Biome.TROPICAL: (0.1, 0.5, 0.1),
    Biome.WETLAND: (0.4, 0.6, 0.4),
    Biome.ALPINE: (0.7, 0.7, 0.7),
}

LAND_COVER_COLORS = {
    LandCover.OPEN_WATER: (0.255, 0.412, 0.882),
    LandCover.BOG: (0.333, 0.420, 0.184),
    LandCover.MARSH: (0.420, 0.557, 0.420),
    LandCover.DENSE_FOREST: (0.102, 0.290, 0.102),
    LandCover.WOODLAND: (0.227, 0.478, 0.227),
    LandCover.SCRUB: (0.545, 0.455, 0.333),
    LandCover.OPEN: (0.784, 0.847, 0.439),
    LandCover.TUNDRA: (0.690, 0.769, 0.769),
    LandCover.DESERT: (0.824, 0.706, 0.549),
    LandCover.ALPINE: (0.627, 0.627, 0.627),
    LandCover.BARE_ROCK: (0.376, 0.376, 0.376),
}

# Soil reads as a ladder, so it gets a ramp rather than a categorical palette: bare buff
# through pasture green to the dark alluvial brown of a floodplain. The eye should be able
# to rank two hexes without consulting the key.
SOIL_COLORS = {
    SoilQuality.UNUSABLE: (0.878, 0.855, 0.792),
    SoilQuality.GRAZING: (0.757, 0.804, 0.616),
    SoilQuality.MARGINAL: (0.588, 0.694, 0.463),
    SoilQuality.ARABLE: (0.506, 0.478, 0.318),
    SoilQuality.PRIME: (0.361, 0.278, 0.176),
}

# Land use is categorical — these are different things people do, not degrees of one thing
# — so the palette is unranked and each is named by its own colour: ploughland tawny, wood
# green, pasture pale, waste grey.
LAND_USE_COLORS = {
    LandUse.WATER: (0.255, 0.412, 0.882),
    LandUse.WASTE: (0.741, 0.729, 0.702),
    LandUse.WOOD: (0.180, 0.400, 0.220),
    LandUse.PASTURE: (0.678, 0.804, 0.549),
    LandUse.ARABLE: (0.831, 0.643, 0.298),
}

_ROAD_STYLE = {
    RoadTier.PRIMARY: {"stroke": "#5c3d1e", "stroke-width": "2.0"},
    RoadTier.SECONDARY: {"stroke": "#8b6914", "stroke-width": "1.2"},
    RoadTier.TRACK: {"stroke": "#b8a070", "stroke-width": "0.6", "dasharray": "4 2"},
}


def _get_color_biome(h) -> tuple[float, float, float]:
    return BIOME_COLORS.get(h.biome, (0.5, 0.5, 0.5))


def _get_color_terrain(h, bands=DEFAULT_TERRAIN_BANDS) -> tuple[float, float, float]:
    return TERRAIN_COLORS[terrain_label(h, *bands)]


def _hex_vertices(cx: float, cy: float, size: float) -> list[tuple[float, float]]:
    angles = [0, 60, 120, 180, 240, 300]
    return [
        (cx + size * math.cos(math.radians(a)), cy + size * math.sin(math.radians(a)))
        for a in angles
    ]


def _points_str(pts: list[tuple[float, float]]) -> str:
    return " ".join(f"{x:.2f},{y:.2f}" for x, y in pts)


def _rgb_to_hex(r: float, g: float, b: float) -> str:
    return f"#{int(r * 255):02x}{int(g * 255):02x}{int(b * 255):02x}"


def is_fog(h) -> bool:
    """Whether a hex is unobserved ground on a partial map rather than real terrain."""
    return FOG_TAG in h.tags


def _with_fog(get_color):
    """Wrap a colour function so unseen ground draws as fog whatever the attribute."""

    def coloured(h):
        return FOG_COLOR if is_fog(h) else get_color(h)

    return coloured


def _color_getter(attribute: str):  # noqa: C901
    """Returns (get_color, settlement_overlay, road_overlay) for an attribute name."""
    if attribute == "biome":
        return _get_color_biome, False, False
    if attribute == "terrain_class":
        return _get_color_terrain, False, False
    if attribute == "drainage":
        # Terrain underneath, with the network drawn over it by `_drainage_overlay`.
        return _get_color_terrain, False, False
    if attribute == "elevation":
        cmap = mpl.colormaps["terrain"]
        return (lambda h: cmap(h.elevation)), False, False
    if attribute == "moisture":
        cmap = mpl.colormaps["Blues"]
        lo, hi = PRECIP_RAMP_MM
        return (lambda h: cmap(min(1.0, (h.moisture - lo) / (hi - lo)))), False, False
    if attribute == "temperature":
        # Temperature is degrees Celsius, so it has to be put on a 0-1 ramp for drawing.
        # The span is fixed rather than taken from the map's own range: a fixed scale lets
        # two maps be compared by eye, where a per-map stretch would paint a mild region
        # and a frozen one in exactly the same colours.
        cmap = mpl.colormaps["RdYlBu_r"]
        lo, hi = TEMPERATURE_RAMP_C
        return (lambda h: cmap((h.temperature - lo) / (hi - lo))), False, False
    if attribute == "alluvium":
        # Browns rather than a diverging map: this is soil depth, one-ended, and the
        # question a reader asks of it is where the good ground is.
        cmap = mpl.colormaps["YlOrBr"]

        def get_color(h):
            if h.terrain_class in (TerrainClass.OPEN_WATER, TerrainClass.INLAND_WATER):
                return _get_color_terrain(h)
            return cmap(h.alluvium)

        return get_color, False, False
    if attribute == "river_flow":
        cmap = mpl.colormaps["Blues"]

        def get_color(h):
            if h.terrain_class in (TerrainClass.OPEN_WATER, TerrainClass.INLAND_WATER):
                return _get_color_terrain(h)
            return cmap(min(h.river_flow * 3, 1.0))

        return get_color, False, False
    if attribute.startswith("habitability"):
        # "habitability" alone shows the city catchment — the widest, and the one that
        # decides where the map's anchors go.
        field = "habitability_city" if attribute == "habitability" else attribute
        cmap = mpl.colormaps["YlGn"]
        return (lambda h: cmap(getattr(h, field))), False, False
    if attribute == "settlements":
        return _get_color_biome, True, False
    if attribute == "roads":
        return _get_color_biome, False, True
    if attribute == "land_cover":

        def get_color(h):
            if h.land_cover is None:
                return (0.5, 0.5, 0.5)
            return LAND_COVER_COLORS.get(h.land_cover, (0.5, 0.5, 0.5))

        return get_color, False, False
    if attribute == "soil":

        def get_color(h):
            return SOIL_COLORS.get(h.soil, (0.5, 0.5, 0.5))

        return get_color, False, False
    if attribute == "land_use":

        def get_color(h):
            return LAND_USE_COLORS.get(h.land_use, (0.5, 0.5, 0.5))

        return get_color, True, False
    if attribute == "rural_population":
        # Against the densest hex on this map rather than an absolute scale: the question
        # the plate answers is where the people are, and a fixed ceiling would render a
        # thin map as uniformly empty.
        cmap = mpl.colormaps["YlOrBr"]

        def get_color(h):
            return cmap(min(h.rural_population / 120.0, 1.0))

        return get_color, False, False
    if attribute == "territory":
        # Which settlement works each hex.  Hashed to a colour rather than ramped: the
        # question is where one catchment ends and the next begins, so neighbouring
        # catchments need to be *unalike*, and any ordered palette makes adjacent owners
        # look related when they are not.
        import colorsys

        def get_color(h):
            water = h.terrain_class in (TerrainClass.OPEN_WATER, TerrainClass.INLAND_WATER)
            if water and h.territory is None:
                return _get_color_terrain(h)
            if h.territory is None:
                return (0.85, 0.85, 0.85)
            hue = ((hash(h.territory) % 997) / 997.0) % 1.0
            # Value falls off with haulage distance, so the gradient inside one catchment
            # reads as "far from its market" while the hue still says whose it is.
            return colorsys.hsv_to_rgb(hue, 0.55, 1.0 - min(h.territory_cost / 20.0, 0.45))

        return get_color, True, False
    if attribute == "cultivation":
        _cultivated = (0.831, 0.643, 0.298)

        def get_color(h):
            if h.land_cover is None:
                return (0.5, 0.5, 0.5)
            base = LAND_COVER_COLORS.get(h.land_cover, (0.5, 0.5, 0.5))
            return _cultivated if h.cultivated else base

        return get_color, False, False
    raise ValueError(f"Unknown attribute: {attribute}")


# How thick an order-1 channel is drawn, and what each further order adds.  Width by
# Strahler order rather than by flow so that the *branching* is what the eye picks up —
# a plate drawn by flow alone shows a thread getting slowly fatter and hides whether it
# ever joined anything.
_DRAINAGE_BASE_WIDTH = 1.2
_DRAINAGE_WIDTH_STEP = 1.4


def _drainage_links(net) -> list[tuple[int, list[Corner]]]:
    """The network as maximal runs of one order, headwater end first.

    Every link `analysis.links_by_order` counts, including the one-corner ones — a single
    channel corner that flows nowhere, which is a lone stream reaching the coast in one step.
    Dropping those made the plate disagree with its own caption, since they still fed the
    N1/N2 and bifurcation figures: four of the fifteen links on seed 7 were invisible.
    A one-corner run has no direction to draw, so `_drainage_overlay` marks it instead.
    """
    starts = [
        node
        for node, order in net.order.items()
        if not any(net.order[f] == order for f in net.upstream.get(node, ()))
    ]
    links = []
    for start in sorted(starts):
        order = net.order[start]
        run = [start]
        node = net.downstream.get(start)
        while node is not None and net.order[node] == order:
            run.append(node)
            node = net.downstream.get(node)
        if node is not None:
            run.append(node)  # carry into the junction so the lines actually meet
        links.append((order, run))
    return links


def _drainage_overlay(state: WorldState, hex_size: float, ox: float, oy: float) -> list[str]:
    """Channels by Strahler order, with the confluences marked.

    The network is built once and handed to `drainage_metrics`: the caption describes the
    lines above it, so drawing them from one graph and counting them from another would be
    both slower and a way for the two to disagree.
    """
    from ..analysis import build_network, channel_corners, confluences, drainage_metrics

    net = build_network(state)
    channel = channel_corners(state, net)
    links = _drainage_links(net)
    highest = max((order for order, _ in links), default=1)
    cmap = mpl.colormaps["Blues"]

    out = ['  <g id="layer-drainage">']
    # Ascending order, so a trunk paints over the tributaries feeding it rather than the
    # other way about — the same precedence the road overlay needs and for the same reason.
    for order, run in sorted(links, key=lambda pair: pair[0]):
        pts = [(px + ox, py + oy) for px, py in (corner_to_pixel(c, hex_size) for c in run)]
        width = _DRAINAGE_BASE_WIDTH + (order - 1) * _DRAINAGE_WIDTH_STEP
        stroke = _rgb_to_hex(*cmap(0.35 + 0.65 * (order / highest))[:3])
        if len(pts) == 1:
            # A one-corner link: no line to draw, so a dot the width of the line it would be.
            out.append(
                f'    <circle cx="{pts[0][0]:.2f}" cy="{pts[0][1]:.2f}"'
                f' r="{width / 2:.2f}" fill="{stroke}"/>'
            )
            continue
        out.append(
            f'    <polyline points="{_points_str(pts)}" fill="none" stroke="{stroke}"'
            f' stroke-width="{width:.2f}" stroke-linecap="round" stroke-linejoin="round"/>'
        )
    for node in sorted(confluences(net, channel)):
        px, py = corner_to_pixel(node, hex_size)
        r = 2.0 + 0.8 * net.order.get(node, 1)
        out.append(
            f'    <circle cx="{px + ox:.2f}" cy="{py + oy:.2f}" r="{r:.2f}"'
            f' fill="#d95f02" stroke="black" stroke-width="0.6"/>'
        )
    out.append("  </g>")
    # A plate that states its own numbers is what makes the eyeball check and the test
    # agree about the same map.
    out.append(
        f'  <text x="8" y="36" font-family="sans-serif" font-size="11">'
        f"{drainage_metrics(state, net).summary()}</text>"
    )
    return out


def render_svg(state: WorldState, attribute: str, hex_size: float = 20) -> str:
    """Render hex map colored by attribute as an SVG string."""
    get_color, settlement_overlay, road_overlay = _color_getter(attribute)

    # Fog wins over every attribute. A hex nobody has seen has no elevation, no biome and
    # no soil to draw — its stored values are defaults standing in for the unknown — so
    # every ramp and palette below would be reading noise as measurement.
    get_color = _with_fog(get_color)

    hex_items = list(state.hexes.values())
    if not hex_items:
        return '<svg xmlns="http://www.w3.org/2000/svg" width="0" height="0"></svg>'

    pad = hex_size
    pixels = [axial_to_pixel(h.coord, hex_size) for h in hex_items]
    min_x = min(p[0] for p in pixels) - pad
    min_y = min(p[1] for p in pixels) - pad
    max_x = max(p[0] for p in pixels) + pad
    max_y = max(p[1] for p in pixels) + pad
    ox = -min_x
    oy = -min_y
    w = math.ceil(max_x - min_x)
    h = math.ceil(max_y - min_y)

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        f'  <rect width="{w}" height="{h}" fill="white"/>',
        '  <g id="layer-hexes">',
    ]
    for hex_item, (px, py) in zip(hex_items, pixels, strict=True):
        verts = _hex_vertices(px + ox, py + oy, hex_size)
        fill = _rgb_to_hex(*get_color(hex_item)[:3])
        out.append(
            f'    <polygon points="{_points_str(verts)}" fill="{fill}"'
            f' stroke="gray" stroke-width="0.5"/>'
        )
    out.append("  </g>")

    if settlement_overlay:
        out.append('  <g id="layer-settlements">')
        for s in state.settlements:
            px, py = axial_to_pixel(s.coord, hex_size)
            cx, cy = px + ox, py + oy
            if s.tier == SettlementTier.CITY:
                # A church among roofs on a gold disc, as the exports draw it.
                r = glyphs.CITY_RADIUS
                shapes = "".join(
                    f'<polygon points="{" ".join(f"{x:.2f},{y:.2f}" for x, y in shape)}"'
                    f' fill="{glyphs.CITY_INK}"/>'
                    for shape in glyphs.placed_emblem(glyphs.CITY, cx, cy, r)
                )
                out.append(
                    f'    <circle cx="{cx:.2f}" cy="{cy:.2f}" r="{r:.2f}"'
                    f' fill="{glyphs.CITY_DISC}" stroke="black" stroke-width="0.8"/>{shapes}'
                )
            elif s.tier == SettlementTier.TOWN:
                r = 4.0
                out.append(
                    f'    <rect x="{cx - r:.2f}" y="{cy - r:.2f}" width="{2 * r:.2f}"'
                    f' height="{2 * r:.2f}" fill="white" stroke="black" stroke-width="0.8"/>'
                )
            elif s.role in glyphs.ROLE_GLYPH:
                # A mine or a lumber camp, drawn as its tool in a white disc.
                r = glyphs.DISC_RADIUS
                (a, b), head, width = glyphs.placed(glyphs.ROLE_GLYPH[s.role], cx, cy, r)
                pts = " ".join(f"{x:.2f},{y:.2f}" for x, y in head)
                out.append(
                    f'    <circle cx="{cx:.2f}" cy="{cy:.2f}" r="{r:.2f}" fill="white"'
                    f' stroke="black" stroke-width="0.8"/>'
                    f'<line x1="{a[0]:.2f}" y1="{a[1]:.2f}" x2="{b[0]:.2f}" y2="{b[1]:.2f}"'
                    f' stroke="#3b2a1a" stroke-width="{width:.2f}" stroke-linecap="round"/>'
                    f'<polygon points="{pts}" fill="#2b2b2b"/>'
                )
            else:
                out.append(
                    f'    <circle cx="{cx:.2f}" cy="{cy:.2f}" r="2.5" fill="white"'
                    f' stroke="black" stroke-width="0.8"/>'
                )
        out.append("  </g>")

    if road_overlay:
        out.append('  <g id="layer-roads">')
        # Iterating RoadTier drew PRIMARY first and TRACK last, so a track painted over
        # the primary road it branches from. road_polylines returns runs in ascending tier
        # order, so primaries land on top.
        for tier, leg in road_polylines(state.road_edges, state.hexes):
            style = _ROAD_STYLE[tier]
            da = f' stroke-dasharray="{style["dasharray"]}"' if "dasharray" in style else ""
            pts = [(px + ox, py + oy) for px, py in (axial_to_pixel(c, hex_size) for c in leg)]  # type: ignore[assignment]
            out.append(
                f'    <polyline points="{_points_str(pts)}" fill="none"'  # type: ignore[arg-type]
                f' stroke="{style["stroke"]}" stroke-width="{style["stroke-width"]}"'
                f' stroke-linecap="round" stroke-linejoin="round"{da}/>'
            )
        # Where off-map trade comes in: an arrowhead on the border, pointing at the middle.
        if state.gates:
            centre = [axial_to_pixel(c, hex_size) for c in state.hexes]
            mx = sum(p[0] for p in centre) / len(centre)
            my = sum(p[1] for p in centre) / len(centre)
            for g in state.gates:
                gx, gy = axial_to_pixel(g.coord, hex_size)
                if g.edge in ("west", "east"):
                    dx, dy = (1.0 if mx > gx else -1.0), 0.0
                else:
                    dx, dy = 0.0, (1.0 if my > gy else -1.0)
                s = 0.5 * hex_size  # type: ignore[assignment]
                cx, cy = gx + ox, gy + oy
                tri = [
                    (cx + dx * s, cy + dy * s),  # type: ignore[operator]
                    (cx - dx * 0.6 * s - dy * 0.8 * s, cy - dy * 0.6 * s + dx * 0.8 * s),  # type: ignore[operator]
                    (cx - dx * 0.6 * s + dy * 0.8 * s, cy - dy * 0.6 * s - dx * 0.8 * s),  # type: ignore[operator]
                ]
                fill = "#6e3418" if g.kind == "land" else "#1b3a5c"
                out.append(
                    f'    <polygon points="{_points_str(tri)}" fill="{fill}"'
                    f' stroke="white" stroke-width="0.8"/>'
                )
        out.append("  </g>")

    if attribute == "drainage":
        out.extend(_drainage_overlay(state, hex_size, ox, oy))

    out.append(
        f'  <text x="8" y="18" font-family="sans-serif" font-size="14">World Map — {attribute}</text>'
    )
    out.append("</svg>")
    return "\n".join(out)


def render(state: WorldState, attribute: str, output_path: str, hex_size: float = 20) -> None:
    """Render hex map colored by attribute and write it to output_path as SVG."""
    Path(output_path).write_text(render_svg(state, attribute, hex_size), encoding="utf-8")
