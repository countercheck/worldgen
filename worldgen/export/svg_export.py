import math
from dataclasses import dataclass, field
from pathlib import Path

from ..core.hex import DEFAULT_TERRAIN_BANDS, SettlementTier, terrain_bands, terrain_label
from ..core.hex_grid import axial_to_pixel, corner_to_pixel, neighbors, road_polylines
from ..core.world_state import RoadTier, WorldState
from ..render import glyphs
from ..render.debug_viewer import (
    BIOME_COLORS,
    FOG_COLOR,
    LAND_COVER_COLORS,
    LAND_USE_COLORS,
    SOIL_COLORS,
    TERRAIN_COLORS,
    is_fog,
)
from . import labels, legend, rivers


@dataclass
class SVGConfig:
    hex_size: float = 12.0
    padding: int = 20
    color_mode: str = "biome"  # terrain | biome | land_cover | soil | land_use | elevation
    layers: set[str] = field(
        default_factory=lambda: {
            "terrain",
            "rivers",
            "roads",
            "settlements",
            "labels",
            "grid",
            "anchorages",
            "crossings",
            "legend",
        }
    )
    style: str = "atlas"  # "atlas" | "topographic" | "wargame"
    contour_interval_m: float = 100.0
    contour_max_crossings: int = 5
    contour_max_stroke: float = 4.0
    legend_corner: str = "top-right"  # "top-right" | "bottom-left"
    legend_scale: float = 1.0  # multiplier on hex_size for legend glyph/text size
    # Rivers widen downstream with the flow in each hex, so a headwater is visibly not
    # the trunk it feeds. 0 tracks flow continuously; a positive value quantises into
    # that many discrete widths, giving the stepped look of a stream-order map. The
    # exponent shapes the curve — flow is power-law distributed, so mapping it linearly
    # (1.0) draws almost every river at the minimum width.
    river_min_width: float = 1.0
    river_max_width: float = 5.0
    river_width_steps: int = 0
    river_width_exponent: float = 0.5
    # Rivers and roads are the features a reader traces across the map, so they are drawn
    # twice: a dark casing first, then the line itself on top of it.  The casing is what
    # makes them legible over terrain of any colour — an unoutlined brown road vanishes
    # into scrub and a blue river into deep forest.  Set to 0.0 for flat, uncased lines.
    feature_outline: float = 0.9
    river_color: str = "#2f6fbf"
    river_casing_color: str = "#0e2a50"
    road_casing_color: str = "#20140a"


_ROAD_SVG = {
    RoadTier.PRIMARY: {"stroke": "#4a2f14", "stroke-width": "3.0", "dasharray": None},
    RoadTier.SECONDARY: {"stroke": "#7a5a10", "stroke-width": "2.0", "dasharray": None},
    RoadTier.TRACK: {"stroke": "#8a6a34", "stroke-width": "1.2", "dasharray": "4 2"},
}


def _rgb_to_hex(r: float, g: float, b: float) -> str:
    return f"#{int(r * 255):02x}{int(g * 255):02x}{int(b * 255):02x}"


def _hex_vertices(cx: float, cy: float, size: float) -> list[tuple[float, float]]:
    angles = [0, 60, 120, 180, 240, 300]
    return [
        (cx + size * math.cos(math.radians(a)), cy + size * math.sin(math.radians(a)))
        for a in angles
    ]


def _points_str(pts: list[tuple[float, float]]) -> str:
    return " ".join(f"{x:.2f},{y:.2f}" for x, y in pts)


def _xml_escape(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _get_hex_fill(
    h,
    color_mode: str,
    elev_span: tuple[float, float] | None = None,
    bands: tuple[float, float, float] = DEFAULT_TERRAIN_BANDS,
) -> str:
    # Fog first, and before any palette lookup. On a partial map an unseen hex carries
    # defaults rather than measurements, so every branch below would be drawing noise as
    # if it were terrain — flat green land where there might be a mountain range.
    if is_fog(h):
        return _rgb_to_hex(*FOG_COLOR)
    if color_mode == "terrain":
        rgb = TERRAIN_COLORS.get(terrain_label(h, *bands), (0.5, 0.5, 0.5))
    elif color_mode == "land_cover":
        rgb = (
            LAND_COVER_COLORS.get(h.land_cover, (0.5, 0.5, 0.5))
            if h.land_cover is not None
            else (0.5, 0.5, 0.5)
        )
    elif color_mode == "soil":
        rgb = SOIL_COLORS.get(h.soil, (0.5, 0.5, 0.5))
    elif color_mode == "land_use":
        rgb = LAND_USE_COLORS.get(h.land_use, (0.5, 0.5, 0.5))
    elif color_mode == "elevation":
        # Elevation is metres; a grey channel is [0, 1]. Normalised against the span of
        # the map being drawn — the caller passes it, computed once — and clamped, so a
        # value outside the span can never leave the channel and emit an illegal colour.
        # (Unnormalised metres used to go straight into the hex formatter, which wrote
        # fills like `#2469a2469a2469a`.)
        lo, hi = elev_span if elev_span is not None else (0.0, 1.0)
        v = (h.elevation - lo) / (hi - lo) if hi > lo else 0.5
        v = min(1.0, max(0.0, v))
        rgb = (v, v, v)
    else:  # biome
        if h.biome is not None:
            rgb = BIOME_COLORS.get(h.biome, (0.5, 0.5, 0.5))
        else:
            rgb = TERRAIN_COLORS.get(terrain_label(h, *bands), (0.5, 0.5, 0.5))
    return _rgb_to_hex(*rgb[:3])


_GATE_INK = {"land": "#6e3418", "sea": "#1b3a5c"}


def _gate_marker(kind: str, cx: float, cy: float, dx: float, dy: float, scale: float = 1.0) -> str:
    """Where off-map trade comes in: a solid arrowhead on the border, pointing inward."""
    s = 8.0 * scale
    px, py = -dy, dx
    pts = [
        (cx + dx * 0.95 * s, cy + dy * 0.95 * s),
        (cx - dx * 0.55 * s + px * 0.75 * s, cy - dy * 0.55 * s + py * 0.75 * s),
        (cx - dx * 0.55 * s - px * 0.75 * s, cy - dy * 0.55 * s - py * 0.75 * s),
    ]
    return (
        f'<polygon points="{" ".join(f"{x:.2f},{y:.2f}" for x, y in pts)}"'
        f' fill="{_GATE_INK[kind]}" stroke="white" stroke-width="{max(0.4, 0.12 * s):.2f}"/>'
    )


def _anchorage_marker(cx: float, cy: float, scale: float = 1.0) -> str:
    """Anchor symbol marking where a road embarks onto, or lands from, water.

    Ring, stem, crossbar and flukes — drawn rather than lifted from a font so it stays
    legible at map scale and needs no external asset.
    """
    s = 5.0 * scale
    return (
        f'<g fill="none" stroke="#1b3a5c" stroke-width="{max(0.6, 0.28 * s):.2f}"'
        f' stroke-linecap="round">'
        f'<circle cx="{cx:.2f}" cy="{cy - 0.80 * s:.2f}" r="{0.26 * s:.2f}"/>'
        f'<line x1="{cx:.2f}" y1="{cy - 0.54 * s:.2f}" x2="{cx:.2f}" y2="{cy + 0.92 * s:.2f}"/>'
        f'<line x1="{cx - 0.60 * s:.2f}" y1="{cy - 0.26 * s:.2f}"'
        f' x2="{cx + 0.60 * s:.2f}" y2="{cy - 0.26 * s:.2f}"/>'
        f'<path d="M {cx - 0.72 * s:.2f},{cy + 0.40 * s:.2f}'
        f' Q {cx:.2f},{cy + 1.16 * s:.2f} {cx + 0.72 * s:.2f},{cy + 0.40 * s:.2f}"/>'
        f"</g>"
    )


_CROSSING_INK = "#2b2118"


def _crossing_marker(kind: str, cx: float, cy: float, angle: float, scale: float = 1.0) -> str:
    """A ford or bridge, laid across the river rather than along it.

    Bridge: two parallel decks with abutments at each end — the conventional map symbol.
    Ford: the same span broken into dashes, reading as a way through the water rather
    than over it.  *angle* is the river's bearing; the symbol is rotated square to it.
    """
    s = 5.0 * scale
    w = max(0.6, 0.26 * s)
    half, sep = 0.78 * s, 0.30 * s
    turn = f' transform="rotate({angle + 90:.1f} {cx:.2f} {cy:.2f})"'
    body = [f'<g fill="none" stroke="{_CROSSING_INK}" stroke-width="{w:.2f}"{turn}>']
    dash = ' stroke-dasharray="1.6 1.4"' if kind == "ford" else ""
    for side in (-1, 1):
        y = cy + side * sep
        body.append(
            f'<line x1="{cx - half:.2f}" y1="{y:.2f}" x2="{cx + half:.2f}" y2="{y:.2f}"{dash}/>'
        )
    if kind == "bridge":
        # Abutments: short uprights closing the deck at both banks.
        for side in (-1, 1):
            x = cx + side * half
            body.append(
                f'<line x1="{x:.2f}" y1="{cy - sep * 1.7:.2f}"'
                f' x2="{x:.2f}" y2="{cy + sep * 1.7:.2f}"/>'
            )
    body.append("</g>")
    return "".join(body)


def _river_mark(
    kind: str, cx: float, cy: float, bearing: float, scale: float = 1.0, river_color="#2f6fbf"
) -> str:
    """Where a river rises ("source"), where it ends ("end"), or its white water ("rapids"),
    laid along the river's *bearing* (`glyphs`)."""
    size = glyphs.RIVER_MARK_SIZE * scale
    if kind == "source":
        return (
            f'<g><circle cx="{cx:.2f}" cy="{cy:.2f}" r="{glyphs.RIVER_SOURCE_RING * size:.2f}"'
            f' fill="white" stroke="{river_color}" stroke-width="{0.35 * size:.2f}"/>'
            f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="{glyphs.RIVER_SOURCE_DOT * size:.2f}"'
            f' fill="{river_color}"/></g>'
        )
    if kind == "end":
        pts = _points_str(glyphs.along(glyphs.RIVER_END_ARROW, cx, cy, size, bearing))
        return (
            f'<polygon points="{pts}" fill="{river_color}" stroke="white"'
            f' stroke-width="{0.2 * size:.2f}" stroke-linejoin="round"/>'
        )
    bars = [glyphs.along(bar, cx, cy, size, bearing) for bar in glyphs.RAPIDS_BARS]
    body = []
    for colour, width in ((glyphs.RAPIDS_CASING, 0.55 * size), (glyphs.RAPIDS_INK, 0.28 * size)):
        for (x1, y1), (x2, y2) in bars:
            body.append(
                f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}"'
                f' stroke="{colour}" stroke-width="{width:.2f}" stroke-linecap="round"/>'
            )
    return "<g>" + "".join(body) + "</g>"


def _role_marker(glyph, cx: float, cy: float, scale: float = 1.0) -> str:
    """A pickaxe or an axe in a white disc: a village that exists for a trade."""
    r = glyphs.DISC_RADIUS * scale
    (a, b), head, width = glyphs.placed(glyph, cx, cy, r)
    pts = " ".join(f"{x:.2f},{y:.2f}" for x, y in head)
    return (
        f'<g><circle cx="{cx:.2f}" cy="{cy:.2f}" r="{r:.2f}"'
        f' fill="white" stroke="black" stroke-width="0.8"/>'
        f'<line x1="{a[0]:.2f}" y1="{a[1]:.2f}" x2="{b[0]:.2f}" y2="{b[1]:.2f}"'
        f' stroke="#3b2a1a" stroke-width="{width:.2f}" stroke-linecap="round"/>'
        f'<polygon points="{pts}" fill="#2b2b2b"/></g>'
    )


def _city_marker(cx: float, cy: float, scale: float = 1.0) -> str:
    """A church among roofs on a gold disc (`glyphs.CITY`)."""
    r = glyphs.CITY_RADIUS * scale
    shapes = "".join(
        f'<polygon points="{" ".join(f"{x:.2f},{y:.2f}" for x, y in shape)}"'
        f' fill="{glyphs.CITY_INK}"/>'
        for shape in glyphs.placed_emblem(glyphs.CITY, cx, cy, r)
    )
    return (
        f'<g><circle cx="{cx:.2f}" cy="{cy:.2f}" r="{r:.2f}"'
        f' fill="{glyphs.CITY_DISC}" stroke="black" stroke-width="0.8"/>{shapes}</g>'
    )


def _settlement_marker(
    tier: SettlementTier, cx: float, cy: float, scale: float = 1.0, role=None
) -> str:
    """One settlement symbol centred on (cx, cy).

    Shared by the settlements layer and the legend so the two can never drift apart.
    *scale* multiplies the symbol geometry only — the hairline stroke stays constant so
    small legend glyphs keep a crisp outline. A mining or lumber village is drawn as its
    tool (`glyphs`) rather than as a plain village.
    """
    if tier == SettlementTier.VILLAGE and role in glyphs.ROLE_GLYPH:
        return _role_marker(glyphs.ROLE_GLYPH[role], cx, cy, scale)
    if tier == SettlementTier.CITY:
        return _city_marker(cx, cy, scale)
    if tier == SettlementTier.TOWN:
        r = 3.5 * scale
        return (
            f'<rect x="{cx - r:.2f}" y="{cy - r:.2f}" width="{2 * r:.2f}" height="{2 * r:.2f}"'
            f' fill="white" stroke="black" stroke-width="0.8"/>'
        )
    return (
        f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="{2.5 * scale:.2f}"'
        f' fill="white" stroke="black" stroke-width="0.8"/>'
    )


def _legend_glyph(
    row: legend.LegendRow,
    cx: float,
    cy: float,
    g: float,
    color_mode: str,
    river_color: str = "#2f6fbf",
) -> str:
    """SVG markup for one legend row's symbol, in a square box of side *g* centred on (cx, cy)."""
    if row.kind == "ramp":
        sw = g / len(legend.ELEVATION_RAMP)
        cells = "".join(
            f'<rect x="{cx - g / 2 + i * sw:.2f}" y="{cy - g / 4:.2f}"'
            f' width="{sw:.2f}" height="{g / 2:.2f}"'
            f' fill="{_rgb_to_hex(v, v, v)}" stroke="none"/>'
            for i, v in enumerate(legend.ELEVATION_RAMP)
        )
        return (
            f'{cells}<rect x="{cx - g / 2:.2f}" y="{cy - g / 4:.2f}"'
            f' width="{g:.2f}" height="{g / 2:.2f}"'
            f' fill="none" stroke="#555555" stroke-width="0.5"/>'
        )

    if row.kind == "fill":
        verts = _hex_vertices(cx, cy, g / 2)
        return (
            f'<polygon points="{_points_str(verts)}" fill="{_get_hex_fill(row.sample, color_mode)}"'
            f' stroke="#555555" stroke-width="0.5"/>'
        )

    if row.kind == "resource":
        return _role_marker(glyphs.ROLE_GLYPH[row.sample], cx, cy, scale=g / legend.SYMBOL_BOX)  # type: ignore[index]
    if row.kind == "settlement":
        # Same helper as the settlements layer, so the symbols can never diverge.
        return _settlement_marker(row.sample, cx, cy, scale=g / legend.SYMBOL_BOX)  # type: ignore[arg-type]

    if row.kind == "anchorage":
        return _anchorage_marker(cx, cy, scale=g / legend.SYMBOL_BOX)
    if row.kind == "gate":
        return _gate_marker("land", cx, cy, 1.0, 0.0, scale=g / legend.SYMBOL_BOX)

    if row.kind in ("river_source", "river_end", "rapids"):
        kind = row.kind.removeprefix("river_")
        return _river_mark(kind, cx, cy, 0.0, scale=g / legend.SYMBOL_BOX, river_color=river_color)

    if row.kind in ("ford", "bridge"):
        # Angle 90 so the legend shows the span horizontally, as it reads on the map.
        return _crossing_marker(row.kind, cx, cy, -90.0, scale=g / legend.SYMBOL_BOX)

    # Legend line widths scale with the glyph box, as the legend's symbols already do.
    glyph_scale = g / legend.SYMBOL_BOX
    if row.kind == "road":
        style = _ROAD_SVG[row.sample]  # type: ignore[index]
        stroke, dash = style["stroke"], style["dasharray"]  # type: ignore[index]
        width = f"{float(style['stroke-width']) * glyph_scale:.2f}"  # type: ignore[index]
        if dash:
            dash = " ".join(f"{float(v) * glyph_scale:.2f}" for v in dash.split())
    else:  # "river" — the configured colour, so key and map can never diverge
        stroke, width, dash = river_color, f"{2.0 * glyph_scale:.2f}", None
    da = f' stroke-dasharray="{dash}"' if dash else ""
    return (
        f'<line x1="{cx - g / 2:.2f}" y1="{cy:.2f}" x2="{cx + g / 2:.2f}" y2="{cy:.2f}"'
        f' stroke="{stroke}" stroke-width="{width}" stroke-linecap="round"{da}/>'
    )


def _legend_metrics(config: SVGConfig, rows: list[legend.LegendRow]) -> legend.Metrics:
    """Panel geometry from an advance-width estimate.

    Measured against DejaVu Sans, the widest legend labels come in around 0.55 em/char;
    0.6 leaves headroom for a wider substitute font rather than letting text spill past
    the panel edge.  (The PNG exporter measures glyphs exactly instead.)
    """
    font = config.hex_size * config.legend_scale * 0.8
    return legend.metrics(
        config.hex_size,
        config.legend_scale,
        len(rows),
        label_w=max(len(row.label) for row in rows) * font * 0.6,
        title_w=len("Legend") * font * 0.62,
    )


def _legend_svg(
    ws: WorldState,
    config: SVGConfig,
    rows: list[legend.LegendRow],
    m: legend.Metrics,
    color_mode: str,
    ox: float,
    oy: float,
    w: int,
    h: int,
) -> list[str]:
    """Legend panel tucked into one of the two empty corners of the canvas.

    Row selection, panel geometry and placement live in `legend`; this only draws them.
    """
    x, y = legend.placement(
        ws,
        config.hex_size,
        config.padding,
        config.legend_corner,
        ox,
        oy,
        w,
        h,
        m.width,
        m.height,
        margin=m.glyph,
        axial_to_pixel=axial_to_pixel,
    )

    out = [
        '  <g id="layer-legend">',
        f'    <rect x="{x:.2f}" y="{y:.2f}" width="{m.width:.2f}" height="{m.height:.2f}"'
        f' rx="{m.glyph / 3:.2f}"'
        f' fill="#ffffff" fill-opacity="0.92" stroke="#333333" stroke-width="1"/>',
        f'    <text x="{x + m.inner:.2f}" y="{y + m.inner + m.font:.2f}" font-family="sans-serif"'
        f' font-size="{m.font:.2f}" font-weight="bold" fill="black">Legend</text>',
    ]
    for i, row in enumerate(rows):
        cy = y + m.inner + m.title_h + i * m.row_h + m.row_h / 2
        out.append(
            "    "
            + _legend_glyph(
                row, x + m.inner + m.glyph / 2, cy, m.glyph, color_mode, config.river_color
            )
        )
        out.append(
            f'    <text x="{x + m.inner + m.glyph + m.gap:.2f}" y="{cy + m.font * 0.35:.2f}"'
            f' font-family="sans-serif" font-size="{m.font:.2f}" fill="black">'
            f"{_xml_escape(row.label)}</text>"
        )
    out.append("  </g>")
    return out


def render(ws: WorldState, config: SVGConfig | None = None) -> str:  # noqa: C901
    """Render WorldState as an SVG string."""
    if config is None:
        config = SVGConfig()

    if config.style == "topographic":
        color_mode = "elevation"
        layers = {"terrain", "rivers", "grid", "contours", "legend"}
    elif config.style == "wargame":
        color_mode = "terrain"
        # Wargame maps are read to move units, so the features that gate movement —
        # rivers and the fords and bridges over them — are as important as the roads.
        layers = {
            "terrain",
            "rivers",
            "roads",
            "settlements",
            "grid",
            "anchorages",
            "crossings",
            "legend",
        }
    else:
        color_mode = config.color_mode
        layers = config.layers

    size = config.hex_size
    pad = config.padding

    all_pixels = [axial_to_pixel(coord, size) for coord in ws.hexes]
    if not all_pixels:
        return '<svg xmlns="http://www.w3.org/2000/svg" width="0" height="0"></svg>'

    min_x = min(p[0] for p in all_pixels) - size
    min_y = min(p[1] for p in all_pixels) - size
    max_x = max(p[0] for p in all_pixels) + size
    max_y = max(p[1] for p in all_pixels) + size

    ox = -min_x + pad
    oy = -min_y + pad
    w = math.ceil(max_x - min_x + 2 * pad)
    h = math.ceil(max_y - min_y + 2 * pad)

    # Line widths are written for the reference hex; scale them to this export.
    line_scale = legend.stroke_scale(size)

    # Size the legend before the canvas: on a small map the panel can be larger than the
    # map itself, and clamping alone would just crop it. Grow the canvas to fit instead.
    if "rivers" in layers:
        rivers.validate(
            config.river_min_width,
            config.river_max_width,
            config.river_width_steps,
            config.river_width_exponent,
        )

    legend_rows: list[legend.LegendRow] = []
    legend_m: legend.Metrics | None = None
    if "legend" in layers:
        legend.validate(config.legend_corner, config.legend_scale)
        legend_rows = legend.rows(ws, color_mode, layers)
        if legend_rows:
            legend_m = _legend_metrics(config, legend_rows)
            w = max(w, math.ceil(legend_m.width + 2 * pad))
            h = max(h, math.ceil(legend_m.height + 2 * pad))

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">'
    ]

    if "terrain" in layers:
        elev_span = None
        if color_mode == "elevation" and ws.hexes:
            elevs = [h.elevation for h in ws.hexes.values()]
            elev_span = (min(elevs), max(elevs))
        out.append('  <g id="layer-terrain">')
        # The bands this world was generated with, not today's defaults.
        bands = terrain_bands(ws)
        for hex_item in ws.hexes.values():
            px, py = axial_to_pixel(hex_item.coord, size)
            verts = _hex_vertices(px + ox, py + oy, size)
            fill = _get_hex_fill(hex_item, color_mode, elev_span, bands)
            out.append(f'    <polygon points="{_points_str(verts)}" fill="{fill}" stroke="none"/>')
        out.append("  </g>")

    if "grid" in layers:
        grid_lw = "2.0" if config.style == "wargame" else "0.5"
        out.append('  <g id="layer-grid">')
        for hex_item in ws.hexes.values():
            px, py = axial_to_pixel(hex_item.coord, size)
            verts = _hex_vertices(px + ox, py + oy, size)
            out.append(
                f'    <polygon points="{_points_str(verts)}" fill="none" stroke="#555555" stroke-width="{grid_lw}"/>'
            )
        out.append("  </g>")

    if "contours" in layers:
        interval = config.contour_interval_m
        max_n = config.contour_max_crossings
        max_stroke = config.contour_max_stroke
        if interval <= 0:
            raise ValueError(f"contour_interval_m must be positive, got {interval!r}")
        if max_n <= 0:
            raise ValueError(f"contour_max_crossings must be positive, got {max_n!r}")
        out.append('  <g id="layer-contours">')
        for coord, hex_item in ws.hexes.items():
            ca = axial_to_pixel(coord, size)
            for nbr_coord in neighbors(coord):
                if nbr_coord < coord:
                    continue
                nbr = ws.hexes.get(nbr_coord)
                if nbr is None:
                    continue
                # Elevation is already metres; no scale factor (see png_export).
                lo_m = min(hex_item.elevation, nbr.elevation)
                hi_m = max(hex_item.elevation, nbr.elevation)
                n = int(hi_m / interval) - int(lo_m / interval)
                if n <= 0:
                    continue
                t = 1.0 if max_n == 1 else min((n - 1) / (max_n - 1), 1.0)
                stroke = 0.3 + t * (max_stroke - 0.3)
                v = round(187 * (1 - t) + 17 * t)
                color = f"#{v:02x}{v:02x}{v:02x}"
                cb = axial_to_pixel(nbr_coord, size)
                mx = (ca[0] + cb[0]) / 2 + ox
                my = (ca[1] + cb[1]) / 2 + oy
                dx = cb[0] - ca[0]
                dy = cb[1] - ca[1]
                dist = math.sqrt(dx * dx + dy * dy)
                if dist == 0:
                    continue
                px = -dy / dist
                py = dx / dist
                half = size / 2
                x1, y1 = mx + px * half, my + py * half
                x2, y2 = mx - px * half, my - py * half
                out.append(
                    f'    <line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}"'
                    f' stroke="{color}" stroke-width="{stroke:.2f}" stroke-linecap="round"/>'
                )
        out.append("  </g>")

    if "rivers" in layers:
        out.append('  <g id="layer-rivers">')
        # Every casing first, then every line.  Drawing each river's casing immediately
        # under its own line would let a later river's casing paint over an earlier
        # river's line wherever two run close together, which is exactly the confluence
        # the reader most needs to follow.
        bands = []  # type: ignore[assignment]
        for river in ws.rivers:
            # Banded by per-hex flow, so a river grows downstream instead of being drawn
            # at one width taken from its mouth.
            for run, sw in rivers.width_bands(
                river,
                ws.river_sides,
                config.river_min_width,
                config.river_max_width,
                config.river_width_steps,
                config.river_width_exponent,
            ):
                pts = []
                for corner in run:
                    px, py = corner_to_pixel(corner, size)
                    pts.append((px + ox, py + oy))
                bands.append((pts, sw * line_scale))  # type: ignore[attr-defined]

        outline = config.feature_outline * line_scale
        if outline > 0.0:
            out.append('    <g id="rivers-casing">')
            for pts, sw in bands:  # type: ignore[misc]
                out.append(
                    f'      <polyline points="{_points_str(pts)}" fill="none"'
                    f' stroke="{config.river_casing_color}"'
                    f' stroke-width="{sw + 2.0 * outline:.2f}"'
                    f' stroke-linecap="round" stroke-linejoin="round"/>'
                )
            out.append("    </g>")
        out.append('    <g id="rivers-line">')
        for pts, sw in bands:  # type: ignore[misc]
            out.append(
                f'      <polyline points="{_points_str(pts)}" fill="none"'
                f' stroke="{config.river_color}"'
                f' stroke-width="{sw:.2f}"'
                f' stroke-linecap="round" stroke-linejoin="round"/>'
            )
        out.append("    </g>")
        out.append("  </g>")

    if "roads" in layers:
        out.append('  <g id="layer-roads">')
        # One tier per edge and runs split at junctions, so a shared trunk is drawn
        # once and a track never paints over the primary road it branches from.
        legs = []
        for tier, leg in road_polylines(ws.road_edges, ws.hexes):
            style = _ROAD_SVG[tier]
            da = ""
            if style["dasharray"]:  # type: ignore[index]
                # The dash pattern scales too, or a track's dashes crowd into a solid
                # line on a large export and stretch to gaps on a small one.
                dashes = " ".join(
                    f"{float(v) * line_scale:.2f}"
                    for v in style["dasharray"].split()  # type: ignore[index]
                )
                da = f' stroke-dasharray="{dashes}"'
            pts = []
            for coord in leg:
                px, py = axial_to_pixel(coord, size)
                pts.append((px + ox, py + oy))
            legs.append((pts, float(style["stroke-width"]) * line_scale, style["stroke"], da))  # type: ignore[index]

        outline = config.feature_outline * line_scale
        if outline > 0.0:
            # Casings for every road before any road line, for the same reason as the
            # rivers: at a junction the branch's casing must not cut the trunk in half.
            # The casing is solid even under a dashed track — a dashed outline would
            # leave the track's own gaps unoutlined and it would break up again.
            out.append('    <g id="roads-casing">')
            for pts, lw, _stroke, _da in legs:
                out.append(
                    f'      <polyline points="{_points_str(pts)}" fill="none"'
                    f' stroke="{config.road_casing_color}"'
                    f' stroke-width="{lw + 2.0 * outline:.2f}"'
                    f' stroke-linecap="round" stroke-linejoin="round"/>'
                )
            out.append("    </g>")
        out.append('    <g id="roads-line">')
        for pts, lw, stroke, da in legs:
            out.append(
                f'      <polyline points="{_points_str(pts)}" fill="none"'
                f' stroke="{stroke}"'
                f' stroke-width="{lw:.2f}"'
                f' stroke-linecap="round" stroke-linejoin="round"{da}/>'
            )
        out.append("    </g>")
        gates = legend.gate_marks(ws, size)
        if gates:
            out.append('    <g id="roads-gates">')
            for px, py, kind, dx, dy in gates:
                out.append(f"      {_gate_marker(kind, px + ox, py + oy, dx, dy, size / 12.0)}")
            out.append("    </g>")
        out.append("  </g>")

    if "crossings" in layers:
        marks = legend.crossings(ws, size)
        if marks:
            out.append('  <g id="layer-crossings">')
            for px, py, kind, angle in marks:
                out.append(
                    f"    {_crossing_marker(kind, px + ox, py + oy, angle, scale=size / 12.0)}"
                )
            out.append("  </g>")

    # Over the rivers and the crossings, so a spring or white water on a forded reach
    # still shows.
    if "rivers" in layers:
        marks = legend.river_marks(ws, size)
        if marks:
            out.append('  <g id="layer-river-marks">')
            for px, py, kind, bearing in marks:
                mark = _river_mark(kind, px + ox, py + oy, bearing, size / 12.0, config.river_color)
                out.append(f"    {mark}")
            out.append("  </g>")

    if "anchorages" in layers:
        # One marker per shore point, however many routes embark there. Covers both
        # sea legs and ferry landings — the same thing as far as a reader is concerned.
        points = legend.anchorage_points(ws)
        if points:
            out.append('  <g id="layer-anchorages">')
            for coord in points:
                px, py = axial_to_pixel(coord, size)
                out.append(f"    {_anchorage_marker(px + ox, py + oy, scale=size / 12.0)}")
            out.append("  </g>")

    if "settlements" in layers:
        out.append('  <g id="layer-settlements">')
        for s in ws.settlements:
            px, py = axial_to_pixel(s.coord, size)
            out.append(f"    {_settlement_marker(s.tier, px + ox, py + oy, role=s.role)}")
        out.append("  </g>")

    if "labels" in layers:

        def centre(coord):
            px, py = axial_to_pixel(coord, size)
            return px + ox, py + oy

        placed = labels.place_labels(
            ws,
            centre,
            size,
            settlements="settlements" in layers,
            rivers="rivers" in layers,
        )
        # A pale halo under every name, painted as the text's own stroke, so a name stays
        # legible over dark forest or a road running under it.
        halo = max(1.0, size / 6.0)
        out.append(
            '  <g id="layer-labels" font-family="sans-serif" fill="black"'
            f' stroke="#ffffff" stroke-opacity="0.8" stroke-width="{halo:.2f}"'
            ' stroke-linejoin="round" paint-order="stroke">'
        )
        for lb in placed:
            attrs = f' font-size="{lb.size:.2f}"'
            if lb.bold:
                attrs += ' font-weight="bold"'
            if lb.river:
                attrs += (
                    f' font-family="serif" font-style="italic" fill="{config.river_casing_color}"'
                    f' transform="rotate({lb.angle:.1f} {lb.x:.2f} {lb.y:.2f})"'
                    ' class="river-label"'
                )
            out.append(
                f'    <text x="{lb.x:.2f}" y="{lb.y:.2f}" text-anchor="middle"'
                f' dominant-baseline="central"{attrs}>{_xml_escape(lb.text)}</text>'
            )
        out.append("  </g>")

    # Legend last so it paints over anything that reaches into the corner.
    if legend_m is not None:
        out.extend(_legend_svg(ws, config, legend_rows, legend_m, color_mode, ox, oy, w, h))

    out.append("</svg>")
    return "\n".join(out)


def save(ws: WorldState, path, config: SVGConfig | None = None) -> None:
    """Write SVG hex map to a file."""
    Path(path).write_text(render(ws, config), encoding="utf-8")
