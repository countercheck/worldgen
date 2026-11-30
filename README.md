# Worldgen

Hex-based procedural world generator for TTRPGs, worldbuilding, and wargaming.

- **Scale:** 1 hex = 1 km
- **Reproducible:** any world can be regenerated from a single integer seed
- **Pipelined:** each generation stage is a pure transformer — swap or extend without touching others

For a full reference of every calculation, formula, and config value, see
[docs/REFERENCE.md](docs/REFERENCE.md).

There is also a play layer. `campaign/` is a refereed Napoleonic campaign game played on a
generated world — one referee runs the clock, each commander is sent a link, and orders
travel by despatch rider at 10 km/h and can be intercepted. See
[docs/CAMPAIGN.md](docs/CAMPAIGN.md).

## Status

| Phase | Description | Status |
|---|---|---|
| 0 | Foundation — hex grid, pipeline, config | ✓ Complete |
| 1 | Terrain & Elevation — fBm noise, erosion, terrain classification | ✓ Complete |
| 2 | Hydrology — sink filling, flow accumulation, river networks | ✓ Complete |
| 3 | Climate & Biomes — temperature gradient, orographic moisture, Whittaker biomes | ✓ Complete |
| 4 | Settlements & Roads — cities, towns, villages, inter-urban & track roads | ✓ Complete |
| 5 | Export — JSON round-trip, SVG hex map, PNG raster | ✓ Complete |
| 6 | CLI — generate / render / presets commands | ✓ Complete |

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Always activate `.venv` before running `worldgen` — the CLI depends on the package being
installed in the active interpreter's environment. If you see
`ModuleNotFoundError: No module named 'worldgen'`, it means `worldgen` resolved to a
different Python (e.g. a global/pyenv interpreter) than the one you installed into. Run
`which worldgen` to check, then either activate `.venv` or re-run `pip install -e ".[dev]"`
in the interpreter you intend to use.

## Usage

```bash
worldgen generate --seed 42
worldgen generate --seed 42 --width 256 --height 256 --output-dir ./my_world
worldgen generate --seed 42 --width 256 --height 222 --grid-layout offset
worldgen generate --seed 42 --config path/to/config.json
```

`--grid-layout` picks the shape of the map. `axial` runs `q` over the width and `r` over
the height, which the flat-top hex transform shears into a leaning parallelogram. The
default, `offset`, uses odd-q offset column/row instead: the map is a **rectangle**,
with the north and south edges left **ragged** because odd columns sit half a hex lower
than even ones. Columns are spaced `1.5` hex-widths apart against `sqrt(3)` for rows, so
an offset map comes out square at `height ~= 0.87 * width`.

Outputs go to `./output/` by default:

```
output/
├── config.json          # WorldConfig used for this run
├── world.json           # full WorldState (JSON round-trip)
├── elevation.svg
├── terrain_class.svg
├── river_flow.svg
├── temperature.svg
├── moisture.svg
├── biome.svg
├── habitability_city.svg
├── habitability_town.svg
├── habitability_village.svg
├── settlements.svg
├── roads.svg
├── land_cover.svg
└── cultivation.svg
```

Re-render any attribute from a saved world without re-running the pipeline:

```bash
worldgen render --input output/world.json --attribute biome --output biome.svg
```

Available attributes: `elevation`, `terrain_class`, `river_flow`, `temperature`, `moisture`,
`biome`, `habitability_city`, `habitability_town`, `habitability_village`,
`settlements`, `roads`, `land_cover`, `cultivation`. `habitability` is accepted as a
shorthand for `habitability_city` — the widest catchment, and the one that decides where
the map's anchor settlements go.

## Web interface

```bash
worldgen serve                 # http://127.0.0.1:8000/, opens a browser tab
worldgen serve --port 9000 --no-open
```

A local page over the same pipeline: set the seed and any `WorldConfig` setting (the form
is built from `default_config.yaml`, help text and all), watch each stage report as it
runs, then pan and zoom the finished map in any export style or debug plate. Click a hex
to see everything it carries — elevation, climate, soil, its settlement and whose
territory it lies in. `world.json`, the config, and the map as SVG or PNG download from
the toolbar. An existing `worldgen.yaml` or `config.json` can be imported, and presets in
`./presets` are offered.

Maps are capped at 200x200 hexes, the default size; `--max-size` changes the cap. It
listens on `127.0.0.1` unless told otherwise. To put it behind a password, set
`WORLDGEN_PASSWORD`; the browser asks once, and any username is accepted. A password is
required to listen anywhere else:

```bash
WORLDGEN_PASSWORD='something long' worldgen serve --host 0.0.0.0 --no-open
```

The password travels with every request, so beyond this machine serve it over HTTPS (a
host such as Railway terminates TLS in front of it). `heightmap_path` and
`naming_pack_dirs` cannot be set from the page, since both name files on the machine
running the server.

## Importing a map

You can hand the generator a picture instead of letting it invent the terrain. The image
replaces the elevation stage; erosion, rivers, climate, biomes, settlements and roads all
run on top of it unchanged.

```bash
# the image is a greyscale heightmap
worldgen generate --heightmap dem.png --grid-layout offset --width 256 --height 222

# the image is only a land/sea stencil; the generator fills in the terrain
worldgen generate --heightmap coast.png --heightmap-mode coastline --seed 42
```

| Mode | The image is | Elevation comes from |
| --- | --- | --- |
| `elevation` (default) | a greyscale heightmap | the image — luminance maps linearly onto 0–1, black lowest, white highest |
| `coastline` | a land/sea stencil | the usual noise, shaped so that land sits above `sea_level` and sea below it |

`coastline` is the one you want for a hand-drawn continent: you supply the outline and the
generator invents plausible mountains, valleys and coasts inside it. Land is decided by
the alpha channel where a real share of the image is transparent — drawing on a
transparent background just works — and otherwise by brightness against
`heightmap_land_threshold`, which `heightmap_invert` flips. The stencil is authoritative,
so land drawn running off the edge of the map stays land; set `heightmap_coast_falloff` to
also ring the map with sea, which guarantees every river a coast to reach. Leave some sea
in the stencil: an all-land image has no coastline to anchor, and erosion will flood part
of it (you get a warning).

To check a conversion on its own, before paying for a full world:

```bash
worldgen import-heightmap --input coast.png --mode coastline \
    --output-dir ./out --grid-layout offset --width 128 --height 111
```

That writes `world.json`, `elevation.svg` and `terrain_class.svg` and runs nothing else.
It is also the faithful path: erosion does not run, so the elevations are exactly what the
image says.

A few things worth knowing:

- **Sizing.** The image is stretched to fill the grid on each axis, and each hex averages
  the pixels its footprint covers. "Stretch" is measured in grid indices, so use
  `--grid-layout offset` with `height ~= 0.87 * width` or the map is sheared into a
  parallelogram. Give an image at least as large as the grid; a smaller one is upsampled
  into blocks of equal elevation, which flattens terrain classification, and you get a
  warning.
- **Erosion still runs** under `generate`, and it renormalises elevation to span 0–1. In
  `elevation` mode that stretches a low-contrast heightmap's contrast and moves its coast;
  use `import-heightmap` when you need the image reproduced exactly. `coastline` mode is
  built to span the full range already, so its coastline is unaffected.
- The heightmap path is recorded in `world.json` as part of the config dump.

## Renaming a world

A world's settlements and major rivers are named last, by the cultures `naming_packs`
chooses (see [docs/CULTURE_PACKS.md](docs/CULTURE_PACKS.md)). To try other cultures on a
world you already have, without generating it again:

```bash
worldgen rename --input output/world.json --output norse.json --packs norse,welsh
worldgen rename --input output/world.json --output hive.json \
    --packs hive --cultures 1 --substrate-pack none --seed 7
worldgen export --input hive.json --output hive.svg
```

The ground, settlements and roads are unchanged; every name is new. The same world with
its own seed and config comes back with the names it already had.

## SVG export

```bash
worldgen export --input output/world.json --output world.svg
worldgen export --input output/world.json --output topo.svg --style topographic
worldgen export --input output/world.json --output wargame.svg --style wargame --hex-size 8
worldgen export --input output/world.json --output custom.svg \
    --color-mode land_cover --layers terrain,rivers,settlements,labels
```

Or via the Python API using `SVGConfig`:

```python
from worldgen.core.pipeline import GeneratorPipeline
from worldgen.core.config import WorldConfig
from worldgen.export.svg_export import save, SVGConfig

state = GeneratorPipeline(seed=42, config=WorldConfig()).run()

# default atlas style — biome colors, all layers
save(state, "world.svg", SVGConfig())

# topographic — elevation colors, terrain + rivers + grid only
save(state, "topo.svg", SVGConfig(style="topographic"))

# wargame — terrain colors, roads + settlements + grid
save(state, "wargame.svg", SVGConfig(style="wargame", hex_size=8.0))

# fully custom
save(
    state,
    "custom.svg",
    SVGConfig(
        color_mode="land_cover",
        layers={"terrain", "rivers", "settlements", "labels"},
        hex_size=16.0,
        padding=30,
    ),
)
```

`SVGConfig` options:

| Option | Default | Values |
|---|---|---|
| `style` | `"atlas"` | `"atlas"`, `"topographic"`, `"wargame"` |
| `color_mode` | `"biome"` | `"biome"`, `"terrain"`, `"land_cover"`, `"elevation"` |
| `layers` | all | any subset of `{"terrain", "rivers", "roads", "settlements", "labels", "grid", "anchorages", "crossings", "legend"}` |
| `hex_size` | `12.0` | pixels per hex |
| `padding` | `20` | border padding in pixels |
| `legend_corner` | `"top-right"` | `"top-right"`, `"bottom-left"` |
| `legend_scale` | `1.0` | legend size as a multiple of `hex_size` |
| `river_min_width` | `0.5` (PNG `1.0`) | width of the thinnest stream near its source, at the reference 12px hex |
| `river_max_width` | `4.0` | width at full flow, at the reference 12px hex |
| `river_width_steps` | `0` | `0` scales continuously with each river side's flow; a positive value quantises into that many discrete widths |
| `river_width_exponent` | `0.5` | curve applied to flow before it is mapped onto the width range; `1.0` is linear |

`style` is a shortcut that sets `color_mode` and `layers` together: `"topographic"` forces elevation coloring with terrain + rivers + grid; `"wargame"` forces terrain coloring with roads + rivers + settlements + grid + anchorages + crossings — a wargame map is read while moving units, so the features that gate movement matter as much as the roads. Both include the legend. For `"topographic"` and `"wargame"`, the `color_mode` and `layers` values are fixed by the style and any explicitly provided values are ignored. Only `"atlas"` (the default) uses the `color_mode` and `layers` you provide.

### Where settlements go

A site is scored on the land it can actually feed itself from, not on the biome of the
single hex it stands on. The **catchment** is the mean food value of every hex within
reach, so a town ringed by grassland beats one on an identical hex ringed by desert.

Reach depends on tier, so every hex is scored three times — at the city, town and village
cultivation radii (8 / 4 / 2 hexes) — and each tier is placed on its own surface. A
capital is chosen for the province it can draw on; a market town for the fields within
walking distance.

Food value comes from **soil quality**, a five-rung ladder — unusable, grazing, marginal,
arable, prime — decided by gradient, rainfall and position in the drainage. It used to come
from land cover, which said a hex was fertile *because grass grew on it*; that is backwards,
and it meant the map could not tell a floodplain from a chalk down. Grass on temperate
lowland is what you get after clearing or on thin soil, and the best ground in northern
Europe carried wildwood until somebody assarted it — so on `organic` maps, prime and arable
ground now stands under trees until a settlement clears it, and cleared ground yields more
than wood.

Water and wetland keep values of their own instead of a soil class, because neither is
ploughland: the sea is a fishery and a bog is a bog.

**Water is deliberately not zero** — a coastal site fishes. Scoring the sea at nothing
penalised coastal sites twice over: half their catchment counted as waste ground, and the
coastal bonus existed largely to repair the damage. Wetland sits *below* open water,
being neither good fishing nor good ploughing, which matches bog and marsh resisting
cultivation outright.

Fertile and marginal hexes are then scaled by a rainfall curve. This is a tent, not a
ramp — too dry is desert, too wet is leached and waterlogged — peaking across the same
`[biome_dry_precip_mm, biome_wet_precip_mm]` band the biome classifier uses, so the two
cannot disagree, and falling to zero at `food_drowned_precip_mm`. Land cover already buckets moisture coarsely, so the curve discriminates
*within* a band: the wet end of grassland is better farmland than the dry end.

On top of the catchment sit four flat site bonuses — river adjacency, coastal access, a
hill overlooking a plain, and a river confluence. These are binary within each term: a hex
with a river along one side scores the same as one with a river along three, and coastal
adjacency is radius 1 only. All nine values live in `WorldConfig`.

### Roads and anchorages

Routes between different settlement pairs share trunk segments, so each map edge is
awarded to the highest road tier that uses it and drawn exactly once, in ascending tier
order — a track branching off a primary road can never paint over the trunk it leaves.

Roads may cross water, but the water leg is not drawn, so a route would otherwise appear
to stop dead at the shore. The `"anchorages"` layer marks the land hex on each side of a
crossing with an anchor symbol, so a route that continues by boat reads as one.

### Roads and rivers

Rivers run along the **hexsides** between hexes, not through them, so a road beside a
river is simply on one bank. Which side of the water the road — and anything standing on
it — is on is always readable, which matters as soon as you are moving units around the
map, and nothing has to keep roads off the channel. Roads still follow river valleys,
because a valley floor is low, level ground that leads somewhere; the cost model rewards
that without being told about rivers.

Crossing a river is one step across a river side, charged once: `road_river_crossing_base`
for the crossing itself plus `road_river_crossing_flow` scaled by the river's flow, so a
big river costs a long detour to cross and a small stream far less. What the water is
decides what is built there, not how busy the road is: a road over water too big to wade
gets a **bridge** whatever its tier, a road over wadeable water uses the **ford** (a
primary road gets a bridge anyway), and every bridge on a finished map carries a road.
The `"crossings"` layer draws them at the side's midpoint, laid square across the
current: a bridge as a twin span with abutments, a ford as the same span broken. Bridges
are always drawn; fords only on major rivers, since a minor river can be waded almost
anywhere and a ford on it marks nothing a reader needs.

The old per-hex charge (`road_river_hex_cost`) and the river ferries that joined land a
delta or braid had sealed off (`road_ferry_max_hop`) are retired: no land is cut off by a
river along a hexside.

### River widths

Rivers are drawn at several discrete widths so flow is readable at a glance and two
rivers can be ranked against each other. Width comes from each river side's own `flow`,
not from the river's total, so a river visibly **grows downstream** rather than being
drawn end-to-end at the volume measured at its mouth.

Flow is not mapped onto width linearly. `river_flow` is drainage accumulation over the
basin maximum, and accumulation is roughly power-law distributed — on a typical map the
median river stretch sits near `0.02` and the 90th percentile near `0.13`. Mapped straight
onto the width range that spends the whole range on the last few hexes of the single
largest trunk and draws the other nine tenths of the network as one indistinguishable
hairline. `river_width_exponent` (default `0.5`, the square root — also what hydraulic
geometry gives for channel width against discharge) shapes the curve; `1.0` restores the
raw linear mapping and lower values widen small streams further.

By default (`river_width_steps=0`) width then tracks that curve continuously, so a river
tapers smoothly from headwater to mouth. That costs roughly one polyline per river side.

Set a positive `river_width_steps` to quantise into that many discrete widths instead.
Neighbouring segments sharing a width merge into one polyline, so a river costs a handful
of elements rather than one per side, and the result has the stepped look of a stream-order
map. Banding buckets the curved flow, so it spreads across the bands rather than piling
into the thinnest one. `river_width_steps=1` draws every river uniformly at
`river_max_width`.

### Line widths and hex size

River and road widths — and a track's dash pattern — are written for the default **12px
hex** and scale linearly from there, the same reference the settlement, anchorage and
crossing symbols use. Exporting at `hex_size=28` doubles-and-then-some every line rather
than leaving hairline rivers between huge hexes; exporting at 6 thins them to match.
Legend glyphs scale with `legend_scale` on the same basis, so the key always matches the
map it describes.

### Legend

The `"legend"` layer draws a key for whatever the map actually contains — fill categories
for the active `color_mode`, plus rows for rivers, each road tier present, anchorages
where any road meets water, fords and bridges where they exist, and each settlement tier
present. Symbols are drawn with the
same code as the map itself, so they always match.

Because the axial-to-pixel transform shears the grid into a parallelogram, a rectangular
hex map leaves large empty triangles at the top-right and bottom-left of the canvas. The
legend is placed flush against the map's edge inside one of them (`legend_corner`), so it
never covers terrain. On maps too narrow for it to fit, the panel is clamped into the
corner and its opaque backing keeps it readable. The legend scales with `hex_size`; bump
`legend_scale` to enlarge it on big exports.

`PNGConfig` takes the same `legend_corner` and `legend_scale` options, and also has
`"legend"` in its default layers. Row selection and panel placement are shared between the
two exporters in `worldgen/export/legend.py`; each one only draws the rows.

## Presets

Presets are JSON files that override any subset of `WorldConfig` fields. Place them in a `presets/` directory and load with `--config`:

```bash
worldgen presets                                      # list available presets
worldgen generate --seed 42 --config presets/island.json
```

No built-in presets ship with the project — create your own. Any field omitted in the JSON falls back to its `WorldConfig` default:

```json
{
    "width": 96,
    "height": 96,
    "regional_climate": "mediterranean",
    "max_elevation_m": 2400.0,
    "continent_falloff_edges": ["south", "east"],
    "target_city_count": 3,
    "target_town_count": 12
}
```

Key fields to customize per world type. Every physical setting is in real units — metres,
degrees Celsius, millimetres of rain a year — so a value means the same thing on any map:

| Field | Effect |
|---|---|
| `regional_climate` | `boreal`, `temperate`, `mediterranean`, `arid`, `tropical`. Sets mean temperature, rainfall, and which biomes the region can grow |
| `max_elevation_m` | the map's vertical scale: 800 downland, 1500 mixed uplands, 3000 an Alpine massif |
| `seabed_depth_m` | how deep the sea lies at the edge; with `max_elevation_m` this decides how much of the map is underwater |
| `continent_falloff_edges` | which edges the sea comes in from. `["west"]` gives a west coast running inland; `[]` a landlocked map |
| `noise_octaves` | fBm detail levels — more = rougher terrain |
| `erosion_droplets_per_hex` | whether the map has valleys. Below ~1 the rivers only scratch the noise |
| `target_city_count` / `target_town_count` | settlement density under `--model classic`; the `organic` model derives its own |

## Architecture

```
worldgen/
├── core/           # data types and pipeline only — no rendering, no file I/O
│   ├── hex.py          # Hex dataclass, enums (TerrainClass, Biome, LandCover, ...)
│   ├── world_state.py  # WorldState, River, RiverSide, Road (schema 2.0)
│   ├── hex_grid.py     # axial math, corners and sides, neighbors, A*, ring/range queries
│   ├── pipeline.py     # GeneratorPipeline, GeneratorStage base class
│   └── config.py       # WorldConfig — all tunable parameters
├── stages/         # pure transformers: stage.run(WorldState) -> WorldState
│   ├── elevation.py         # fractal Brownian motion + domain warping
│   ├── erosion.py           # particle-based hydraulic erosion
│   ├── terrain_class.py     # ocean / coast / flat / hill / mountain
│   ├── hydrology.py         # lakes on hexes, then rivers along hexsides
│   ├── hydrology_fill.py    # sink fill, flow direction, flow accumulation
│   ├── hydrology_rivers.py  # river tracing, lake drainage, routing on corners
│   ├── corner_drainage.py   # the corner graph rivers drain on (shared with erosion)
│   ├── riverside.py         # what the river sides mean to every later stage
│   ├── climate.py           # temperature gradient, orographic moisture
│   ├── biomes.py            # Whittaker-style temp × moisture → biome
│   ├── land_cover.py        # land cover classification
│   ├── habitability.py      # per-tier catchment score for settlement placement
│   ├── city_town.py         # city & town placement
│   ├── interurban_roads.py  # inter-settlement road network
│   ├── cultivation.py       # city/town and village cultivation rings
│   ├── village_placement.py # village placement
│   └── village_tracks.py    # village-scale track roads
├── export/         # all file I/O lives here
│   ├── json_export.py  # WorldState ↔ JSON
│   ├── svg_export.py   # hex map → SVG
│   └── png_export.py   # rasterised map via Pillow
├── render/         # matplotlib debug viewer (never imported by stages)
│   └── debug_viewer.py
├── web/            # `worldgen serve`: local web interface (imported by nothing else)
│   ├── server.py       # stdlib HTTP server, progress as Server-Sent Events
│   ├── jobs.py         # generation runs on a worker thread
│   ├── schema.py       # the config form, read from default_config.yaml
│   ├── views.py        # map views and click → hex lookup
│   └── static/         # the page: HTML, CSS, JS, no build step
└── cli.py
```

**Rules that are never violated:**

- `core/` has no rendering or I/O
- Stages are pure transformers — they receive and return `WorldState`
- All random calls use a seeded `numpy.random.Generator` passed explicitly — no global state
- All tunable parameters live in `WorldConfig` — nothing hardcoded in stage logic

## Generation pipeline

```
ElevationStage → ErosionStage → TerrainClassificationStage → HydrologyStage → …
```

The full pipeline runs 14 stages, continuing through climate, biomes, land cover, habitability,
city/town placement, inter-urban roads, cultivation, village placement, village tracks, and
village cultivation. Each stage receives the full `WorldState` and returns it with new fields
populated. Stages are composed in `GeneratorPipeline`:

```python
from worldgen.core.config import WorldConfig
from worldgen.core.pipeline import GeneratorPipeline
from worldgen.stages.elevation import ElevationStage
from worldgen.stages.erosion import ErosionStage
from worldgen.stages.terrain_class import TerrainClassificationStage
from worldgen.stages.hydrology import HydrologyStage

cfg = WorldConfig(width=128, height=128)
pipeline = GeneratorPipeline(seed=42, config=cfg)
pipeline.add_stage(ElevationStage).add_stage(ErosionStage).add_stage(
    TerrainClassificationStage
).add_stage(HydrologyStage)
state = pipeline.run()
```

## Configuration

All parameters are in `WorldConfig`. Key knobs:

```python
WorldConfig(
    width=128,
    height=128,
    # Elevation is metres above sea level; sea level is the datum, so it is zero by
    # definition rather than a setting.
    max_elevation_m=1500.0,  # the map's vertical scale
    seabed_depth_m=200.0,  # how deep the sea lies at the edge
    noise_octaves=6,  # fBm detail levels
    erosion_droplets_per_hex=3.0,  # per land hex, so it means the same at any map size
    channel_min_discharge=20000.0,  # catchment km2 x runoff mm needed to cut a channel
    regional_climate="temperate",  # sets mean temperature (10 C) and rainfall (800 mm)
    target_city_count=6,
    target_town_count=24,
    road_steep_cost=10.0,  # cost multiplier for steep hexes
)
```

A config file that sets a setting the generator no longer has still loads: retired names
warn and name their replacement, so an old file keeps working while telling you what to
change. `worldgen init-config` writes a fully commented template with every setting in it.

Save / load a config:

```bash
# save the config used for a run
worldgen generate --seed 42 --output-dir ./my_world
# reload it
worldgen generate --seed 42 --config ./my_world/config.json
```

## Development

```bash
python3 -m pytest          # run tests
python3 -m ruff check .    # lint
python3 -m ruff format .   # format
python3 -m mypy            # type check
python3 -m vulture         # dead code
```

Tests assert structural invariants rather than exact values (outputs are seed-dependent). Key invariants checked: rivers reach ocean, no accumulation decrease downstream, river paths are connected, same seed → same output.

Requires Python 3.11+.
