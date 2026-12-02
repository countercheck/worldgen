# Vulture's whitelist: names it reports as unused that are to stay.
#
# Not a module anyone imports. Vulture reads it alongside `worldgen/` (see
# `[tool.vulture]` in pyproject.toml), and every name here counts as used. Ruff skips it.
#
# Regenerate the raw list with `vulture worldgen --make-whitelist`. Then sort each line
# into one of the sections below.

# --- False positives: called by a framework, or read by name from YAML ---------------
# Click commands, the HTTP handler's hooks, dataclass fields filled from a config or a
# culture pack, report fields read by whoever prints the report.
land_hexes  # unused variable (worldgen/analysis/drainage.py:357)
river_count  # unused variable (worldgen/analysis/drainage.py:360)
mean_channel_length  # unused variable (worldgen/analysis/drainage.py:368)
median_channel_length  # unused variable (worldgen/analysis/drainage.py:369)
headwater_azimuth_concentration  # unused variable (worldgen/analysis/drainage.py:371)
parallel_pair_fraction  # unused variable (worldgen/analysis/drainage.py:373)
joined_pair_fraction  # unused variable (worldgen/analysis/drainage.py:374)
long_side_by_side_fraction  # unused variable (worldgen/analysis/drainage.py:376)
render_map  # unused function (worldgen/cli.py:301)
export_svg  # unused function (worldgen/cli.py:399)
import_heightmap  # unused function (worldgen/cli.py:512)
init_config  # unused function (worldgen/cli.py:608)
presets  # unused function (worldgen/cli.py:630)
serve  # unused function (worldgen/cli.py:657)
road_track_pct  # unused variable (worldgen/core/config.py:1411)
StageReporter  # unused variable (worldgen/core/pipeline.py:14)
INF  # unused variable (worldgen/core/routing.py:52)
__getattr__  # unused function (worldgen/export/__init__.py:13)
__dir__  # unused function (worldgen/export/__init__.py:19)
compound  # unused variable (worldgen/naming/packs/schema.py:58)
river_on  # unused variable (worldgen/naming/packs/schema.py:62)
description  # unused variable (worldgen/naming/packs/schema.py:64)
bare  # unused variable (worldgen/naming/packs/schema.py:65)
server_version  # unused variable (worldgen/web/server.py:118)
_.log_message  # unused method (worldgen/web/server.py:133)
_.do_GET  # unused method (worldgen/web/server.py:160)
_.do_POST  # unused method (worldgen/web/server.py:184)
_.daemon_threads  # unused attribute (worldgen/web/server.py:310)

# --- Baseline: used only by tests or scripts, never by the generator ----------------
# Either the generator should start using them, or they should move into the tests that
# need them, or they should go. Tracked as tech debt. Remove each line once it's settled.
_.treeline_m  # unused method (worldgen/core/config.py:2038)
_.to_yaml  # unused method (worldgen/core/config.py:2169)
terrain_labels  # unused function (worldgen/core/hex.py:113)
corner_sides  # unused function (worldgen/core/hex_grid.py:210)
corner_id  # unused function (worldgen/core/hex_grid.py:233)
side_id  # unused function (worldgen/core/hex_grid.py:238)
parse_corner  # unused function (worldgen/core/hex_grid.py:243)
parse_side  # unused function (worldgen/core/hex_grid.py:250)
astar_to_any  # unused function (worldgen/core/hex_grid.py:333)
water_transitions  # unused function (worldgen/core/hex_grid.py:430)
split_path_on_water  # unused function (worldgen/core/hex_grid.py:539)
_.all_land  # unused method (worldgen/core/world_state.py:267)
_.all_open_water  # unused method (worldgen/core/world_state.py:277)
_.alphabet  # unused method (worldgen/naming/conlang.py:274)
_._bulk_reach  # unused method (worldgen/stages/cities.py:121)
_._break_points  # unused method (worldgen/stages/cities.py:151)
_corner_routing  # unused function (worldgen/stages/erosion.py:273)
haulage_range  # unused function (worldgen/stages/haulage.py:82)
make_bulk_cost  # unused function (worldgen/stages/haulage.py:150)
pheromone_discount  # unused function (worldgen/stages/road_cost.py:285)

# --- Baseline: referenced nowhere at all ---------------------------------------------
RoutingError  # unused class (worldgen/core/errors.py:1)
Road  # unused class (worldgen/core/world_state.py:91)
_.all_inland_water  # unused method (worldgen/core/world_state.py:283)
_.all_water  # unused method (worldgen/core/world_state.py:289)
