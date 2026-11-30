import time
from pathlib import Path
from typing import Any

import click

from .core.config import HEIGHTMAP_MODES, WorldConfig
from .core.hex_grid import GRID_LAYOUTS
from .core.pipeline import GeneratorPipeline
from .stages import MODELS, stages_for


def _report_stage(index: int, total: int, name: str, elapsed: float | None) -> None:
    """Print one line per stage, filling in the time when the stage returns.

    The name goes out before the work starts and the duration is appended after, so a
    slow stage shows what is running rather than appearing after the fact. A 96x96
    organic run spends most of its time in two stages, and without this it looks wedged.
    """
    if elapsed is None:
        label = name.removesuffix("Stage")
        click.echo(f"  [{index:>2}/{total}] {label:<26}", nl=False)
    else:
        click.echo(f"{elapsed:7.1f}s")


@click.group()
def cli():
    """Procedural world generator."""


def _load_world_config(config_path: str | None) -> WorldConfig:
    """One loader for every command that takes --config.

    The dispatch on extension used to be copied per command, and the copies had already
    diverged: one wrapped errors in `ClickException`, another let the same bad file
    escape as a raw traceback.  Everything a user can get wrong — a missing file,
    malformed YAML or JSON, a value the config rejects — comes out as a clean message.
    """
    if not config_path:
        return WorldConfig()
    try:
        if config_path.lower().endswith((".yaml", ".yml")):
            import yaml

            try:
                return WorldConfig.from_yaml(config_path)
            except yaml.YAMLError as exc:
                raise click.ClickException(
                    f"config {config_path!r} is not valid YAML: {exc}"
                ) from exc
        return WorldConfig.from_json(config_path)
    except (FileNotFoundError, IsADirectoryError) as exc:
        raise click.ClickException(f"config {config_path!r} could not be opened: {exc}") from exc
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc


@cli.command()
@click.option("--seed", type=int, default=42, help="Random seed")
@click.option("--config", type=str, default=None, help="Config JSON file")
@click.option("--output-dir", type=str, default="./output", help="Output directory")
@click.option("--width", type=int, default=None, help="Map width in hexes")
@click.option("--height", type=int, default=None, help="Map height in hexes")
@click.option(
    "--grid-layout",
    type=click.Choice(GRID_LAYOUTS, case_sensitive=False),
    default=None,
    help=(
        "Grid shape. 'axial' draws a leaning parallelogram; 'offset' draws a rectangle "
        "with ragged north and south edges."
    ),
)
@click.option(
    "--model",
    type=click.Choice(MODELS, case_sensitive=False),
    default=None,
    help=(
        "Settlement and road model to run. Overrides the config's `model` field; "
        "defaults to what the config says (organic if it says nothing)."
    ),
)
@click.option(
    "--heightmap",
    type=str,
    default=None,
    help=(
        "Read the terrain from an image instead of generating it. Replaces the noise "
        "elevation stage; everything downstream is unchanged."
    ),
)
@click.option(
    "--heightmap-mode",
    type=click.Choice(HEIGHTMAP_MODES, case_sensitive=False),
    default=None,
    help=(
        "How to read --heightmap. 'elevation' treats it as a greyscale heightmap; "
        "'coastline' treats it as a land/sea stencil and fills it with generated terrain."
    ),
)
def generate(
    seed: int,
    config: str,
    output_dir: str,
    width: int,
    height: int,
    grid_layout: str,
    model: str,
    heightmap: str,
    heightmap_mode: str,
):
    """Generate a world."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    cfg = _load_world_config(config)

    if width:
        cfg.width = width
    if height:
        cfg.height = height
    if grid_layout:
        cfg.grid_layout = grid_layout.lower()
    if heightmap:
        cfg.heightmap_path = heightmap
    if heightmap_mode:
        cfg.heightmap_mode = heightmap_mode.lower()
    # The model rides in the config so that world.json records which model made the map —
    # seed plus config is the reproduction record, and the model changes everything after
    # the terrain. The flag, when given, overrides what the config file said.
    if model:
        cfg.model = model.lower()

    click.echo(f"Generating world with seed {seed}...")
    click.echo(f"  Size: {cfg.width}×{cfg.height} ({cfg.grid_layout})")
    click.echo(f"  Model: {cfg.model}")
    if cfg.heightmap_path:
        click.echo(f"  Heightmap: {cfg.heightmap_path} ({cfg.heightmap_mode})")

    from .export.heightmap_import import HeightmapError
    from .naming.packs import CulturePackError

    pipeline = GeneratorPipeline(seed, cfg)
    for stage in stages_for(cfg, cfg.model):
        pipeline.add_stage(stage)
    started = time.perf_counter()
    try:
        state = pipeline.run(on_stage=_report_stage)
    except (HeightmapError, CulturePackError) as exc:
        # Only the user-input failures — a bad image, a bad or missing culture pack; a
        # plain ValueError from a downstream stage is a bug and keeps its traceback.
        raise click.ClickException(str(exc)) from exc

    click.echo("Writing output...")
    cfg.to_json(str(output_path / "config.json"))

    from .export.json_export import save as save_json
    from .render.debug_viewer import DEBUG_LAYERS, HAULAGE_LAYERS
    from .render.debug_viewer import render as render_debug

    save_json(state, str(output_path / "world.json"))

    layers = list(DEBUG_LAYERS)
    if cfg.model == "organic":
        layers += HAULAGE_LAYERS

    for index, layer in enumerate(layers, start=1):
        _report_stage(index, len(layers), layer, None)
        drawing = time.perf_counter()
        render_debug(state, layer, str(output_path / f"{layer}.svg"))
        _report_stage(index, len(layers), layer, time.perf_counter() - drawing)

    click.echo(f"✓ Done in {time.perf_counter() - started:.1f}s → {output_dir}")


@cli.command()
@click.option("--input", "input_path", type=str, required=True, help="Input world.json file")
@click.option("--output", type=str, required=True, help="Output world.json file")
@click.option(
    "--config",
    "config_path",
    type=str,
    default=None,
    help="Config YAML/JSON file. Only its naming_* settings are used.",
)
@click.option(
    "--packs",
    type=str,
    default=None,
    help="Comma-separated culture packs, one per region in order (overrides naming_packs).",
)
@click.option(
    "--cultures", type=int, default=None, help="Number of culture regions (overrides config)."
)
@click.option(
    "--substrate-pack",
    type=str,
    default=None,
    help="Pack that names the rivers; 'none' for no older people (overrides config).",
)
@click.option(
    "--seed",
    type=int,
    default=None,
    help="Naming seed. Defaults to the world's own seed.",
)
def rename(
    input_path: str,
    output: str,
    config_path: str | None,
    packs: str | None,
    cultures: int | None,
    substrate_pack: str | None,
    seed: int | None,
):
    """Name a saved world again, with other cultures.

    The ground, settlements and roads are kept; every settlement and river is renamed.
    """
    import dataclasses

    from .export.json_export import load as load_json
    from .export.json_export import save as save_json
    from .naming.packs import CulturePackError
    from .stages import rename as rename_world

    click.echo(f"Loading {input_path}...")
    try:
        state = load_json(input_path)
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
    recorded = state.metadata.get("config")
    if not isinstance(recorded, dict):
        raise click.ClickException(
            f"{input_path} does not record the config it was made with, so it cannot be renamed"
        )

    # The world's own config, so the stage reads the ground with the settings that made it;
    # then the naming settings, and only those, from the file and the flags.
    settings = dict(recorded)
    if config_path:
        chosen = _load_world_config(config_path)
        naming = {f.name for f in dataclasses.fields(chosen) if f.name.startswith("naming_")}
        settings.update({k: getattr(chosen, k) for k in naming})
    if packs is not None:
        settings["naming_packs"] = tuple(p.strip() for p in packs.split(",") if p.strip())
        if cultures is None:
            settings["naming_cultures"] = max(
                settings.get("naming_cultures", 0), len(settings["naming_packs"])
            )
    if cultures is not None:
        settings["naming_cultures"] = cultures
    if substrate_pack is not None:
        none = substrate_pack.lower() == "none"
        settings["naming_substrate"] = not none
        settings["naming_substrate_pack"] = "" if none else substrate_pack
    try:
        cfg = WorldConfig.from_dict(settings)
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
    if cfg.naming_cultures <= 0:
        raise click.ClickException("naming_cultures is 0: there would be no one to name the world")

    seed = state.seed if seed is None else seed
    try:
        state = rename_world(state, cfg, seed)
    except CulturePackError as exc:
        raise click.ClickException(str(exc)) from exc

    for c in state.metadata["cultures"]:
        click.echo(f"  {c['role']:<9} {c['name']}" + (f" ({c['pack']})" if c["pack"] else ""))
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    save_json(state, output)
    click.echo(f"✓ Saved to {output}")


_ATTRIBUTES = [
    "elevation",
    "terrain_class",
    "river_flow",
    "drainage",
    "alluvium",
    "temperature",
    "moisture",
    "biome",
    "habitability",
    "habitability_city",
    "habitability_town",
    "habitability_village",
    "settlements",
    "roads",
    "land_cover",
    "cultivation",
    "territory",
    "soil",
    "land_use",
    "rural_population",
]


@cli.command(name="render")
@click.option("--input", "input_path", type=str, required=True, help="Input world.json file")
@click.option(
    "--attribute",
    type=click.Choice(_ATTRIBUTES, case_sensitive=False),
    default="terrain_class",
    show_default=True,
    help="Attribute to render.",
)
@click.option("--output", type=str, required=True, help="Output SVG file")
def render_map(input_path: str, attribute: str, output: str):
    """Render a saved world from world.json."""
    from .export.json_export import load as load_json
    from .render.debug_viewer import render as render_debug

    click.echo(f"Loading {input_path}...")
    try:
        state = load_json(input_path)
        click.echo(f"Rendering {attribute}...")
        render_debug(state, attribute, output)
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(f"✓ Saved to {output}")


_STYLES = ["atlas", "topographic", "wargame"]
_COLOR_MODES = ["biome", "terrain", "land_cover", "soil", "land_use", "elevation"]
_DEFAULT_LAYERS = {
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
_ALLOWED_LAYERS = _DEFAULT_LAYERS | {"contours"}
_CONFIG_LAYERS_SOURCE = "export.layers in config"


def _parse_layers_value(
    value: str | list[str] | tuple[str, ...] | set[str], source: str
) -> set[str]:
    """Parse layer config from CSV string or iterable and validate allowed names."""
    if isinstance(value, str):
        parsed = [layer.strip() for layer in value.split(",") if layer.strip()]
    elif isinstance(value, (list, tuple, set)):
        parsed = []
        for layer in value:
            if not isinstance(layer, str):
                raise click.ClickException(
                    f"{source} must be a list of strings or a comma-separated string."
                )
            stripped = layer.strip()
            if stripped:
                parsed.append(stripped)
    else:
        raise click.ClickException(
            f"{source} must be a list of strings or a comma-separated string."
        )

    unknown = set(parsed) - _ALLOWED_LAYERS
    if unknown:
        allowed = ", ".join(sorted(_ALLOWED_LAYERS))
        raise click.ClickException(
            f"Unknown layer(s): {', '.join(sorted(unknown))}. Allowed: {allowed}"
        )
    return set(parsed)


def _load_export_section(config_path: str) -> dict[str, Any]:
    """Load and validate the optional top-level `export` config mapping."""
    if config_path.lower().endswith((".yaml", ".yml")):
        import yaml

        with open(config_path) as f:
            raw = yaml.safe_load(f)
    else:
        import json as _json

        with open(config_path) as f:
            raw = _json.load(f)

    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise click.ClickException("Config root must be a mapping/object.")

    export_section = raw.get("export", {})
    if export_section is None:
        return {}
    if not isinstance(export_section, dict):
        raise click.ClickException("'export' section must be a mapping/object.")
    return export_section


@cli.command(name="export")
@click.option("--input", "input_path", type=str, required=True, help="Input world.json file")
@click.option("--output", type=str, required=True, help="Output SVG file")
@click.option("--config", "config_path", type=str, default=None, help="Config YAML/JSON file")
@click.option(
    "--style",
    type=click.Choice(_STYLES, case_sensitive=False),
    default=None,
    help="Visual style preset (overrides config file). Choices: atlas, topographic, wargame.",
)
@click.option(
    "--color-mode",
    type=click.Choice(_COLOR_MODES, case_sensitive=False),
    default=None,
    help="Hex fill color source (overrides config file). Choices: biome, terrain, land_cover, soil, land_use, elevation.",
)
@click.option(
    "--layers",
    default=None,
    help="Comma-separated layers to include (overrides config file). "
    "Choices: terrain,rivers,roads,settlements,labels,grid,contours",
)
@click.option(
    "--hex-size", type=float, default=None, help="Hex size in pixels (overrides config file)."
)
@click.option(
    "--padding", type=int, default=None, help="Border padding in pixels (overrides config file)."
)
def export_svg(
    input_path: str,
    output: str,
    config_path: str | None,
    style: str | None,
    color_mode: str | None,
    layers: str | None,
    hex_size: float | None,
    padding: int | None,
) -> None:
    """Export a saved world as an SVG hex map."""
    from .export.json_export import load as load_json
    from .export.svg_export import SVGConfig
    from .export.svg_export import save as save_svg

    # Start with SVGConfig defaults, then override with config file, then CLI flags
    svg_kwargs: dict[str, Any] = {
        "style": "atlas",
        "color_mode": "biome",
        "hex_size": 12.0,
        "padding": 20,
        "layers": set(_DEFAULT_LAYERS),
    }

    if config_path:
        export_section = _load_export_section(config_path)
        for key in (
            "style",
            "color_mode",
            "hex_size",
            "padding",
            "contour_interval_m",
            "contour_max_crossings",
            "contour_max_stroke",
            "legend_corner",
            "legend_scale",
            "river_min_width",
            "river_max_width",
            "river_width_steps",
            "river_width_exponent",
            "feature_outline",
            "river_color",
            "river_casing_color",
            "road_casing_color",
        ):
            if key in export_section:
                svg_kwargs[key] = export_section[key]
        if "layers" in export_section:
            svg_kwargs["layers"] = _parse_layers_value(
                export_section["layers"], _CONFIG_LAYERS_SOURCE
            )

    # CLI flags override config file (only when explicitly provided)
    if style is not None:
        svg_kwargs["style"] = style
    if color_mode is not None:
        svg_kwargs["color_mode"] = color_mode
    if hex_size is not None:
        svg_kwargs["hex_size"] = hex_size
    if padding is not None:
        svg_kwargs["padding"] = padding
    if layers is not None:
        svg_kwargs["layers"] = _parse_layers_value(layers, "--layers")

    unknown_cfg = svg_kwargs["layers"] - _ALLOWED_LAYERS
    if unknown_cfg:
        allowed = ", ".join(sorted(_ALLOWED_LAYERS))
        raise click.ClickException(
            f"Unknown layer(s) in config: {', '.join(sorted(unknown_cfg))}. Allowed: {allowed}"
        )

    click.echo(f"Loading {input_path}...")
    try:
        state = load_json(input_path)
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc

    cfg = SVGConfig(**svg_kwargs)
    try:
        save_svg(state, output, cfg)
    except ValueError as exc:
        raise click.ClickException(f"Bad export setting: {exc}") from exc
    click.echo(f"✓ Saved to {output}")


@cli.command(name="import-heightmap")
@click.option("--input", "input_path", type=str, required=True, help="Input image file")
@click.option("--output-dir", type=str, default="./output", help="Output directory")
@click.option("--config", "config_path", type=str, default=None, help="Config YAML/JSON file")
@click.option(
    "--mode",
    type=click.Choice(HEIGHTMAP_MODES, case_sensitive=False),
    default=None,
    help=(
        "'elevation' reads the image as a greyscale heightmap; 'coastline' reads it as a "
        "land/sea stencil and fills it with generated terrain. Defaults to the config's "
        "heightmap_mode, itself 'elevation'."
    ),
)
@click.option("--width", type=int, default=None, help="Map width in hexes")
@click.option("--height", type=int, default=None, help="Map height in hexes")
@click.option(
    "--grid-layout",
    type=click.Choice(GRID_LAYOUTS, case_sensitive=False),
    default=None,
    help=(
        "Grid shape. 'offset' is usually the one you want here: it draws a rectangle, so "
        "an imported image is not sheared into a parallelogram."
    ),
)
@click.option(
    "--seed",
    type=int,
    default=42,
    show_default=True,
    help=(
        "Seeds the terrain in 'coastline' mode. In 'elevation' mode the image decides "
        "everything and this only stamps the world's seed."
    ),
)
def import_heightmap(
    input_path: str,
    output_dir: str,
    config_path: str,
    mode: str,
    width: int,
    height: int,
    grid_layout: str,
    seed: int,
) -> None:
    """Convert an image into elevation, without generating anything else.

    Runs the import and terrain classification alone, so you can check where the coast
    actually landed before paying for a full world.  Erosion does not run, which means
    this is also the faithful path: the elevations written here are exactly what the
    image says, where `generate` would renormalise them.
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    cfg = _load_world_config(config_path)

    if width:
        cfg.width = width
    if height:
        cfg.height = height
    if grid_layout:
        cfg.grid_layout = grid_layout.lower()
    cfg.heightmap_path = input_path
    if mode:
        # Only when actually given, so a `heightmap_mode` from --config is not silently
        # overwritten by this option's default — the same rule `generate` follows.
        cfg.heightmap_mode = mode.lower()

    click.echo(f"Importing {input_path} as {cfg.heightmap_mode}...")
    click.echo(f"  Size: {cfg.width}×{cfg.height} ({cfg.grid_layout})")

    from .export.heightmap_import import HeightmapError
    from .stages.terrain_class import TerrainClassificationStage

    # The elevation slot comes from the shared registry, so whatever stages_for resolves
    # it to (the swap is its job, not this command's) is what runs here.  Erosion is
    # deliberately absent — skipping it is what makes this the faithful path — so the
    # list is the slot plus classification, not a truncation of the full pipeline.
    elevation_stage = stages_for(cfg)[0]
    pipeline = GeneratorPipeline(seed, cfg)
    pipeline.add_stage(elevation_stage).add_stage(TerrainClassificationStage)
    try:
        state = pipeline.run()
    except HeightmapError as exc:
        raise click.ClickException(str(exc)) from exc

    from .export.json_export import save as save_json
    from .render.debug_viewer import render as render_debug

    save_json(state, str(output_path / "world.json"))
    render_debug(state, "elevation", str(output_path / "elevation.svg"))
    render_debug(state, "terrain_class", str(output_path / "terrain_class.svg"))
    click.echo(f"✓ Written to {output_dir}")


@cli.command(name="init-config")
@click.option(
    "--output",
    type=str,
    default="worldgen.yaml",
    show_default=True,
    help="Path to write the default config file.",
)
@click.option("--force", is_flag=True, default=False, help="Overwrite existing file.")
def init_config(output: str, force: bool) -> None:
    """Write the default annotated worldgen.yaml to disk."""
    out = Path(output)
    if out.exists() and not force:
        raise click.ClickException(f"{output} already exists. Use --force to overwrite.")
    out.parent.mkdir(parents=True, exist_ok=True)
    template = Path(__file__).parent / "default_config.yaml"
    import shutil

    shutil.copyfile(template, out)
    click.echo(f"✓ Written to {output}")


@cli.command()
def presets():
    """List the presets in ./presets."""
    # `./presets`, not a directory beside the installed package. The README tells users to
    # "place them in a `presets/` directory" and loads them as `--config presets/foo.json`,
    # which is a path relative to where the command is run; looking next to `__file__`
    # searched the source tree in an editable install and site-packages in a real one, so
    # a user following the README saw nothing whatever they did.
    #
    # An empty result is not an error — no presets ship with the project by design, and
    # having none is the normal state — but it has to say so. It used to print nothing at
    # all when the directory existed and was empty, which read as a hang or a bug.
    presets_dir = Path.cwd() / "presets"
    found = sorted(presets_dir.glob("*.json")) if presets_dir.is_dir() else []
    if not found:
        click.echo(f"No presets found in {presets_dir}")
        click.echo("A preset is a JSON file overriding any subset of WorldConfig fields;")
        click.echo("write one there and load it with: worldgen generate --config <path>")
        return
    for preset in found:
        click.echo(f"  {preset.stem}")


# The loopback names: a server bound to one of these is reachable only from this machine.
_LOOPBACK = ("127.0.0.1", "localhost", "::1")


@cli.command()
@click.option("--host", type=str, default="127.0.0.1", help="Address to listen on")
@click.option("--port", type=int, default=8000, help="Port to listen on")
@click.option("--open/--no-open", "open_browser", default=True, help="Open a browser tab")
@click.option(
    "--max-size",
    type=click.IntRange(min=1),
    default=200,
    show_default=True,
    help="Largest map width or height, in hexes, the page may ask for",
)
def serve(host: str, port: int, open_browser: bool, max_size: int) -> None:
    """Run the web interface: edit the config, generate, and inspect the map.

    Set WORLDGEN_PASSWORD to put the page behind a password; the browser asks for it once.
    It is required to listen on anything but this machine.
    """
    import os

    from .web.server import make_server

    # An environment variable, not an option: a password on the command line is visible
    # to every user of the machine in the process list, and lands in shell history.
    password = os.environ.get("WORLDGEN_PASSWORD") or None
    if password is None and host not in _LOOPBACK:
        raise click.ClickException(
            f"--host {host} would let anyone who can reach it run the generator. "
            "Set WORLDGEN_PASSWORD to listen beyond this machine."
        )

    # Presets are read from ./presets, as `worldgen presets` reads them.
    server = make_server(host, port, Path.cwd() / "presets", password=password, max_size=max_size)
    url = f"http://{host}:{server.server_address[1]}/"
    click.echo(f"Serving the world generator at {url} (Ctrl-C to stop)")
    if password is not None:
        click.echo("  Password required (from WORLDGEN_PASSWORD); any username will do.")
    if open_browser:
        import webbrowser

        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        click.echo("Stopped.")
    finally:
        server.store.shutdown()  # type: ignore[attr-defined]
        server.server_close()


if __name__ == "__main__":
    cli()
