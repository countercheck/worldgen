"""World builders shared by the test suite.

Four test modules each carried a private `_build_pipeline` that restated the production
stage list, stage for stage.  Five copies of one ordering meant a stage added to the CLI
but missed in a fixture would leave those tests asserting about a pipeline nobody runs.
Everything here builds on `worldgen.stages.stages_for`, which is the same list the CLI
uses — `default_stages` resolved against the config, so a fixture that sets a heightmap
gets the image importer in place of the noise stage exactly as a real run would.

Worlds are memoised for the session.  Several modules want the same 64x64 seed-42 world,
and generating it once rather than once per module is what keeps the suite fast enough to
run on every commit.
"""

from worldgen.core.config import WorldConfig
from worldgen.core.pipeline import GeneratorPipeline
from worldgen.stages import stages_for


def build_pipeline(
    seed: int = 42,
    width: int = 64,
    height: int = 64,
    model: str = "classic",
    until: str | None = None,
    **cfg_overrides,
) -> GeneratorPipeline:
    """A pipeline over the production stage list.

    *until* stops after the stage of that class name, for tests that only care about an
    early attribute and should not pay for settlement and road generation.  Overrides win
    the production defaults, so a caller can vary anything it needs to.

    The two elevation stages are interchangeable as far as *until* is concerned: a caller
    that sets `heightmap_path` gets `ImageElevationStage` in the slot, and asking to stop
    after "ElevationStage" means the same thing either way.  Without that, adding a
    heightmap to an existing `until="ElevationStage"` call would fail on a name that is
    an implementation detail of the swap.
    """
    # The model rides in the config (and thence into world.json metadata), exactly as the
    # CLI threads it; the keyword stays for the fixtures' convenience.
    cfg = WorldConfig(width=width, height=height, model=model, **cfg_overrides)

    stages = stages_for(cfg, cfg.model)
    if until is not None:
        names = [s.__name__ for s in stages]
        if until not in names:
            aliases = {"ElevationStage", "ImageElevationStage"}
            swapped = aliases - {until} if until in aliases else set()
            match = next((n for n in names if n in swapped), None)
            if match is None:
                raise ValueError(f"No stage named {until!r} in the {model} pipeline: {names}")
            until = match
        stages = stages[: names.index(until) + 1]

    pipeline = GeneratorPipeline(seed, cfg)
    for stage in stages:
        pipeline.add_stage(stage)
    return pipeline


_WORLD_CACHE: dict = {}


def build_world(
    seed: int = 42,
    width: int = 64,
    height: int = 64,
    model: str = "classic",
    until: str | None = None,
    **cfg_overrides,
):
    """Memoised `build_pipeline(...).run()`.

    The cache key is the full argument set, so two callers asking for different configs
    get different worlds — but the common 64x64 seed-42 case is generated once.  Callers
    must not mutate the result; anything that needs to mutate should build its own.
    """

    def _freeze(value):
        if isinstance(value, list):
            return tuple(_freeze(v) for v in value)
        if isinstance(value, dict):
            return tuple((k, _freeze(v)) for k, v in sorted(value.items()))
        return value

    frozen_overrides = tuple(sorted((k, _freeze(v)) for k, v in cfg_overrides.items()))
    key = (seed, width, height, model, until, frozen_overrides)
    if key not in _WORLD_CACHE:
        _WORLD_CACHE[key] = build_pipeline(
            seed=seed,
            width=width,
            height=height,
            model=model,
            until=until,
            **cfg_overrides,
        ).run()
    return _WORLD_CACHE[key]


def fork_world(
    at: str,
    varied: dict[str, object],
    seed: int = 42,
    width: int = 64,
    height: int = 64,
    model: str = "classic",
    **cfg_overrides,
):
    """`build_world(..., **cfg_overrides, **varied)`, sharing every stage before *at*.

    For the tests that turn one knob and compare: three 112x112 worlds that differ only in
    a setting `ChokepointStage` reads are three full builds, each of which spends most of
    its time on stages the setting cannot touch. So the world up to *at* is built once,
    memoised, and the stages from *at* on are run over a copy of it with *varied* applied.

    The result is the world a full build would make, bit for bit — not an approximation.
    Each stage's RNG is drawn from the pipeline's in order (`GeneratorPipeline.run`), so the
    tail draws the same seeds by drawing past the head's first. That holds only if no stage
    before *at* reads a varied setting, and that is not left to the caller to get right: the
    shared head is built with those settings made unreadable, and a stage that reads one
    fails the build rather than quietly forking a different world.
    """
    import copy

    import numpy as np

    pipeline = build_pipeline(
        seed=seed, width=width, height=height, model=model, **{**cfg_overrides, **varied}
    )
    names = [cls.__name__ for cls, _ in pipeline.stages]
    k = names.index(at)
    head = _guarded_head(seed, width, height, model, names[k - 1], frozenset(varied), cfg_overrides)

    state = copy.deepcopy(head)
    state.metadata["config"] = pipeline.config.__dict__
    for _ in range(k):
        pipeline.rng.integers(0, 2**32)
    for stage_cls, _ in pipeline.stages[k:]:
        child_rng = np.random.default_rng(pipeline.rng.integers(0, 2**32))
        state = stage_cls(pipeline.config, child_rng).run(state)
    return state


def _guarded_head(seed, width, height, model, until, unreadable, cfg_overrides):
    """The world up to *until*, built with the *unreadable* settings raising if read."""
    key = (
        "head",
        seed,
        width,
        height,
        model,
        until,
        unreadable,
        repr(sorted(cfg_overrides.items())),
    )
    if key not in _WORLD_CACHE:
        pipeline = build_pipeline(
            seed=seed, width=width, height=height, model=model, until=until, **cfg_overrides
        )
        cfg = pipeline.config

        class Guarded(type(cfg)):
            def __getattribute__(self, name):
                if name in unreadable:
                    raise AssertionError(
                        f"`{name}` is read before the fork, so forking there is not the "
                        "world a full build makes: fork at an earlier stage"
                    )
                return super().__getattribute__(name)

        cfg.__class__ = Guarded
        _WORLD_CACHE[key] = pipeline.run()
        cfg.__class__ = Guarded.__mro__[1]
    return _WORLD_CACHE[key]


def lay_road(ws, path, tier):
    """Write a hex path into the world as a route of *tier*.

    Mirrors what `InterurbanRoadStage` does on the way out, which a fixture has to or it
    tests a shape the generator never produces: one tier per edge, the higher tier winning
    where two routes overlap, and an edge with a foot in the water filed under `sea_edges`
    rather than `road_edges`, because it is a sea leg and not a road.
    """
    from worldgen.core.hex import TerrainClass
    from worldgen.core.world_state import ROAD_TIER_RANK, RoadEdge, road_edge_key

    water = (TerrainClass.OPEN_WATER, TerrainClass.INLAND_WATER)
    for a, b in zip(path, path[1:], strict=False):
        a, b = tuple(a), tuple(b)  # noqa: PLW2901
        key = road_edge_key(a, b)
        wet = any(ws.hexes[c].terrain_class in water for c in (a, b))
        book = ws.sea_edges if wet else ws.road_edges
        have = book.get(key)
        if have is None or ROAD_TIER_RANK[tier] > ROAD_TIER_RANK[have.tier]:
            lo, hi = key
            book[key] = RoadEdge(tier, ws.hexes[hi].elevation - ws.hexes[lo].elevation)
        ws.hexes[a].road_connections.add(b)
        ws.hexes[b].road_connections.add(a)
    return ws


def lay_river(ws, path, flow_volume=1.0, flow=None):
    """Put a river on *ws* along the hexes of *path*, and return it.

    Rivers run along hexsides, but a test usually knows which hexes its river should pass,
    so this walks round the hexes of *path* in turn: in across the side shared with the
    hex before, out across the side shared with the hex after, the short way round each.
    Every side gets a `RiverSide`; *flow* maps a hex of *path* to the flow of the sides
    walked round it (default: *flow_volume*).  Each bank hex keeps whatever tags the test
    gave it.
    """
    from worldgen.core.hex_grid import hex_corner_keys, side_joining
    from worldgen.core.world_state import River, RiverSide

    flow = flow or {}
    path = list(path)
    corners = [hex_corner_keys(h) for h in path]

    def shared(i, j):
        return [k for k, c in enumerate(corners[i]) if c in corners[j]]

    def walk(i, start, targets):
        best = None
        for t in sorted(targets):
            cw, ccw = (t - start) % 6, (start - t) % 6
            step, n = (1, cw) if cw <= ccw else (-1, ccw)
            steps = [(start + step * (s + 1)) % 6 for s in range(n)]
            if best is None or len(steps) < len(best):
                best = steps
        return best or []

    first = shared(0, 1)
    start = corners[0][first[0]]
    if len(path) > 2:
        exit_side = shared(1, 2)
        start = min(
            (corners[0][k] for k in first),
            key=lambda c: len(walk(1, corners[1].index(c), exit_side)),
        )
    course = [start]
    owner = []
    for i in range(1, len(path) - 1):
        here = corners[i].index(course[-1])
        for k in walk(i, here, shared(i, i + 1)):
            course.append(corners[i][k])
            owner.append(path[i])
    if len(course) < 2:
        # Two hexes: run along the one side they share.
        a, b = (corners[0][k] for k in first)
        course, owner = [a, b], [path[0]]
    river = River(corners=course, flow_volume=flow_volume)
    for (a, b), h in zip(zip(course, course[1:], strict=False), owner, strict=True):
        ws.river_sides[side_joining(a, b)] = RiverSide(
            catchment_km2=100.0 * flow.get(h, flow_volume), flow=flow.get(h, flow_volume)
        )
    ws.rivers.append(river)
    return river


def river_to_sea(catchment_km2=1e6, cataract_at=None):
    """A river running east along row 1 into a sea that fills rows 1-4 from column 4.

    Every side it runs along has land on both hands, as hydrology's always do, and it ends
    on a corner of the sea.  *catchment_km2* is on every side (1e6 floats any barge);
    *cataract_at* tags that side, counted from the head, a cataract.  Returns the world and
    the river.
    """
    from worldgen.core.hex import TerrainClass
    from worldgen.core.world_state import WorldState

    ws = WorldState.empty(1, 7, 5)
    for (q, r), hx in ws.hexes.items():
        hx.terrain_class = TerrainClass.OPEN_WATER if q >= 4 and r >= 1 else TerrainClass.LAND
    river = lay_river(ws, [(0, 1), (1, 1), (2, 1), (3, 1), (4, 1)])
    for i, side in enumerate(river.sides()):
        ws.river_sides[side].catchment_km2 = catchment_km2
        if i == cataract_at:
            ws.river_sides[side].tags.add("cataract")
    return ws, river
