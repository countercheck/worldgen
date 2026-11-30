"""Pipeline stage registry.

The stage list lived inline in `cli.py` and was then copied, stage for stage, into four
test modules.  Five copies of one ordering is four too many: a stage added to the CLI but
not to a test fixture makes the tests assert against a pipeline nobody runs.  This is the
single definition both use.

Imports are deliberately inside `default_stages` rather than at module scope.  `cli.py`
imported every stage lazily so that `worldgen --help` does not pay for numpy and the whole
stage tree; keeping the imports in the function body preserves that.
"""

from typing import TYPE_CHECKING

from ..core.config import MODELS

if TYPE_CHECKING:
    from ..core.pipeline import GeneratorStage

__all__ = ["MODELS", "default_stages", "rename", "stages_for"]


def default_stages(model: str = "classic") -> tuple[type["GeneratorStage"], ...]:
    """The production pipeline, in run order.

    *model* selects which settlement and road model to use.

    ``classic`` ranks hexes on habitability and places a configured number of cities and
    towns at a fixed minimum separation, then sprinkles villages.

    ``organic`` derives the hierarchy from pre-industrial haulage economics: markets go
    where the most surplus can reach them inside a day's return, and their number follows
    the land rather than a target.  It models the countryside as a productive surface
    rather than a list of hamlets, so it runs no village stages; it is still being built
    stage by stage, so the classic road stages run over the new settlements for now.  The
    two live side by side so they can be compared in the debug viewer before either is
    retired.
    """
    if model not in MODELS:
        raise ValueError(f"Unknown pipeline model {model!r}. Supported: {', '.join(MODELS)}")

    from .biomes import BiomeStage
    from .cataracts import CataractStage
    from .city_town import CityTownStage
    from .climate import ClimateStage
    from .cultivation import CultivationStage, VillageCultivationStage
    from .elevation import ElevationStage
    from .erosion import ErosionStage
    from .habitability import HabitabilityStage
    from .hydrology import HydrologyStage
    from .interurban_roads import InterurbanRoadStage
    from .land_cover import LandCoverStage
    from .naming import NamingStage
    from .settled_ground import SettledGroundStage
    from .soil import SoilStage
    from .terrain_class import TerrainClassificationStage
    from .village_placement import VillagePlacementStage
    from .village_tracks import VillageTrackStage
    from .water_bodies import WaterBodiesStage

    # Terrain first, and in strict dependency order: each of these reads what the one
    # before it wrote.
    physical = (
        ElevationStage,
        ErosionStage,
        TerrainClassificationStage,
        WaterBodiesStage,
        HydrologyStage,
        # Straight after the rivers exist: `navigable` is read from habitability on, and a
        # cataract has to be marked before anything asks whether a boat can load there.
        CataractStage,
        ClimateStage,
        BiomeStage,
        # Soil before cover, because cover depends on it: good ground carries wildwood
        # until somebody clears it, so what grows on a hex follows from what the hex is.
        # Soil itself needs the gradient, the drainage, the rainfall and the cold biomes,
        # which is every stage above.
        SoilStage,
        LandCoverStage,
        HabitabilityStage,
    )

    if model == "organic":
        from .chokepoints import ChokepointStage
        from .cities import CityPromotionStage
        from .crossings import CrossingStage
        from .land_use import LandUseStage
        from .markets import MarketStage
        from .offmap_gates import OffmapGateStage
        from .resources import ResourceStage

        return physical + (  # noqa: RUF005
            # Where trade from beyond the map comes in, from the terrain alone: the roads
            # off the map leave by the easiest ground, and a city grows on the trade that
            # comes through them, so the gates are known before anything is sited.
            OffmapGateStage,
            # Crossings before markets, deliberately: a bridging point is the cheapest
            # ground in a district to reach from both banks, so it should be a reason a
            # market grows there rather than something noticed afterwards.
            CrossingStage,
            MarketStage,
            # Land use immediately after siting, and it founds the markets. A market is
            # worth what its countryside actually sends, and until the countryside has
            # been put to use that is not known — so `MarketStage` plants and allocates,
            # and this clears, sizes and counts who lives on the land.
            LandUseStage,
            # Cities before roads: promotion changes populations, and population is what
            # decides how many travellers a place sends.
            CityPromotionStage,
            # Resources after cities, because a port is founded on the trade a city's
            # provisioning routes leave unattended, and a lumber camp needs a city to sell
            # to; before roads, so the network reaches the mines and the camps.
            ResourceStage,
            # Interim: the classic road stages still run over the new settlements, so
            # there is something to look at in the viewer. Markets are all TOWN tier for
            # now, which is what InterurbanRoadStage expects. Trade roads replace this
            # in turn.
            #
            # The three classic village stages are deliberately absent. They exist to serve
            # a village tier built the other way round: every hex clearing a habitability
            # bar becomes a hamlet, which buried 74 markets under 835 settlements on a
            # 128x128 temperate map, so what the viewer showed was mostly not the haulage
            # model. `ChokepointStage` below is the organic village tier — gated on holding
            # something rather than sprinkled.
            #
            # The win is legibility, not speed: the three stages cost 0.8 s of a 15.2 s
            # pipeline. InterurbanRoadStage is 12.3 s of what remains.
            InterurbanRoadStage,
            # Chokepoints after roads, and that ordering is the whole idea. A chokepoint
            # is not a good site that happens to have traffic; it is a bad site that has
            # traffic anyway, and only the built network can say which crossings carry
            # any. They sit on the road by construction, so nothing has to be recut.
            ChokepointStage,
            # The ground under every settlement, now that they are all founded; before the
            # names, which describe what stands there.
            SettledGroundStage,
            # Names last: every settlement is founded and sized by now, and a stage appended
            # at the end draws the last child seed, so nothing above it changes.
            NamingStage,
        )

    return physical + (  # noqa: RUF005
        # Villages need roads and cultivation to exist before VillagePlacementStage will
        # site them, so this ordering is load-bearing, not incidental.
        CityTownStage,
        InterurbanRoadStage,
        CultivationStage,
        VillagePlacementStage,
        VillageTrackStage,
        VillageCultivationStage,
        SettledGroundStage,
        NamingStage,
    )


def stages_for(config, model: str = "classic") -> tuple[type["GeneratorStage"], ...]:
    """`default_stages(model)`, resolved against a config.

    Today that means one substitution: a world with `heightmap_path` set reads its terrain
    from that image instead of generating it, so `ImageElevationStage` takes
    `ElevationStage`'s place.

    The swap is positional and the tuple keeps its length, which is what makes an imported
    world comparable with a generated one.  `GeneratorPipeline.run` draws a child seed per
    stage from the parent stream before constructing it, so as long as the count does not
    change, hydrology, climate and settlement all see exactly the seed they would have.

    Kept separate from `default_stages` rather than folded into it: that function is the
    declarative statement of what the pipeline *is*, and both the ordering test and
    `build_pipeline`'s `until=` look stages up in it by name.
    """
    stages = default_stages(model)
    if not config.heightmap_path:
        return stages

    from .elevation import ElevationStage
    from .image_elevation import ImageElevationStage

    return tuple(ImageElevationStage if s is ElevationStage else s for s in stages)


def rename(state, config, seed: int):
    """Name a finished world again, with *config*'s naming settings.

    The naming stage is given the seed it would have drawn in a full run from *seed*: the
    pipeline draws one child seed per stage, in order, and naming is last. So renaming a
    world with its own seed and its own config gives back the names it already has, and
    anything else — another seed, other packs — is a different naming of the same ground.
    """
    import numpy as np

    from .naming import NamingStage

    stages = stages_for(config, config.model)
    if stages[-1] is not NamingStage:
        raise RuntimeError("the naming stage is no longer last; rename cannot find its seed")
    rng = np.random.default_rng(seed)
    for _ in stages:
        child = rng.integers(0, 2**32)
    state = NamingStage(config, np.random.default_rng(child)).run(state)
    state.metadata["config"] = config.__dict__
    # Not the world's seed when a caller asked for another naming; the two together, with
    # the config, reproduce the world as it now stands.
    state.metadata["naming_seed"] = seed
    return state
