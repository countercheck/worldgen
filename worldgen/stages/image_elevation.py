"""Elevation taken from an image rather than from noise.

Two readings of the same picture, selected by `WorldConfig.heightmap_mode`:

``elevation``
    The image is a greyscale heightmap.  Luminance maps linearly onto the map's vertical
    scale, black at the sea floor and white at `max_elevation_m`, and that is the terrain.

``coastline``
    The image is only a land/sea stencil.  Heights still come from the generator's own
    noise, shaped so that everything the stencil calls land sits above sea level and
    everything it calls sea sits below.  The coastline you drew is the coastline you get.

Elevation is metres above sea level throughout, as everywhere else in the generator, so
sea level is zero by definition rather than a configured threshold.

The conversion functions are pure and take arrays, so the maths is testable without
touching the filesystem.  The stage delegates the actual file read to
`worldgen.export.heightmap_import`, which is the layer allowed to do I/O.
"""

import warnings

import numpy as np

from ..core.pipeline import GeneratorStage
from ..core.world_state import WorldState
from .elevation import blend_to_seabed, falloff_ramp, noise_field, to_metres, write_elevations


def _box_axis(a: np.ndarray, m: int, axis: int) -> np.ndarray:
    """Area-average *a* down (or up) to *m* cells along *axis*.

    Exact box filtering by way of the prefix sum.  A pixel row is a piecewise-constant
    function, so its integral is piecewise-linear, so interpolating the cumulative sum at
    fractional cell boundaries is exact rather than approximate — and differencing those
    gives the mean over each cell.  O(n + m) instead of the O(n * m) of building an
    overlap matrix, and it handles the finer-grid-than-image direction too.
    """
    a = np.moveaxis(a, axis, 0)
    n = a.shape[0]
    cs = np.concatenate([np.zeros((1,) + a.shape[1:]), np.cumsum(a, axis=0)], axis=0)  # noqa: RUF005

    edges = np.linspace(0.0, n, m + 1)
    # Clamp the index first and take the fraction against the clamped value.  The last
    # edge sits exactly on n, which would otherwise index one past the end; this way it
    # lands on idx = n-1 with frac = 1.0 and reads cs[n], with no special case.
    idx = np.minimum(np.floor(edges).astype(np.intp), n - 1)
    frac = (edges - idx).reshape((-1,) + (1,) * (a.ndim - 1))

    vals = cs[idx] + frac * (cs[idx + 1] - cs[idx])
    out = np.diff(vals, axis=0) / np.diff(edges).reshape((-1,) + (1,) * (a.ndim - 1))
    return np.moveaxis(out, 0, axis)


def resample_to_grid(pixels: np.ndarray, width: int, height: int) -> np.ndarray:
    """Area-average `(px_h, px_w)` pixels onto a `(width, height)` grid.

    The image is stretched to fill the grid on each axis independently, so an aspect
    mismatch distorts rather than cropping or letterboxing.

    Every hex takes the mean of the pixels its footprint covers, not the one pixel under
    its centre, so downsampling a large image does not alias a coastline into a staircase.

    Output is indexed `[col, row]` to match what the elevation stages write back, with
    image row 0 landing on grid row 0.  Both are north, so there is no vertical flip.
    """
    if width < 1 or height < 1:
        raise ValueError(f"grid must be at least 1x1, got {width}x{height}")
    if pixels.ndim != 2 or pixels.size == 0:
        raise ValueError(f"expected a 2-D image array, got shape {pixels.shape}")

    out = _box_axis(_box_axis(np.asarray(pixels, dtype=np.float64), height, axis=0), width, axis=1)
    return out.T  # (px_h, px_w) -> (row, col) -> (col, row)


def land_mask(
    lum: np.ndarray, alpha: np.ndarray | None, threshold: float, invert: bool
) -> np.ndarray:
    """Which pixels the stencil calls land.

    Alpha wins where the image has a meaningful one — drawing a continent on a
    transparent background is the natural way to make a stencil, and its brightness then
    means nothing.  `load_luminance` already reports a uniformly opaque band as absent,
    so this only defers to alpha when the alpha actually varies.  *invert* applies to
    either source: a stencil whose land is the transparent side flips the same way a
    dark-on-light one does.
    """
    mask = alpha >= 0.5 if alpha is not None else lum >= threshold
    return ~mask if invert else mask


def _smoothstep(t: np.ndarray) -> np.ndarray:
    return t * t * (3.0 - 2.0 * t)


def shape_to_mask(noise: np.ndarray, mask: np.ndarray, cfg) -> np.ndarray:
    """Fit the noise field to a land/sea stencil, in metres above sea level.

    Sea level is the datum, so land is simply positive and sea negative and the
    classification that follows reproduces the stencil exactly rather than approximately.
    Land rises towards `max_elevation_m`, sea falls towards `-seabed_depth_m`.

    Both sides ramp over `continent_shelf_hexes` measured from the coast, which is what
    keeps the shore shallow: a coastal hex sits just off sea level and the terrain only
    reaches its full range once it is a shelf's width inland.  Dropping straight to the
    noise's own values at the water's edge would put a cliff along every coast.

    This used to work on a [0, 1] axis anchored on a configured `sea_level`, and finished
    by stretching the result to fill that range — a defence against `ErosionStage`
    rescaling whatever it was handed back onto [0, 1], which moved sea level relative to
    the terrain and, measured on a 96x83 import, took a continent from 32% of the map to
    2%.  Erosion no longer rescales, and sea level no longer moves, so the defence is
    gone with the thing it defended against.
    """
    from scipy.ndimage import distance_transform_edt

    shelf = max(1.0, float(cfg.continent_shelf_hexes))

    # A hair either side of sea level, so a coastal hex classifies as the stencil drew it
    # rather than landing exactly on the datum and going whichever way the comparison
    # happens to fall.
    margin = 1e-3

    out = np.empty(mask.shape, dtype=np.float64)

    if mask.any():
        # Distance from each land cell to the nearest sea cell, and vice versa.  With no
        # sea at all the transform has nothing to measure from and returns the array
        # diagonal, which saturates the ramp — the whole map reads as deep interior,
        # which is the right answer for a stencil with no coast.
        d_land = distance_transform_edt(mask)
        t = _smoothstep(np.clip(d_land / shelf, 0.0, 1.0))
        # The margin comes out of the range rather than being added past it, so the
        # highest land lands exactly on max_elevation_m and never a hair above.
        out[mask] = (margin + (cfg.max_elevation_m - margin) * noise * t)[mask]

    sea = ~mask
    if sea.any():
        d_sea = distance_transform_edt(sea)
        s = _smoothstep(np.clip(d_sea / shelf, 0.0, 1.0))
        out[sea] = -(margin + (cfg.seabed_depth_m - margin) * s)[sea]

    return out


class ImageElevationStage(GeneratorStage):
    """`ElevationStage`'s counterpart for a world traced from a picture.

    Substituted for it by `worldgen.stages.stages_for` when `heightmap_path` is set.  The
    swap keeps the stage count identical, so every later stage still draws the same child
    RNG and an imported world differs from a generated one only in its terrain.
    """

    def run(self, state: WorldState) -> WorldState:
        cfg = self.config
        w, h = state.width, state.height

        if not cfg.heightmap_path:
            raise ValueError(
                "ImageElevationStage needs heightmap_path set; it is the picture the "
                "terrain is read from"
            )

        # Deferred so that only a run that reads a picture loads Pillow.  One of the two
        # read-only loaders a stage may import from export/ (see tests/test_layering.py).
        from ..export.heightmap_import import load_luminance

        lum, alpha = load_luminance(cfg.heightmap_path)

        px_h, px_w = lum.shape
        if px_w < w or px_h < h:
            # A box filter upsamples by replication, so a grid finer than the image gets
            # blocks of identical elevation.  TerrainClassificationStage reads slope, and
            # slope inside a flat block is zero, so most of the map comes out FLAT.
            warnings.warn(
                f"heightmap is {px_w}x{px_h} but the grid is {w}x{h}; the image will be "
                "upsampled into blocks of equal elevation, which flattens the terrain "
                "classification. Use a larger image or a smaller grid.",
                stacklevel=2,
            )

        if cfg.heightmap_mode == "coastline":
            mask = land_mask(lum, alpha, cfg.heightmap_land_threshold, cfg.heightmap_invert)
            # Resample the mask as floats and re-threshold: averaging the coverage of each
            # hex and asking whether it is mostly land is an antialiased downsample, where
            # sampling the stencil at hex centres would drop islands and pinch straits.
            grid_mask = resample_to_grid(mask.astype(np.float64), w, h) >= 0.5
            noise, coast_gen = noise_field(cfg, self.rng, w, h)
            arr = shape_to_mask(noise, grid_mask, cfg)
            if cfg.heightmap_coast_falloff:
                # Opt-in, because the stencil is normally the authority: this rings the
                # map with sea whatever was drawn, which guarantees rivers a coast to
                # reach at the cost of eating a landmass that ran off the edge.  All four
                # edges are passed explicitly — a config whose `continent_falloff_edges`
                # was trimmed or emptied for the generated path would otherwise turn the
                # promised ring into a partial one, or a silent no-op.
                #
                # In metres the blend is towards the sea floor rather than towards a
                # configured seabed fraction, and needs no re-anchoring afterwards: sea
                # level is the datum, so a hex the falloff pulls under is under, and
                # nothing downstream rescales the field out from under it.
                t = falloff_ramp(cfg, coast_gen, w, h, edges={"north", "south", "east", "west"})
                arr = blend_to_seabed(arr, t, -cfg.seabed_depth_m)

            if not (arr < 0.0).any():
                warnings.warn(
                    "the coastline stencil has no sea in it, so every river drains to a "
                    "border rather than to a coast. Leave some sea in the stencil, or "
                    "set heightmap_coast_falloff to ring the map with it.",
                    stacklevel=2,
                )
            elif not (arr >= 0.0).any():
                # The mirror case, and the likelier mistake of the two: a drawing whose
                # polarity is the wrong way round thresholds to all sea, and the run
                # goes on to generate an empty ocean rather than saying anything.
                warnings.warn(
                    "the coastline stencil has no land in it, so the whole map comes out "
                    "ocean. Add some land, or check heightmap_invert — a dark-on-light "
                    "drawing thresholds to all sea unless inverted.",
                    stacklevel=2,
                )
        else:
            # Luminance is a [0, 1] reading of the picture; the same conversion the noise
            # path uses puts it on the map's real vertical scale.
            arr = to_metres(resample_to_grid(lum, w, h), cfg)

        write_elevations(state, arr)

        return state
