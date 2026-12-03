"""Benchmarks of the layer pipeline on the synthetic data root.

The benchmarks read the root that ``just synthetic`` builds (see
``_synthetic.py``), through the layers of ``examples/synthetic.toml``: clamp,
coastline, offshore, Ely and query, over the tomography and the two meshed
basins. The groups are:

``points/``
    The point-query workflow: ``surface.transform`` for the ground under
    each point, :func:`~nzcvm.grids.points.points_grid`, which finds the
    ground again, then the pipeline. A small call shows the fixed cost per
    call. Large calls of random points at mixed depths, of random points all
    below the Ely taper and the offshore model, and of a curved fault surface
    show the cost per point. The ``at_depth`` cases make the same calls
    through :func:`~nzcvm.grids.points.points_at_depth`, which finds the
    ground once, on the lazily opened DEM and on the DEM with the model's
    footprint held in memory (``at_depth_held``).
``micro/``
    The xarray wrappers around the Rust hot loops: ``qualities.blend``,
    ``QualitiesSchema`` and ``make_qualities`` construction and
    ``ModelTree.query_many``, each with the plain call it wraps for
    reference. The Rust query alone
    (``query_many_raw``) also runs on the same points in spatial and in
    shuffled order, and on points inside and outside the basins.
``surface/``
    ``Surface.transform`` on the lazily opened DEM, in many small batches
    and in one large one, on the DEM with the model's footprint held in
    memory, and on an in-memory surface for reference.
``grid/``
    The pipeline on one realistic chunk of a regular grid.
``generate/``
    ``nzcvm generate`` end to end, through the dask threaded scheduler and
    the Zarr writer, on one thread and on several.

Run every benchmark with::

    uv run --dev python benchmarks/benchmark_queries.py

and see ``--help`` for selecting benchmarks and saving or comparing results.
"""

from __future__ import annotations

import contextlib
import functools
import shutil
import sys
import tempfile
from argparse import ArgumentParser, Namespace
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import xarray as xr
from _harness import Case, main
from _synthetic import synthetic_root, write_config
from pyproj import CRS

from nzcvm import qualities, synthetic
from nzcvm.components import Component
from nzcvm.config.grids.model import Projection
from nzcvm.config.layers.query import QueryLayerConfig
from nzcvm.config.velocity_model import VelocityModelConfig
from nzcvm.coordinates import Coordinate
from nzcvm.grids.grid import ColumnSubset, Grid
from nzcvm.grids.points import points_at_depth, points_grid
from nzcvm.layers.core import Layer
from nzcvm.layers.pipeline import build_pipeline
from nzcvm.models.model import ModelTree
from nzcvm.models.surface import Surface
from nzcvm.qualities import Qualities, QualitiesSchema
from nzcvm.velocity_model import VelocityModel

NZTM = Projection(crs=CRS.from_epsg(2193))

#: Points in a small call, which shows the fixed cost of one call.
SMALL = 100
#: Points in a large call, which shows the cost per point.
LARGE = 100_000
#: Points in the largest call, whose arrays outgrow the cache.
HUGE = 1_000_000
#: Depth range of the mixed-depth points, in metres below the ground. About
#: 5% lie inside the Ely taper (450 m) and 36% above the bottom of the
#: offshore model (3600 m).
MIXED_DEPTHS = (0.0, 10_000.0)
#: Depth range of the deep points, all below both of those.
DEEP_DEPTHS = (4_000.0, 10_000.0)

#: Fault trace, as a quadratic Bézier curve through WGS84 control points. It
#: starts in the hills over the gully basin and bends north across the
#: terrace basin to end offshore, past the coastline.
FAULT_TRACE = np.array([[172.08, -43.74], [172.25, -43.45], [172.56, -43.56]])
#: Samples of the fault along strike and down dip, LARGE in all.
FAULT_SHAPE = (200, 500)
#: Down-dip width of the fault, in metres, and its dip at the top and the
#: bottom. The dip shallows linearly with distance down dip, a listric fault.
FAULT_WIDTH = 12_000.0
FAULT_DIP = (70.0, 45.0)

#: Levels of the synthetic config's grid: 200 m apart down to 2 km, of which
#: the top three are inside the Ely taper.
LEVELS = 11
#: Horizontal resolution of the grid the chunk benchmark cuts its chunk from,
#: in metres, where the synthetic domain is 81 × 73 columns.
RESOLUTION = "500.0"
#: Columns along each horizontal axis of that chunk.
CHUNK = 64
#: Horizontal resolution and chunk size of the grid ``nzcvm generate``
#: writes: 161 × 145 columns, in 3 × 3 chunks of up to 64 × 64 columns.
GENERATE_RESOLUTION = "250.0"
GENERATE_CHUNK = "64"
GENERATE_POINTS = 161 * 145 * LEVELS


# ---------------------------------------------------------------------------
# Shared setup. A cache on each means it runs once, and only for the benchmarks
# selected.
# ---------------------------------------------------------------------------


@functools.cache
def _workdir() -> Path:
    # Small files only: configs and the generated models, a few MB each.
    return Path(tempfile.mkdtemp(prefix="nzcvm-bench-"))


@functools.cache
def _root() -> Path:
    return synthetic_root()


@functools.cache
def _config() -> VelocityModelConfig:
    path = write_config(
        _root(),
        _workdir() / "points.toml",
        {"resolution_x": RESOLUTION, "resolution_y": RESOLUTION},
    )
    return VelocityModelConfig.read_config(path)


@functools.cache
def _velocity_model() -> VelocityModel:
    return VelocityModel.from_config(_config())


def _build() -> Layer:
    config = _config()
    return build_pipeline(_velocity_model().geometry, config.layers)


@functools.cache
def _pipeline() -> Layer:
    return _build()


@functools.cache
def _dem() -> Surface:
    return Surface.load(_root() / "dem.zarr")


@functools.cache
def _held_dem() -> Surface:
    return _dem().hold(_velocity_model().geometry.bounds)


@functools.cache
def _model_tree() -> ModelTree:
    query = next(
        layer for layer in _config().layers if isinstance(layer, QueryLayerConfig)
    )
    models = sorted(Path(query.model_path).glob("*.zarr"))
    return ModelTree.load_models(models)


@dataclass(frozen=True)
class Points:
    """Projected points and their depth below the ground."""

    x: np.ndarray
    y: np.ndarray
    depth: np.ndarray


def _random_points(n: int, depths: tuple[float, float], seed: int = 0) -> Points:
    """*n* points uniform over the grid's footprint and the depth range."""
    rng = np.random.default_rng(seed)
    x_min, y_min, x_max, y_max = _velocity_model().geometry.bounds
    return Points(
        rng.uniform(x_min, x_max, n),
        rng.uniform(y_min, y_max, n),
        rng.uniform(*depths, n),
    )


@functools.cache
def _points(kind: str) -> Points:
    match kind:
        case "small":
            return _random_points(SMALL, MIXED_DEPTHS)
        case "mixed":
            return _random_points(LARGE, MIXED_DEPTHS)
        case "deep":
            return _random_points(LARGE, DEEP_DEPTHS)
        case "fault":
            return _fault()
    raise ValueError(kind)


def _fault() -> Points:
    """A curved, listric fault, ordered along strike within each row down dip."""
    n_dip, n_strike = FAULT_SHAPE
    # Sample the trace densely, then evenly by arc length.
    t = np.linspace(0.0, 1.0, 4096)[:, None]
    xy = np.column_stack(
        NZTM.from_wgs84.transform(FAULT_TRACE[:, 0], FAULT_TRACE[:, 1])
    )
    curve = (1 - t) ** 2 * xy[0] + 2 * (1 - t) * t * xy[1] + t**2 * xy[2]
    length = np.concatenate(([0.0], np.cumsum(np.hypot(*np.diff(curve, axis=0).T))))
    along = np.linspace(0.0, length[-1], n_strike)
    trace = np.column_stack(
        (np.interp(along, length, curve[:, 0]), np.interp(along, length, curve[:, 1]))
    )
    # Dip to the right of the strike direction.
    strike = np.gradient(trace, axis=0)
    strike /= np.linalg.norm(strike, axis=1, keepdims=True)
    normal = np.column_stack((strike[:, 1], -strike[:, 0]))

    down_dip = np.linspace(0.0, FAULT_WIDTH, n_dip)
    dip = np.radians(np.interp(down_dip, [0.0, FAULT_WIDTH], FAULT_DIP))
    step = np.diff(down_dip, prepend=0.0)
    horizontal = np.cumsum(step * np.cos(dip))
    depth = np.cumsum(step * np.sin(dip))

    position = trace[None, :, :] + horizontal[:, None, None] * normal[None, :, :]
    return Points(
        position[..., 0].ravel(),
        position[..., 1].ravel(),
        np.broadcast_to(depth[:, None], FAULT_SHAPE).ravel(),
    )


# ---------------------------------------------------------------------------
# points/
# ---------------------------------------------------------------------------


def _point_query(kind: str) -> Callable[[], Qualities]:
    pipeline, surface, points = _pipeline(), _dem(), _points(kind)

    def run() -> Qualities:
        # Follow the workflow: find the ground under each point, then lay
        # the points out at their depth below it.
        ground = surface.transform(points.x, points.y, extrapolate=True)
        grid = points_grid(points.x, points.y, points.depth + ground, surface, NZTM)
        return pipeline(grid)

    return run


def _point_query_at_depth(kind: str, held: bool) -> Callable[[], Qualities]:
    pipeline, points = _pipeline(), _points(kind)
    surface = _held_dem() if held else _dem()

    def run() -> Qualities:
        grid = points_at_depth(points.x, points.y, points.depth, surface, NZTM)
        return pipeline(grid)

    return run


def _points_cases() -> list[Case]:
    cases = [Case("points/build_pipeline", lambda: _build, repeat=3)]
    calls = {
        "pipeline": _point_query,
        "at_depth": functools.partial(_point_query_at_depth, held=False),
        "at_depth_held": functools.partial(_point_query_at_depth, held=True),
    }
    for call, query in calls.items():
        cases += [
            Case(
                f"points/{call}[small_{SMALL}]",
                functools.partial(query, "small"),
                repeat=20,
                points=SMALL,
            ),
            *(
                Case(
                    f"points/{call}[{kind}_1e5]",
                    functools.partial(query, kind),
                    repeat=5,
                    points=LARGE,
                    memory=True,
                )
                for kind in ("mixed", "deep", "fault")
            ),
        ]
    return cases


# ---------------------------------------------------------------------------
# micro/
# ---------------------------------------------------------------------------


def _columns(n: int) -> tuple[int, int, int]:
    # A points grid's shape.
    return (n, 1, 1)


def _qualities(n: int, seed: int) -> Qualities:
    rng = np.random.default_rng(seed)
    shape = _columns(n)
    dims = (Coordinate.I, Coordinate.J, Coordinate.K)
    values = {
        component: (dims, rng.uniform(1.0, 2.0, shape).astype(np.float32))
        for component in Component
    }
    values[Component.ALPHA] = (dims, rng.uniform(0.0, 1.0, shape).astype(np.float32))
    return QualitiesSchema.from_dataset(xr.Dataset(values))


#: Fraction of the points that each blend mask selects. The sparse mask is like
#: the one the Ely taper leaves when few points are shallow.
MASKS = {"no_mask": None, "sparse_mask": 0.01, "dense_mask": 0.9}


def _blend(n: int, mask: str) -> Callable[[], Qualities]:
    """Blend every point, or as the layers blend under a mask: on the
    :class:`ColumnSubset` it selects, written back into *out*."""
    lhs, out = _qualities(n, 0), _qualities(n, 1)
    fraction = MASKS[mask]
    if fraction is None:
        return lambda: qualities.blend(lhs, out, out=out)
    where = xr.DataArray(
        np.random.default_rng(2).uniform(size=_columns(n)) < fraction,
        dims=(Coordinate.I, Coordinate.J, Coordinate.K),
    )
    subset = ColumnSubset.from_mask(where)
    subset_lhs, subset_where = subset.select(lhs), subset.select(where)

    def blend_subset() -> Qualities:
        background = subset.select(out)
        qualities.blend(subset_lhs, background, out=background)
        subset.write(background, out, where=subset_where)
        return out

    return blend_subset


def _schema(n: int, how: str) -> Callable[[], object]:
    dims = (Coordinate.I, Coordinate.J, Coordinate.K)
    arrays = {
        name: xr.DataArray(np.ones(_columns(n), np.float32), dims=dims)
        for name in qualities.COMPONENTS
    }
    dataset = xr.Dataset(arrays)
    match how:
        case "new":
            return lambda: QualitiesSchema.new(**arrays)
        case "from_dataset":
            return lambda: QualitiesSchema.from_dataset(dataset)
        case "make_qualities":
            return lambda: qualities.make_qualities(arrays)
        case "plain_dataset":
            return lambda: xr.Dataset(arrays)
    raise ValueError(how)


def _shuffled(points: Points, seed: int = 5) -> Points:
    order = np.random.default_rng(seed).permutation(points.x.size)
    return Points(points.x[order], points.y[order], points.depth[order])


def _basin_points(n: int, inside: bool, seed: int = 6) -> Points:
    """*n* points inside the synthetic basins' sediment, or outside every basin.

    Inside, each point lies within 90% of a basin's outline radius and above
    90% of the sediment thickness there, where the basin overlaps the
    tomography. Outside, the points lie at the same depths beyond 110% of
    every basin's radius.
    """
    rng = np.random.default_rng(seed)
    basins = list(synthetic.BASINS.values())
    which = rng.integers(len(basins), size=n)
    radius = 0.9 * np.sqrt(rng.uniform(size=n))
    theta = rng.uniform(0.0, 2 * np.pi, n)
    lon = np.array([basins[b].centre_lon for b in which])
    lat = np.array([basins[b].centre_lat for b in which])
    lon += radius * np.cos(theta) * np.array([basins[b].radius_lon for b in which])
    lat += radius * np.sin(theta) * np.array([basins[b].radius_lat for b in which])
    sediment = np.array(
        [basins[b].sediment(x, y) for b, x, y in zip(which, lon, lat, strict=True)]
    )
    depth = 0.9 * sediment * rng.uniform(size=n)
    if inside:
        x, y = NZTM.from_wgs84.transform(lon, lat)
        return Points(np.asarray(x), np.asarray(y), depth)

    # Rejection sampling over the grid's footprint.
    x_min, y_min, x_max, y_max = _velocity_model().geometry.bounds
    xs, ys, found = [], [], 0
    while found < n:
        x = rng.uniform(x_min, x_max, n)
        y = rng.uniform(y_min, y_max, n)
        lon, lat = NZTM.to_wgs84.transform(x, y)
        keep = np.all([basin.radius(lon, lat) > 1.1 for basin in basins], axis=0)
        xs.append(x[keep])
        ys.append(y[keep])
        found += int(keep.sum())
    return Points(np.concatenate(xs)[:n], np.concatenate(ys)[:n], depth)


@functools.cache
def _query_points(kind: str) -> Points:
    match kind:
        case "small":
            return _random_points(SMALL, MIXED_DEPTHS, seed=3)
        case "scattered":
            return _random_points(LARGE, MIXED_DEPTHS, seed=3)
        case "scattered_large":
            return _random_points(HUGE, MIXED_DEPTHS, seed=3)
        case "fault_ordered":
            return _points("fault")
        case "fault_shuffled":
            return _shuffled(_points("fault"))
        case "chunk_k_fastest":
            chunk = _grid_chunk()
            return Points(*(chunk[name].values.ravel() for name in ("x", "y", "depth")))
        case "chunk_shuffled":
            return _shuffled(_query_points("chunk_k_fastest"))
        case "in_basins":
            return _basin_points(LARGE, inside=True)
        case "outside_basins":
            return _basin_points(LARGE, inside=False)
    raise ValueError(kind)


def _query_many(kind: str, raw: bool) -> Callable[[], object]:
    tree, points = _model_tree(), _query_points(kind)
    # The query layer reads absolute z, positive down, from the ground.
    z = points.depth + _dem().transform(points.x, points.y, extrapolate=True)
    shape = _columns(points.x.size)
    dims = (Coordinate.I, Coordinate.J, Coordinate.K)
    x, y, z, depth = (
        xr.DataArray(values.astype(np.float32).reshape(shape), dims=dims)
        for values in (points.x, points.y, z, points.depth)
    )
    if raw:
        x, y, z, depth = (array.values for array in (x, y, z, depth))
        return lambda: tree._query_many_raw(x, y, z, depth)
    return lambda: tree.query_many(x, y, z, depth)


#: Names and sizes of the point sets the Rust query runs on by itself.
#: Point order shows in two pairs. One pair is the fault points in spatial
#: order and shuffled. The other is the chunk's points in grid order, with k
#: varying first, and shuffled. The scattered points over the whole domain
#: are the unordered extreme. Points in the basins' sediment, beside points
#: outside every basin at the same depths, show the cost of overlapping
#: models. A million scattered points show the cost of visiting a batch in
#: Morton order, which the synthetic models are too small to repay: they fit
#: in cache whatever the order.
RAW_QUERIES = (
    ("fault_ordered", "1e5", LARGE),
    ("fault_shuffled", "1e5", LARGE),
    ("chunk_k_fastest", "45k", CHUNK * CHUNK * LEVELS),
    ("chunk_shuffled", "45k", CHUNK * CHUNK * LEVELS),
    ("in_basins", "1e5", LARGE),
    ("outside_basins", "1e5", LARGE),
    ("scattered_large", "1e6", HUGE),
)


def _micro_cases() -> list[Case]:
    cases = []
    for n, label in ((SMALL, f"{SMALL}"), (LARGE, "1e5")):
        cases += [
            Case(
                f"micro/blend[{mask}_{label}]",
                functools.partial(_blend, n, mask),
                repeat=20,
                points=n,
                memory=n == LARGE,
            )
            for mask in MASKS
        ]
    for how in ("new", "from_dataset", "make_qualities", "plain_dataset"):
        cases.append(
            Case(
                f"micro/qualities_schema[{how}_{SMALL}]",
                functools.partial(_schema, SMALL, how),
                repeat=20,
            )
        )
    # The xarray wrapper, and the Rust query it wraps, on the same points.
    for kind, n, label in (("small", SMALL, f"{SMALL}"), ("scattered", LARGE, "1e5")):
        cases += [
            Case(
                f"micro/query_many[{kind}_{label}]",
                functools.partial(_query_many, kind, False),
                repeat=20,
                points=n,
            ),
            Case(
                f"micro/query_many_raw[{kind}_{label}]",
                functools.partial(_query_many, kind, True),
                repeat=20,
                points=n,
            ),
        ]
    cases += [
        Case(
            f"micro/query_many_raw[{kind}_{label}]",
            functools.partial(_query_many, kind, True),
            repeat=20,
            points=n,
        )
        for kind, label, n in RAW_QUERIES
    ]
    return cases


# ---------------------------------------------------------------------------
# surface/
# ---------------------------------------------------------------------------

#: Small batches of points, as a caller querying a few points at a time.
BATCHES = 100


def _in_memory_dem() -> Surface:
    return Surface.from_dataset(xr.open_zarr(_root() / "dem.zarr").load())


def _transform(batches: int, read: Callable[[], Surface]) -> Callable[[], None]:
    surface = read()
    points = _random_points(LARGE, MIXED_DEPTHS, seed=4)
    xs = np.array_split(points.x[: batches * SMALL if batches > 1 else LARGE], batches)
    ys = np.array_split(points.y[: batches * SMALL if batches > 1 else LARGE], batches)

    def run() -> None:
        for x, y in zip(xs, ys, strict=True):
            surface.transform(x, y, extrapolate=True)

    return run


def _surface_cases() -> list[Case]:
    surfaces = {"lazy": _dem, "held": _held_dem, "in_memory": _in_memory_dem}
    return [
        *(
            Case(
                f"surface/transform[{how}_{BATCHES}x{SMALL}]",
                functools.partial(_transform, BATCHES, surfaces[how]),
                repeat=5,
                points=BATCHES * SMALL,
            )
            for how in ("lazy", "held")
        ),
        *(
            Case(
                f"surface/transform[{how}_1x1e5]",
                functools.partial(_transform, 1, read),
                repeat=5,
                points=LARGE,
                memory=True,
            )
            for how, read in surfaces.items()
        ),
    ]


# ---------------------------------------------------------------------------
# grid/
# ---------------------------------------------------------------------------


@functools.cache
def _grid_chunk() -> Grid:
    grid = _velocity_model().grids["grid"]
    # The eastern chunk crosses the coastline and the edge of the terrace
    # basin, so every layer does its work.
    return grid.isel(
        {
            Coordinate.I: slice(grid.sizes[Coordinate.I] - CHUNK, None),
            Coordinate.J: slice(0, CHUNK),
        }
    ).compute()


def _chunk() -> Callable[[], Qualities]:
    pipeline, chunk = _pipeline(), _grid_chunk()
    return lambda: pipeline(chunk)


def _grid_cases() -> list[Case]:
    return [
        Case(
            f"grid/chunk[{CHUNK}x{CHUNK}x{LEVELS}]",
            _chunk,
            repeat=5,
            points=CHUNK * CHUNK * LEVELS,
            memory=True,
        )
    ]


# ---------------------------------------------------------------------------
# generate/
# ---------------------------------------------------------------------------


def _generate(threads: int) -> Callable[[], None]:
    from nzcvm.scripts.nzcvm_cli import generate

    config = write_config(
        _root(),
        _workdir() / "generate.toml",
        {
            "resolution_x": GENERATE_RESOLUTION,
            "resolution_y": GENERATE_RESOLUTION,
            "i": GENERATE_CHUNK,
            "j": GENERATE_CHUNK,
        },
    )
    output = _workdir() / f"generate-{threads}.zarr"

    def run() -> None:
        shutil.rmtree(output, ignore_errors=True)
        # generate logs to stdout, which is the benchmark table's.
        with contextlib.redirect_stdout(sys.stderr):
            generate(config, output, n_threads=threads)

    return run


def _generate_cases(threads: int) -> list[Case]:
    return [
        Case(
            f"generate/synthetic[threads={n}]",
            functools.partial(_generate, n),
            repeat=3,
            points=GENERATE_POINTS,
        )
        for n in sorted({1, threads})
    ]


def _cases(args: Namespace) -> list[Case]:
    return [
        *_points_cases(),
        *_micro_cases(),
        *_surface_cases(),
        *_grid_cases(),
        *_generate_cases(args.threads),
    ]


def _configure(parser: ArgumentParser) -> None:
    parser.add_argument(
        "--threads",
        type=int,
        default=4,
        help="Threads for the multi-threaded generate benchmark.",
    )


if __name__ == "__main__":
    try:
        main("Benchmark results: layer pipeline", _cases, configure=_configure)
    finally:
        shutil.rmtree(_workdir(), ignore_errors=True)
