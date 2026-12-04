"""Surface lookups give the same bits however the surface reads its nodes.

:meth:`~nzcvm.models.surface.Surface.transform` gathers cell corners from
memory, from one block read from the store, or from a pointwise selection,
and :meth:`~nzcvm.models.surface.Surface.hold` keeps a window in memory.  The
tests here check every one of those against :mod:`tests.surface_reference`,
the code as it was, for bit-identical results, and check that
:func:`~nzcvm.grids.points.points_grid` given the ground builds the grid it
builds from the surface.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
import shapely
import xarray as xr
from pyproj import CRS

from nzcvm.config.grids.model import Projection
from nzcvm.config.velocity_model import VelocityModelConfig
from nzcvm.coordinates import Coordinate
from nzcvm.grids.grid import Grid
from nzcvm.grids.points import points_at_depth, points_grid
from nzcvm.layers.pipeline import build_pipeline
from nzcvm.models import surface as surface_module
from nzcvm.models.mesh import surface_mesh
from nzcvm.models.surface import Surface
from nzcvm.velocity_model import VelocityModel
from tests import surface_reference as reference
from tests.test_qualities_fast_path import _assert_bit_identical

NZTM = Projection(crs=CRS.from_epsg(2193))

#: Nodes of the test surface along y and x, 30 m apart.
#: Stored in chunks of 8 by 8 nodes.
SHAPE = (41, 37)
SPACING = 30.0
CHUNK = 8
X0, Y0 = 1_570_000.0, 5_180_000.0


def _assert_same_bits(result: np.ndarray, expected: np.ndarray) -> None:
    assert result.dtype == expected.dtype
    assert result.shape == expected.shape
    assert np.array_equal(
        np.ascontiguousarray(result).view(np.uint8),
        np.ascontiguousarray(expected).view(np.uint8),
    )


def _values(rng: np.random.Generator) -> np.ndarray:
    """Rough float32 values with a few holes, one on a node at a corner."""
    values = rng.uniform(-500.0, 2500.0, SHAPE).astype(np.float32)
    values[rng.integers(0, SHAPE[0], 12), rng.integers(0, SHAPE[1], 12)] = np.nan
    values[0, 0] = np.nan
    return values


def _mesh(order: str, rotated: bool) -> xr.Dataset:
    """A surface stored with each axis increasing or decreasing."""
    x = X0 + SPACING * np.arange(SHAPE[1])
    y = Y0 + SPACING * np.arange(SHAPE[0])
    values = _values(np.random.default_rng(0))
    if "x" in order:
        x, values = x[::-1], values[:, ::-1]
    if "y" in order:
        y, values = y[::-1], values[::-1]
    mesh = surface_mesh("rough", values, x, y)
    if rotated:
        # A frame turned by 30 degrees about (X0, Y0), as a rotated grid has.
        c, s = np.cos(np.pi / 6), np.sin(np.pi / 6)
        frame = np.array([[c, s, 0.0], [-s, c, 0.0]])
        frame[:, 2] = np.array([X0, Y0]) - frame[:, :2] @ [X0, Y0]
        mesh.attrs["frame"] = frame.ravel().tolist()
    return mesh


@pytest.fixture(
    scope="module",
    params=[
        ("increasing", False),
        ("decreasing_x", False),
        ("decreasing_y", False),
        ("decreasing_xy", False),
        ("increasing", True),
    ],
    ids=lambda p: f"{p[0]}{'-rotated' if p[1] else ''}",
)
def store(request: pytest.FixtureRequest, tmp_path_factory) -> tuple[Path, xr.Dataset]:
    order, rotated = request.param
    mesh = _mesh(order, rotated)
    path = tmp_path_factory.mktemp("surface") / "rough.zarr"
    mesh.chunk({"y": CHUNK, "x": CHUNK}).to_zarr(path)
    return path, mesh


def _query_points(surface: Surface, n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Points in and around *surface*: random, on nodes, on cell edges,
    beyond each edge and not finite."""
    rng = np.random.default_rng(seed)
    nodes_x, nodes_y = surface.values.x.values, surface.values.y.values
    # Frame coordinates, mapped back to NZTM.
    fx = rng.uniform(nodes_x[0] - 100.0, nodes_x[-1] + 100.0, n)
    fy = rng.uniform(nodes_y[0] - 100.0, nodes_y[-1] + 100.0, n)
    on_node_x = rng.choice(nodes_x, n // 4)
    on_node_y = rng.choice(nodes_y, n // 4)
    on_edge_x = rng.choice(nodes_x, n // 4)
    on_edge_y = rng.uniform(nodes_y[0], nodes_y[-1], n // 4)
    edges_x = np.array([nodes_x[0], nodes_x[-1], nodes_x[0] - 1e-3, nodes_x[-1] + 50])
    edges_y = np.array([nodes_y[0], nodes_y[-1], nodes_y[-1], nodes_y[0] - 50])
    fx = np.concatenate([fx, on_node_x, on_edge_x, edges_x])
    fy = np.concatenate([fy, on_node_y, on_edge_y, edges_y])
    x, y = surface.from_frame(fx, fy)
    return x, y


def _points(surface: Surface, n: int = 2000, seed: int = 1):
    x, y = _query_points(surface, n, seed)
    # Not finite, beside finite.
    x = np.concatenate([x, [np.nan, X0, np.inf]])
    y = np.concatenate([y, [Y0, np.nan, Y0]])
    return x, y


#: Ways to read a lazily indexed surface's nodes: one block, or one
#: pointwise selection.
READS = {"block": (1 << 40, 1 << 40), "pointwise": (0, 0)}


@pytest.fixture(params=list(READS))
def read(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> str:
    nodes, per_point = READS[request.param]
    monkeypatch.setattr(surface_module, "SLICE_READ_NODES", nodes)
    monkeypatch.setattr(surface_module, "SLICE_READ_NODES_PER_POINT", per_point)
    return request.param


def _surfaces(path: Path, mesh: xr.Dataset) -> dict[str, Surface]:
    lazy = Surface.load(path)
    x_min, y_min = lazy.corners.min(axis=0)
    x_max, y_max = lazy.corners.max(axis=0)
    # A window over the middle, so points fall inside and outside it.
    middle = (
        x_min + 0.3 * (x_max - x_min),
        y_min + 0.4 * (y_max - y_min),
        x_min + 0.6 * (x_max - x_min),
        y_min + 0.7 * (y_max - y_min),
    )
    return {
        "lazy": lazy,
        "held_window": lazy.hold(middle),
        "held_all": lazy.hold(),
        "in_memory": Surface.from_dataset(mesh.load()),
    }


# ---------------------------------------------------------------------------
# Surface.transform
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [np.float64, np.float32, np.int64])
@pytest.mark.parametrize("extrapolate", [False, True])
def test_transform_matches_reference(
    store: tuple[Path, xr.Dataset], read: str, extrapolate: bool, dtype: type
) -> None:
    """Every way of holding the surface, against the lazy reference."""
    path, mesh = store
    surfaces = _surfaces(path, mesh)
    x, y = _points(surfaces["lazy"])
    if dtype is np.int64:
        finite = np.isfinite(x) & np.isfinite(y)
        x, y = np.round(x[finite]), np.round(y[finite])
    x, y = x.astype(dtype), y.astype(dtype)
    expected = reference.transform(surfaces["lazy"], x, y, extrapolate)
    assert np.isnan(expected).any() and not np.isnan(expected).all()
    for surface in surfaces.values():
        _assert_same_bits(surface.transform(x, y, extrapolate), expected)


def test_transform_matches_reference_per_point(
    store: tuple[Path, xr.Dataset], read: str
) -> None:
    """One point at a time, where numpy sums the corners along a short axis."""
    path, mesh = store
    surfaces = _surfaces(path, mesh)
    x, y = _points(surfaces["lazy"], n=40)
    for xi, yi in zip(x, y, strict=True):
        expected = reference.transform(surfaces["lazy"], np.array([xi]), np.array([yi]))
        for surface in surfaces.values():
            _assert_same_bits(
                surface.transform(np.array([xi]), np.array([yi])), expected
            )


def test_transform_in_small_batches_matches_reference(
    store: tuple[Path, xr.Dataset],
) -> None:
    """Repeated small queries, as a caller asking for a few points at a time."""
    path, mesh = store
    surfaces = _surfaces(path, mesh)
    x, y = _points(surfaces["lazy"], n=600, seed=2)
    for xs, ys in zip(np.array_split(x, 50), np.array_split(y, 50), strict=True):
        expected = reference.transform(surfaces["lazy"], xs, ys, True)
        for surface in surfaces.values():
            _assert_same_bits(surface.transform(xs, ys, True), expected)


def test_transform_keeps_the_shape_of_its_input(
    store: tuple[Path, xr.Dataset],
) -> None:
    path, mesh = store
    surfaces = _surfaces(path, mesh)
    x, y = _query_points(surfaces["lazy"], 600, 3)
    x, y = x[:600].reshape(20, 30), y[:600].reshape(20, 30)
    expected = reference.transform(surfaces["lazy"], x, y, True)
    for surface in surfaces.values():
        _assert_same_bits(surface.transform(x, y, True), expected)


@pytest.mark.parametrize("dtype", [np.float64, np.float32, np.int64])
def test_transform_of_no_points(store: tuple[Path, xr.Dataset], dtype: type) -> None:
    path, mesh = store
    for surface in _surfaces(path, mesh).values():
        empty = np.empty((0, 3), dtype=dtype)
        result = surface.transform(empty, empty)
        _assert_same_bits(result, reference.transform(surface, empty, empty))


def test_a_held_surface_reads_nothing_inside_its_window(
    store: tuple[Path, xr.Dataset], monkeypatch: pytest.MonkeyPatch
) -> None:
    path, mesh = store
    surfaces = _surfaces(path, mesh)
    lazy, held = surfaces["lazy"], surfaces["held_window"]
    assert held.held is not None
    rows, columns = held.held.values.shape
    assert rows * columns < lazy.n_points
    x, y = _query_points(lazy, 500, 4)
    frame_x, frame_y = held.to_frame(x, y)
    window_x = held.values.x.values[held.held.x0 : held.held.x0 + columns]
    window_y = held.values.y.values[held.held.y0 : held.held.y0 + rows]
    inside = (frame_x > window_x[0]) & (frame_x < window_x[-1])
    inside &= (frame_y > window_y[0]) & (frame_y < window_y[-1])
    assert 0 < inside.sum() < x.size
    # Every read of the store goes through _read_corners.
    reads = []
    original = surface_module.Surface._read_corners
    monkeypatch.setattr(
        surface_module.Surface,
        "_read_corners",
        lambda self, ix, iy: reads.append(ix.size) or original(self, ix, iy),
    )
    held.transform(x[inside], y[inside], True)
    assert reads == []
    held.transform(x, y, True)
    # Points on the window's edge nodes may still have their cell inside.
    assert len(reads) == 1 and 0 < reads[0] <= x.size - inside.sum()
    lazy.transform(x, y, True)
    assert reads[-1] == x.size


def test_hold_of_a_surface_in_memory_is_itself(store: tuple[Path, xr.Dataset]) -> None:
    _, mesh = store
    in_memory = Surface.from_dataset(mesh.load())
    assert in_memory.held is not None
    assert in_memory.hold((X0, Y0, X0 + 100.0, Y0 + 100.0)) is in_memory


def test_a_held_window_missing_the_surface_still_reads_it(
    store: tuple[Path, xr.Dataset],
) -> None:
    path, _ = store
    lazy = Surface.load(path)
    far = lazy.hold((0.0, 0.0, 10.0, 10.0))
    nowhere = lazy.hold((np.nan, np.nan, np.nan, np.nan))
    x, y = _points(lazy, 300, 5)
    expected = reference.transform(lazy, x, y, True)
    for surface in (far, nowhere):
        _assert_same_bits(surface.transform(x, y, True), expected)


@pytest.mark.parametrize("which", ["lazy", "held_window", "held_all"])
def test_threads_querying_one_surface_agree(
    store: tuple[Path, xr.Dataset], which: str
) -> None:
    """Many threads calling ``transform`` on one surface, all at once."""
    path, mesh = store
    surface = _surfaces(path, mesh)[which]
    batches = [_points(surface, 400, seed) for seed in range(16)]
    expected = [reference.transform(surface, x, y, True) for x, y in batches]
    start = threading.Barrier(16)

    def run(n: int) -> list[np.ndarray]:
        start.wait()
        x, y = batches[n]
        return [surface.transform(x, y, True) for _ in range(10)]

    with ThreadPoolExecutor(16) as pool:
        results = list(pool.map(run, range(16)))
    for n, repeats in enumerate(results):
        for result in repeats:
            _assert_same_bits(result, expected[n])


# ---------------------------------------------------------------------------
# points_grid
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def dem(store: tuple[Path, xr.Dataset]) -> Surface:
    return Surface.load(store[0])


def _scattered(dem: Surface, seed: int = 6) -> tuple[np.ndarray, ...]:
    """Points over and beyond *dem*, some above the ground."""
    x, y = _query_points(dem, 1500, seed)
    rng = np.random.default_rng(seed)
    depth = rng.uniform(-300.0, 3000.0, x.size)
    ground = dem.transform(x, y, extrapolate=True)
    return x, y, depth + ground


def _assert_same_grid(result: Grid, expected: Grid, geometry: bool = True) -> None:
    if not geometry:
        result = result.copy()
        result.attrs["geometry"] = expected.attrs["geometry"]
    _assert_bit_identical(result, expected)
    for name in result.coords:
        _assert_same_bits(result[name].values, expected[name].values)


def test_points_grid_matches_reference(dem: Surface) -> None:
    """The grid from a surface is the one it was, but for its geometry."""
    x, y, z = _scattered(dem)
    grid = points_grid(x, y, z, dem, NZTM)
    expected = reference.points_grid(x, y, z, dem, NZTM)
    _assert_same_grid(grid, expected, geometry=False)


def test_points_grid_from_the_ground_matches_from_the_surface(dem: Surface) -> None:
    """Given the ground the surface gives at the points' float32 coordinates,
    the grid is the one from the surface, bit for bit."""
    x, y, z = _scattered(dem)
    ground = dem.transform(x.astype(np.float32), y.astype(np.float32), True)
    grid = points_grid(x, y, z, projection=NZTM, ground=ground)
    _assert_same_grid(grid, points_grid(x, y, z, dem, NZTM))
    # Any precision of the same ground.
    grid = points_grid(x, y, z, projection=NZTM, ground=ground.astype(np.float64))
    _assert_same_grid(grid, points_grid(x, y, z, dem, NZTM))


def test_points_grid_takes_the_ground_as_given(dem: Surface) -> None:
    """The caller's own ground, rounded to float32, sets every point's depth."""
    x, y, z = _scattered(dem)
    ground = dem.transform(x, y, extrapolate=True)
    grid = points_grid(x, y, z, projection=NZTM, ground=ground)
    surface_z = ground.astype(np.float32)
    z = np.maximum(z.astype(np.float32), surface_z)
    _assert_same_bits(grid.z.values.ravel(), z)
    _assert_same_bits(grid.depth.values.ravel(), z - surface_z)


def test_points_grid_broadcasts_the_ground(dem: Surface) -> None:
    x = X0 + 100.0 + np.array([[0.0], [30.0]]) + np.array([0.0, 10.0, 20.0])
    ground = dem.transform(
        *np.broadcast_arrays(np.float32(x), np.float32(Y0 + 100)), True
    )
    grid = points_grid(x, Y0 + 100.0, 500.0, projection=NZTM, ground=ground)
    _assert_same_grid(grid, points_grid(x, Y0 + 100.0, 500.0, dem, NZTM))
    flat = points_grid(x, Y0 + 100.0, 500.0, projection=NZTM, ground=-50.0)
    np.testing.assert_array_equal(flat.depth.values.ravel(), 550.0)


def test_points_at_depth_is_points_grid_with_the_ground(dem: Surface) -> None:
    x, y, _ = _scattered(dem)
    depth = np.random.default_rng(7).uniform(-300.0, 3000.0, x.size)
    ground = dem.transform(x, y, extrapolate=True)
    expected = points_grid(x, y, depth + ground, projection=NZTM, ground=ground)
    _assert_same_grid(points_at_depth(x, y, depth, dem, NZTM), expected)
    # A held surface gives the same.
    _assert_same_grid(points_at_depth(x, y, depth, dem.hold(), NZTM), expected)


def test_points_grid_needs_one_source_of_the_ground(dem: Surface) -> None:
    with pytest.raises(ValueError, match="one of a surface and the ground"):
        points_grid([X0], [Y0], [0.0], projection=NZTM)
    with pytest.raises(ValueError, match="one of a surface and the ground"):
        points_grid([X0], [Y0], [0.0], dem, NZTM, ground=[0.0])
    with pytest.raises(TypeError, match="projection"):
        points_grid([X0], [Y0], [0.0], dem)


def test_points_grid_geometry_is_the_bounding_box(dem: Surface) -> None:
    x, y, z = _scattered(dem)
    grid = points_grid(x, y, z, dem, NZTM)
    points = shapely.MultiPoint(np.column_stack((x, y)).astype(np.float32))
    assert grid.attrs["geometry"].equals(shapely.envelope(points))
    assert grid.attrs["geometry"].covers(points)
    # One point, or points along one axis, give a box with no area.
    line = points_grid([X0, X0], [Y0, Y0 + 50.0], [0.0, 0.0], dem, NZTM)
    assert line.attrs["geometry"].covers(shapely.Point(X0, Y0 + 25.0))


# ---------------------------------------------------------------------------
# The points pipeline on the synthetic root
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def synthetic_points(
    synthetic_config: VelocityModelConfig, synthetic_velocity_model: VelocityModel
) -> tuple[Surface, np.ndarray, np.ndarray, np.ndarray]:
    """The DEM, and points at mixed depths over and around the model."""
    dem = Surface.load(synthetic_config.grid.surface)  # ty: ignore[unresolved-attribute]
    rng = np.random.default_rng(8)
    x_min, y_min, x_max, y_max = synthetic_velocity_model.geometry.bounds
    n = 3000
    x = rng.uniform(x_min - 2000.0, x_max + 2000.0, n)
    y = rng.uniform(y_min - 2000.0, y_max + 2000.0, n)
    return dem, x, y, rng.uniform(-200.0, 6000.0, n)


def _with_reference_transform(
    monkeypatch: pytest.MonkeyPatch, run: Callable[[], xr.Dataset]
) -> xr.Dataset:
    with monkeypatch.context() as patch:
        patch.setattr(Surface, "transform", reference.transform)
        return run()


def test_points_pipeline_matches_reference(
    monkeypatch: pytest.MonkeyPatch,
    synthetic_config: VelocityModelConfig,
    synthetic_velocity_model: VelocityModel,
    synthetic_points: tuple[Surface, np.ndarray, np.ndarray, np.ndarray],
) -> None:
    """The workflow's call, the ground-given call and the reference agree.

    The workflow finds the ground at its float64 points, then has
    :func:`points_grid` find it again at their float32 coordinates.  Given
    the ground at those float32 coordinates, the grid and the qualities on
    it are the same bits.
    """
    dem, x, y, depth = synthetic_points
    pipeline = build_pipeline(
        synthetic_velocity_model.geometry, synthetic_config.layers
    )

    def workflow() -> xr.Dataset:
        ground = dem.transform(x, y, extrapolate=True)
        return pipeline(points_grid(x, y, depth + ground, dem, NZTM))

    def ground_given() -> xr.Dataset:
        z = depth + dem.transform(x, y, extrapolate=True)
        held = dem.hold(synthetic_velocity_model.geometry.bounds)
        ground = held.transform(
            x.astype(np.float32), y.astype(np.float32), extrapolate=True
        )
        return pipeline(points_grid(x, y, z, projection=NZTM, ground=ground))

    expected = _with_reference_transform(monkeypatch, workflow)
    _assert_bit_identical(workflow(), expected)
    _assert_bit_identical(ground_given(), expected)


def test_points_at_depth_pipeline_moves_only_where_the_ground_does(
    synthetic_config: VelocityModelConfig,
    synthetic_velocity_model: VelocityModel,
    synthetic_points: tuple[Surface, np.ndarray, np.ndarray, np.ndarray],
) -> None:
    """:func:`points_at_depth` takes the ground at the float64 points.  It
    differs from the workflow's grid only at points where that ground,
    rounded to float32, differs from the ground at the float32 points."""
    dem, x, y, depth = synthetic_points
    ground = dem.transform(x, y, extrapolate=True)
    old = points_grid(x, y, depth + ground, dem, NZTM)
    new = points_at_depth(x, y, depth, dem, NZTM)
    for name in (Coordinate.X, Coordinate.Y):
        _assert_same_bits(new[name].values, old[name].values)
    same = ground.astype(np.float32) == dem.transform(
        x.astype(np.float32), y.astype(np.float32), True
    )
    for name in (Coordinate.Z, Coordinate.DEPTH):
        _assert_same_bits(
            new[name].values.ravel()[same], old[name].values.ravel()[same]
        )
    pipeline = build_pipeline(
        synthetic_velocity_model.geometry, synthetic_config.layers
    )
    np.testing.assert_allclose(
        pipeline(new).vs.values, pipeline(old).vs.values, rtol=1e-3
    )
