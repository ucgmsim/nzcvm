"""Tests for how :class:`~nzcvm.models.surface.Surface` reads its nodes, and
for :func:`~nzcvm.grids.points.points_at_depth`."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import xarray as xr
from hypothesis import given
from hypothesis import strategies as st
from pyproj import CRS

from nzcvm.config.grids.model import Projection
from nzcvm.grids.points import points_at_depth
from nzcvm.models import surface as surface_module
from nzcvm.models.mesh import surface_mesh
from nzcvm.models.surface import Surface

NZTM = Projection(crs=CRS.from_epsg(2193))

#: Nodes along y and x, 30 m apart. The stores hold chunks of 8 by 8.
SHAPE = (41, 37)
SPACING = 30.0
X0, Y0 = 1_570_000.0, 5_180_000.0
X = X0 + SPACING * np.arange(SHAPE[1])
Y = Y0 + SPACING * np.arange(SHAPE[0])


def _store(path: Path, values: np.ndarray) -> Path:
    surface_mesh("test", values, X, Y).chunk({"y": 8, "x": 8}).to_zarr(path)
    return path


@pytest.fixture(scope="module")
def rough(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Random float32 values with holes, one on the corner node."""
    rng = np.random.default_rng(0)
    values = rng.uniform(-500.0, 2500.0, SHAPE).astype(np.float32)
    values[rng.integers(0, SHAPE[0], 12), rng.integers(0, SHAPE[1], 12)] = np.nan
    values[0, 0] = np.nan
    return _store(tmp_path_factory.mktemp("rough") / "rough.zarr", values)


@pytest.fixture(scope="module")
def plane(tmp_path_factory: pytest.TempPathFactory) -> Path:
    yy, xx = np.meshgrid(Y - Y0, X - X0, indexing="ij")
    values = (100.0 + 0.5 * xx - 0.25 * yy).astype(np.float32)
    return _store(tmp_path_factory.mktemp("plane") / "plane.zarr", values)


def _read_by(how: str, path: Path, patch: pytest.MonkeyPatch) -> Surface:
    """*path* read lazily as one block, lazily point by point, held in part,
    held whole, or loaded."""
    nodes = {"block": 1 << 40, "pointwise": 0}.get(how, 1 << 20)
    patch.setattr(surface_module, "SLICE_READ_NODES", nodes)
    patch.setattr(surface_module, "SLICE_READ_NODES_PER_POINT", min(nodes, 16))
    lazy = Surface.load(path)
    middle = (X0 + 300.0, Y0 + 400.0, X0 + 700.0, Y0 + 900.0)
    return {
        "block": lazy,
        "pointwise": lazy,
        "window": lazy.hold(middle),
        "all": lazy.hold(),
        "in_memory": Surface.from_dataset(xr.open_zarr(path).load()),
    }[how]


coordinates = st.floats(-100.0, SPACING * max(SHAPE) + 100.0) | st.just(np.nan)


@given(
    offsets=st.lists(st.tuples(coordinates, coordinates), min_size=1, max_size=50),
    extrapolate=st.booleans(),
)
def test_every_read_gives_the_same_bits(
    rough: Path, offsets: list[tuple[float, float]], extrapolate: bool
) -> None:
    x, y = (X0 + np.array(v) for v in zip(*offsets, strict=True))
    results = {}
    for how in ("block", "pointwise", "window", "all", "in_memory"):
        with pytest.MonkeyPatch.context() as patch:
            surface = _read_by(how, rough, patch)
            results[how] = surface.transform(x, y, extrapolate)
    for how, result in results.items():
        np.testing.assert_array_equal(result, results["block"], err_msg=how)


def test_transform_interpolates_a_plane_exactly(plane: Path) -> None:
    rng = np.random.default_rng(1)
    x = X0 + rng.uniform(0, X[-1] - X0, 200)
    y = Y0 + rng.uniform(0, Y[-1] - Y0, 200)
    expected = 100.0 + 0.5 * (x - X0) - 0.25 * (y - Y0)
    np.testing.assert_allclose(Surface.load(plane).transform(x, y), expected, atol=1e-3)


def test_transform_on_a_node_ignores_a_hole_beside_it(rough: Path) -> None:
    surface = Surface.load(rough)
    values = surface.values.values
    row, column = np.argwhere(np.isnan(values[1:-1, 1:-1]))[0] + 1
    on_node = surface.transform(np.array([X[column + 1]]), np.array([Y[row]]))
    assert on_node == values[row, column + 1]


def test_transform_outside_is_nan_unless_extrapolated(plane: Path) -> None:
    surface = Surface.load(plane)
    x, y = np.array([X0 - 500.0]), np.array([Y0])
    assert np.isnan(surface.transform(x, y))
    assert surface.transform(x, y, extrapolate=True) == pytest.approx(100.0)


def test_a_held_window_reads_nothing_inside_it(
    rough: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    held = Surface.load(rough).hold((X0 + 300.0, Y0 + 400.0, X0 + 700.0, Y0 + 900.0))
    reads = []
    monkeypatch.setattr(
        Surface, "_read_corners", lambda self, ix, iy: reads.append(ix.size)
    )
    held.transform(np.array([X0 + 500.0]), np.array([Y0 + 600.0]))
    assert reads == []


def test_points_at_depth_places_points_at_their_depth(plane: Path) -> None:
    surface = Surface.load(plane)
    x, y = X0 + np.array([100.0, 500.0]), Y0 + np.array([200.0, 50.0])
    depth = np.array([0.0, 250.0])

    grid = points_at_depth(x, y, depth, surface, NZTM)

    np.testing.assert_allclose(grid.depth.values.ravel(), depth, atol=1e-3)
    ground = surface.transform(x, y, extrapolate=True)
    np.testing.assert_allclose(grid.z.values.ravel(), depth + ground, rtol=1e-6)
