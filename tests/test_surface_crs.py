"""A surface records the CRS its frame maps from, and grids check it."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyproj
import pytest
from pyproj import CRS

from nzcvm.config.grids.model import Projection
from nzcvm.grids.points import points_at_depth, points_grid
from nzcvm.models.mesh import surface_mesh
from nzcvm.models.surface import Surface, read_surface_window

UTM60S = "EPSG:32760"

#: A lat/lon box near Wellington, ``(min_lat, max_lat, min_lon, max_lon)``.
BBOX = (-41.35, -41.25, 174.7, 174.85)


def _write(path: Path, x0: float, y0: float, **kwargs) -> Path:
    """A 30 km square surface of random values with 250 m nodes from ``(x0, y0)``.

    Without a *crs*, the store doesn't record one.
    """
    rng = np.random.default_rng(0)
    n = 121
    values = rng.uniform(0.0, 100.0, (n, n)).astype(np.float32)
    xs = x0 + 250.0 * np.arange(n)
    ys = y0 + 250.0 * np.arange(n)
    mesh = surface_mesh("test", values, xs, ys, **kwargs)
    if "crs" not in kwargs:
        mesh.attrs.pop("crs", None)
    mesh.to_zarr(path)
    return path


@pytest.fixture()
def utm_surface(tmp_path: Path) -> Path:
    """A surface in UTM 60S around :data:`BBOX`."""
    x, y = pyproj.Transformer.from_crs(4326, UTM60S, always_xy=True).transform(
        174.775, -41.3
    )
    return _write(tmp_path / "utm.zarr", x - 15_000.0, y - 15_000.0, crs=UTM60S)


@pytest.fixture()
def nztm_surface(tmp_path: Path) -> Path:
    """A surface in NZTM around :data:`BBOX`."""
    x, y = pyproj.Transformer.from_crs(4326, 2193, always_xy=True).transform(
        174.775, -41.3
    )
    return _write(tmp_path / "nztm.zarr", x - 15_000.0, y - 15_000.0, crs="EPSG:2193")


def test_crs_round_trips(utm_surface: Path) -> None:
    assert Surface.load(utm_surface).crs == CRS(UTM60S)


def test_store_without_crs_is_refused(tmp_path: Path) -> None:
    path = _write(tmp_path / "unknown.zarr", 0.0, 0.0)
    with pytest.raises(ValueError, match="no crs attribute") as error:
        Surface.load(path)
    assert error.value.__notes__ == [f"The surface is {path}."]


def test_window_projects_the_bbox_into_the_surface_crs(utm_surface: Path) -> None:
    grid = read_surface_window(utm_surface, BBOX, crs=UTM60S)

    surface = Surface.load(utm_surface)
    min_lat, max_lat, min_lon, max_lon = BBOX
    x0, y0, x1, y1 = pyproj.Transformer.from_crs(
        4326, UTM60S, always_xy=True
    ).transform_bounds(min_lon, min_lat, max_lon, max_lat, densify_pts=21)
    xs = surface.values.x.values
    ys = surface.values.y.values
    # The window covers the box with a node to spare on each side.
    columns = slice(
        max(int(np.searchsorted(xs, x0 - 250.0)) - 1, 0),
        int(np.searchsorted(xs, x1 + 250.0)) + 1,
    )
    rows = slice(
        max(int(np.searchsorted(ys, y0 - 250.0)) - 1, 0),
        int(np.searchsorted(ys, y1 + 250.0)) + 1,
    )
    expected = surface.values.isel(x=columns, y=rows)
    np.testing.assert_array_equal(grid.values, expected.values)
    xx, yy = np.meshgrid(expected.x.values, expected.y.values)
    np.testing.assert_array_equal(grid.x, xx)
    np.testing.assert_array_equal(grid.y, yy)


@pytest.mark.parametrize("lay_out", [points_grid, points_at_depth])
def test_points_in_another_crs_are_refused(nztm_surface: Path, lay_out) -> None:
    surface = Surface.load(nztm_surface)
    utm = Projection(crs=CRS(UTM60S))
    with pytest.raises(ValueError, match=r"(?s)2193.*32760|32760.*2193"):
        lay_out([0.0], [0.0], [0.0], surface, utm)


def test_points_in_the_surface_crs_are_accepted(utm_surface: Path) -> None:
    surface = Surface.load(utm_surface)
    x, y = surface.corners.mean(axis=0)
    grid = points_grid([x], [y], [0.0], surface, Projection(crs=CRS(UTM60S)))
    assert grid.sizes["i"] == 1
